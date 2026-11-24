"""Civil Unrest Feature Aggregation Pipeline (Member 3).

Aggregates post-level extracted events, raw tweet volumes, and keyword signals
into a single state×day feature matrix, joined with ground-truth surge labels.

Input files:
    data/processed/extracted_events.csv  – Member 2 output (20k tweets)
    data/processed/post_counts.csv       – Daily tweet volume per state (all 180k)
    data/processed/posts_full.csv        – Full 831k cleaned tweets (keyword features)
    data/processed/labels.csv            – GDELT surge labels (14 states × ~373 days)

Output file:
    data/processed/features.csv          – Feature matrix, one row = one state × day

Feature groups produced
-----------------------
1. Tweet volume          : n_posts, n_posts_3d_roll, n_posts_7d_roll
2. Event-type counts     : n_<type> for each of the 7 event types (per region/day)
3. Event-type rolling    : n_<type>_3d_roll, n_<type>_7d_roll
4. Escalation            : mean_escalation, max_escalation, n_esc2
5. Escalation rolling    : mean_esc_3d_roll, mean_esc_7d_roll
6. Keyword signals       : n_lathicharge_kw, n_bandh_kw, n_tractor_kw
                           (from posts_full.csv – covers entire dataset)
7. Target (never used as input feature): protest_next_3d

Design rules
------------
- Split MUST be temporal (train ≤ cutoff, test > cutoff). Never split randomly.
- events_today / events_next3d / baseline_next3d are NEVER included as features
  (data leakage: they come from the same GDELT source as the label).
- Regions in post_counts not in labels (Assam, Chandigarh etc.) are silently
  dropped at the join step – they have no GDELT labels to predict.
- Missing n_posts days are filled with 0 (documented in README).
- All rolling windows are **exclusive of the current day** (shift by 1) so there
  is no look-ahead leakage.

Usage:
    python -m src.aggregate
"""

from __future__ import annotations

import os
import re
from typing import List

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRACTED_EVENTS_PATH = os.path.join(BASE_DIR, "data", "processed", "extracted_events.csv")
POST_COUNTS_PATH      = os.path.join(BASE_DIR, "data", "processed", "post_counts.csv")
POSTS_FULL_PATH       = os.path.join(BASE_DIR, "data", "processed", "posts_full.csv")
LABELS_PATH           = os.path.join(BASE_DIR, "data", "processed", "labels.csv")
OUTPUT_PATH           = os.path.join(BASE_DIR, "data", "processed", "features.csv")

# ---------------------------------------------------------------------------
# Event types (must match lexicon.py)
# ---------------------------------------------------------------------------
EVENT_TYPES: List[str] = [
    "protest",
    "blockade",
    "boycott",
    "strike/bandh",
    "march/rally",
    "clash/violence",
    "state_action",
]

# ---------------------------------------------------------------------------
# Keyword patterns for posts_full signal features
# ---------------------------------------------------------------------------
LATHICHARGE_KW = re.compile(
    r"\blathi-?charges?\b|\bbaton\s+charges?\b|\bwater\s+cannons?\b", re.IGNORECASE
)
BANDH_KW = re.compile(
    r"\bbharat\s*bandh\b|\bbandhs?\b|\bhartals?\b|\bchakka\s*jams?\b", re.IGNORECASE
)
TRACTOR_KW = re.compile(
    r"\btractor\s+(?:march|rall|parade)", re.IGNORECASE
)

# 14 forecast regions exactly (from README / labels.csv)
FORECAST_REGIONS = {
    "Andhra Pradesh & Telangana",
    "Bihar",
    "Delhi",
    "Gujarat",
    "Haryana",
    "Jammu and Kashmir",
    "Karnataka",
    "Kerala",
    "Maharashtra",
    "Punjab",
    "Rajasthan",
    "Tamil Nadu",
    "Uttar Pradesh",
    "West Bengal",
}


# ---------------------------------------------------------------------------
# Helper: apply temporal rolling BEFORE merging (shift=1 → no look-ahead)
# ---------------------------------------------------------------------------
def add_rolling(df: pd.DataFrame, group_col: str, date_col: str,
                value_cols: List[str], windows: List[int]) -> pd.DataFrame:
    """Adds lagged rolling means for each value_col, grouped by group_col.

    Uses shift(1) so the rolling window never includes the current day
    (avoids look-ahead leakage).

    Args:
        df: DataFrame sorted by [group_col, date_col].
        group_col: Column to group by (e.g. 'region').
        date_col: Date column (string YYYY-MM-DD, used only for ordering).
        value_cols: Columns to roll.
        windows: List of window sizes in days.

    Returns:
        DataFrame with new rolling columns appended.
    """
    df = df.sort_values([group_col, date_col]).copy()
    for col in value_cols:
        for w in windows:
            new_col = f"{col}_{w}d_roll"
            df[new_col] = (
                df.groupby(group_col)[col]
                .transform(lambda s, w=w: s.shift(1).rolling(w, min_periods=1).mean())
            )
    return df


# ---------------------------------------------------------------------------
# Step 1: Tweet volume features from post_counts.csv
# ---------------------------------------------------------------------------
def build_volume_features(post_counts: pd.DataFrame,
                           full_index: pd.DataFrame) -> pd.DataFrame:
    """Builds daily tweet-volume features per region.

    Args:
        post_counts: DataFrame with columns [region, date, n_posts].
        full_index: DataFrame with all (region, date) combinations to fill.

    Returns:
        DataFrame with [region, date, n_posts, n_posts_3d_roll, n_posts_7d_roll].
    """
    # Only keep the 14 forecast regions
    pc = post_counts[post_counts["region"].isin(FORECAST_REGIONS)].copy()

    # Merge onto full index so every (region, date) exists; fill missing with 0
    vol = full_index.merge(pc, on=["region", "date"], how="left")
    vol["n_posts"] = vol["n_posts"].fillna(0).astype(int)

    # Rolling features (lagged: no look-ahead)
    vol = add_rolling(vol, "region", "date", ["n_posts"], windows=[3, 7])

    return vol[["region", "date", "n_posts", "n_posts_3d_roll", "n_posts_7d_roll"]]


# ---------------------------------------------------------------------------
# Step 2: Event-type count + escalation features from extracted_events.csv
# ---------------------------------------------------------------------------
def build_event_features(extracted: pd.DataFrame,
                          full_index: pd.DataFrame) -> pd.DataFrame:
    """Builds daily event-type count and escalation features per region.

    Uses author_region as the region dimension (consistent with posts.csv).
    Only 20k tweets, so counts are sparse – rolling windows smooth them.

    Args:
        extracted: DataFrame from extracted_events.csv.
        full_index: All (region, date) pairs.

    Returns:
        Wide DataFrame with event-type counts, escalation, and their rolling means.
    """
    # Only forecast regions
    ev = extracted[extracted["author_region"].isin(FORECAST_REGIONS)].copy()
    ev = ev.rename(columns={"author_region": "region"})

    # --- Event type dummy columns ---
    for etype in EVENT_TYPES:
        col = "n_" + etype.replace("/", "_")
        ev[col] = (ev["event_type"] == etype).astype(int)

    event_count_cols = ["n_" + e.replace("/", "_") for e in EVENT_TYPES]

    # --- Aggregate per region/date ---
    agg_dict = {col: "sum" for col in event_count_cols}
    agg_dict["escalation"] = ["mean", "max", lambda x: (x == 2).sum()]

    daily = ev.groupby(["region", "date"]).agg(agg_dict).reset_index()
    daily.columns = (
        ["region", "date"]
        + event_count_cols
        + ["mean_escalation", "max_escalation", "n_esc2"]
    )

    # Merge onto full index; fill missing with 0
    feat = full_index.merge(daily, on=["region", "date"], how="left")
    fill_cols = event_count_cols + ["mean_escalation", "max_escalation", "n_esc2"]
    feat[fill_cols] = feat[fill_cols].fillna(0)

    # Rolling features for event counts and mean escalation
    roll_targets = event_count_cols + ["mean_escalation"]
    feat = add_rolling(feat, "region", "date", roll_targets, windows=[3, 7])

    return feat


# ---------------------------------------------------------------------------
# Step 3: Keyword features from posts_full.csv (full 831k dataset)
# ---------------------------------------------------------------------------
def build_keyword_features(posts_full_path: str,
                            full_index: pd.DataFrame) -> pd.DataFrame:
    """Builds daily keyword-hit features using posts_full.csv.

    Reads in chunks to avoid loading 831k rows × text into RAM at once.

    Args:
        posts_full_path: Path to posts_full.csv.
        full_index: All (region, date) pairs.

    Returns:
        DataFrame with [region, date, n_lathicharge_kw, n_bandh_kw, n_tractor_kw].
    """
    if not os.path.exists(posts_full_path):
        print(f"  [WARNING] posts_full.csv not found at {posts_full_path}. "
              "Keyword features will be 0.")
        kw = full_index.copy()
        kw["n_lathicharge_kw"] = 0
        kw["n_bandh_kw"] = 0
        kw["n_tractor_kw"] = 0
        return kw

    print("  Reading posts_full.csv in chunks …")
    chunk_records = []
    for chunk in pd.read_csv(posts_full_path, dtype={"post_id": str},
                              keep_default_na=False, chunksize=50_000):
        chunk = chunk[chunk["region"].isin(FORECAST_REGIONS)]
        if chunk.empty:
            continue
        chunk = chunk.rename(columns={"region": "region"})
        chunk["n_lathicharge_kw"] = chunk["text"].str.contains(
            LATHICHARGE_KW, regex=False).astype(int)
        chunk["n_bandh_kw"] = chunk["text"].str.contains(
            BANDH_KW, regex=False).astype(int)
        chunk["n_tractor_kw"] = chunk["text"].str.contains(
            TRACTOR_KW, regex=False).astype(int)
        chunk_records.append(
            chunk.groupby(["region", "date"])[
                ["n_lathicharge_kw", "n_bandh_kw", "n_tractor_kw"]
            ].sum().reset_index()
        )

    if chunk_records:
        kw_raw = pd.concat(chunk_records).groupby(["region", "date"])[
            ["n_lathicharge_kw", "n_bandh_kw", "n_tractor_kw"]
        ].sum().reset_index()
    else:
        kw_raw = pd.DataFrame(
            columns=["region", "date", "n_lathicharge_kw", "n_bandh_kw", "n_tractor_kw"]
        )

    kw = full_index.merge(kw_raw, on=["region", "date"], how="left")
    kw[["n_lathicharge_kw", "n_bandh_kw", "n_tractor_kw"]] = (
        kw[["n_lathicharge_kw", "n_bandh_kw", "n_tractor_kw"]].fillna(0).astype(int)
    )
    return kw[["region", "date", "n_lathicharge_kw", "n_bandh_kw", "n_tractor_kw"]]


# ---------------------------------------------------------------------------
# Step 4: Use regex directly (fix for str.contains with compiled pattern)
# ---------------------------------------------------------------------------
def _apply_kw_regex(series: pd.Series, pattern: re.Pattern) -> pd.Series:
    return series.apply(lambda t: 1 if pattern.search(str(t)) else 0)


# ---------------------------------------------------------------------------
# Main aggregation pipeline
# ---------------------------------------------------------------------------
def build_features(
    extracted_events_path: str = EXTRACTED_EVENTS_PATH,
    post_counts_path: str      = POST_COUNTS_PATH,
    posts_full_path: str       = POSTS_FULL_PATH,
    labels_path: str           = LABELS_PATH,
    output_path: str           = OUTPUT_PATH,
) -> pd.DataFrame:
    """Runs the full aggregation pipeline and saves features.csv.

    Args:
        extracted_events_path: Path to extracted_events.csv.
        post_counts_path: Path to post_counts.csv.
        posts_full_path: Path to posts_full.csv.
        labels_path: Path to labels.csv.
        output_path: Destination for features.csv.

    Returns:
        Final merged feature DataFrame.
    """
    print("=" * 60)
    print("MEMBER 3 — Feature Aggregation Pipeline")
    print("=" * 60)

    # --- Load labels to define the full (region × date) index ---
    print("\n[1/5] Loading labels …")
    labels = pd.read_csv(labels_path)
    labels["date"] = labels["date"].astype(str)
    # Drop leakage columns — keep only region, date, label
    labels = labels[["region", "date", "protest_next_3d"]].copy()
    full_index = labels[["region", "date"]].drop_duplicates().copy()
    print(f"      {len(full_index):,} (region, date) pairs | "
          f"{labels['region'].nunique()} regions | "
          f"label positive rate: {labels['protest_next_3d'].mean():.1%}")

    # --- Tweet volume features ---
    print("\n[2/5] Building tweet-volume features …")
    post_counts = pd.read_csv(post_counts_path)
    post_counts["date"] = post_counts["date"].astype(str)
    vol_feat = build_volume_features(post_counts, full_index)
    print(f"      Volume features shape: {vol_feat.shape}")

    # --- Event-type features ---
    print("\n[3/5] Building event-type and escalation features …")
    extracted = pd.read_csv(extracted_events_path, dtype={"post_id": str},
                             keep_default_na=False)
    extracted["date"] = extracted["date"].astype(str)
    evt_feat = build_event_features(extracted, full_index)
    print(f"      Event features shape: {evt_feat.shape}")

    # --- Keyword features from posts_full ---
    print("\n[4/5] Building keyword features from posts_full.csv …")
    # Reimplement with regex correctly (avoid str.contains regex=False for Pattern)
    kw_feat = _build_keyword_features_safe(posts_full_path, full_index)
    print(f"      Keyword features shape: {kw_feat.shape}")

    # --- Merge everything ---
    print("\n[5/5] Merging all features with labels …")
    features = full_index.copy()
    features = features.merge(vol_feat,  on=["region", "date"], how="left")
    features = features.merge(evt_feat,  on=["region", "date"], how="left")
    features = features.merge(kw_feat,   on=["region", "date"], how="left")
    features = features.merge(labels,    on=["region", "date"], how="left")

    # Ensure no NaN leaks through
    num_cols = features.select_dtypes(include=[np.number]).columns.tolist()
    features[num_cols] = features[num_cols].fillna(0)

    # Sort for clean temporal ordering
    features = features.sort_values(["region", "date"]).reset_index(drop=True)

    # --- Temporal features ---
    # These are critical for handling the non-stationary protest timeline
    # (surge rate varies from 7% in Apr 2021 to 53% in Nov 2020).
    print("  Adding temporal features …")
    date_dt = pd.to_datetime(features["date"])
    protest_start = pd.Timestamp("2020-11-14")
    features["day_of_week"]     = date_dt.dt.dayofweek.astype(np.float32)
    features["days_since_start"] = (
        (date_dt - protest_start).dt.days / 365.0
    ).astype(np.float32)
    month = date_dt.dt.month
    features["month_sin"] = np.sin(2 * np.pi * month / 12).astype(np.float32)
    features["month_cos"] = np.cos(2 * np.pi * month / 12).astype(np.float32)

    # --- National daily tweet volume (all 14 regions summed per day) ---
    # Captures nation-wide mobilisation waves independent of regional noise.
    print("  Adding national tweet-volume features …")
    pc_14 = post_counts[post_counts["region"].isin(FORECAST_REGIONS)].copy()
    national_daily = (
        pc_14.groupby("date")["n_posts"].sum().reset_index()
          .rename(columns={"n_posts": "national_n_posts"})
          .sort_values("date")
    )
    national_daily["national_n_posts_7d_roll"] = (
        national_daily["national_n_posts"]
          .shift(1).rolling(7, min_periods=1).mean()
    )
    features = features.merge(
        national_daily[["date", "national_n_posts", "national_n_posts_7d_roll"]],
        on="date", how="left",
    )
    features["national_n_posts"] = features["national_n_posts"].fillna(0)
    features["national_n_posts_7d_roll"] = features["national_n_posts_7d_roll"].fillna(0)

    # --- 14-day regional rolling + activity trend ---
    print("  Adding 14d rolling and activity-trend features …")
    features = features.sort_values(["region", "date"]).copy()
    features["n_posts_14d_roll"] = (
        features.groupby("region")["n_posts"]
          .transform(lambda s: s.shift(1).rolling(14, min_periods=1).mean())
    )
    # Trend ratio: >1 = accelerating, <1 = decelerating
    features["activity_trend"] = (
        features["n_posts_3d_roll"] / (features["n_posts_7d_roll"] + 1e-5)
    ).astype(np.float32)

    # --- Region identity dummies (13 binary cols, reference = Andhra Pradesh & Telangana) ---
    # Lets both XGBoost and LSTM learn region-specific base surge rates.
    print("  Adding region dummy features …")
    region_ref  = sorted(FORECAST_REGIONS)[0]   # "Andhra Pradesh & Telangana"
    for region in sorted(FORECAST_REGIONS):
        if region == region_ref:
            continue   # reference category – omitted to avoid multicollinearity
        col = f"rgn_{region}"
        features[col] = (features["region"] == region).astype(np.int8)

    # --- Autoregressive surge lag features ---
    # protest_next_3d[t-k] = surge status k days ago (all past, so no leakage).
    # Minimum safe lag is 4: protest_next_3d[t-4] covers [t-3, t-2, t-1],
    # all of which are known at prediction time t.
    print("  Adding autoregressive surge lag features …")
    for lag in [4, 7, 14]:
        col = f"surge_lag{lag}"
        features[col] = (
            features.groupby("region")["protest_next_3d"]
            .transform(lambda s, k=lag: s.shift(k))
            .fillna(0)
            .astype(int)
        )
    lag_corrs = features[["surge_lag4", "surge_lag7", "surge_lag14"]].corrwith(
        features["protest_next_3d"]
    )
    print(f"  Lag correlations with label: {lag_corrs.round(3).to_dict()}")

    # Ensure no NaN anywhere in numerical columns
    num_cols = features.select_dtypes(include=[np.number]).columns.tolist()
    features[num_cols] = features[num_cols].fillna(0)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    features.to_csv(output_path, index=False)

    print(f"\n✓ Saved features.csv → {output_path}")
    print(f"  Shape   : {features.shape}")
    print(f"  Columns ({len(features.columns)}): {features.columns.tolist()}")
    print(f"  Label positive rate : {features['protest_next_3d'].mean():.1%}")
    print(f"  Missing values      : {features.isnull().sum().sum()}")

    return features


def _build_keyword_features_safe(posts_full_path: str,
                                   full_index: pd.DataFrame) -> pd.DataFrame:
    """Keyword features using safe regex apply (handles compiled Pattern objects)."""
    if not os.path.exists(posts_full_path):
        print(f"  [WARNING] posts_full.csv not found. Keyword features set to 0.")
        kw = full_index.copy()
        kw["n_lathicharge_kw"] = 0
        kw["n_bandh_kw"] = 0
        kw["n_tractor_kw"] = 0
        return kw

    chunk_records = []
    for chunk in pd.read_csv(posts_full_path, dtype={"post_id": str},
                              keep_default_na=False, chunksize=50_000):
        chunk = chunk[chunk["region"].isin(FORECAST_REGIONS)].copy()
        if chunk.empty:
            continue
        chunk["n_lathicharge_kw"] = _apply_kw_regex(chunk["text"], LATHICHARGE_KW)
        chunk["n_bandh_kw"]       = _apply_kw_regex(chunk["text"], BANDH_KW)
        chunk["n_tractor_kw"]     = _apply_kw_regex(chunk["text"], TRACTOR_KW)
        agg = (
            chunk.groupby(["region", "date"])[
                ["n_lathicharge_kw", "n_bandh_kw", "n_tractor_kw"]
            ]
            .sum()
            .reset_index()
        )
        chunk_records.append(agg)

    if chunk_records:
        kw_raw = (
            pd.concat(chunk_records)
            .groupby(["region", "date"])[
                ["n_lathicharge_kw", "n_bandh_kw", "n_tractor_kw"]
            ]
            .sum()
            .reset_index()
        )
    else:
        kw_raw = pd.DataFrame(
            columns=["region", "date",
                     "n_lathicharge_kw", "n_bandh_kw", "n_tractor_kw"]
        )

    kw = full_index.merge(kw_raw, on=["region", "date"], how="left")
    kw[["n_lathicharge_kw", "n_bandh_kw", "n_tractor_kw"]] = (
        kw[["n_lathicharge_kw", "n_bandh_kw", "n_tractor_kw"]].fillna(0).astype(int)
    )
    return kw[["region", "date", "n_lathicharge_kw", "n_bandh_kw", "n_tractor_kw"]]


def main() -> None:
    """Main entry point."""
    build_features()


if __name__ == "__main__":
    main()
