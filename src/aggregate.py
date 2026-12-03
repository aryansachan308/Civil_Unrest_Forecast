"""Civil Unrest Feature Aggregation Pipeline (Member 3).

Aggregates post-level extracted events, raw tweet volumes, and keyword signals
into a single state x day feature matrix, joined with ground-truth surge labels.

Input files:
    data/processed/extracted_events_full.csv - Member 2 extractor run over the
        WHOLE geolocated corpus (180,806 tweets, src/extract_full.py). Falls back
        to the 20k sample in extracted_events.csv when the full file is absent.
    data/processed/post_counts.csv       - Daily tweet volume per state (all 180k)
    data/processed/posts_full.csv        - Full 831k cleaned tweets (keyword features)
    data/processed/labels.csv            - GDELT surge labels (14 states x ~373 days)

Output file:
    data/processed/features.csv          - Feature matrix, one row = one state x day

Feature groups produced
-----------------------
1. Tweet volume      : n_posts, 3d/7d/14d/28d lagged rolls, activity_trend,
                       volume_ratio_7_28
2. Event-type counts : n_<type> for each of the 7 event types (per region/day)
3. Event-type rolling: n_<type>_3d_roll, n_<type>_7d_roll
4. Escalation        : mean_escalation, max_escalation, n_esc1, n_esc2
5. Event density     : n_events_total, event_rate (events per 1000 posts)
6. Keyword signals   : 12 trigger counts + per-1000-post rates from the full corpus
7. National context  : daily national volume, rolling volume, national event rate
8. Temporal          : day_of_week, weekend flag, time index, month harmonics,
                       calendar flag for announced movement dates
9. Autoregressive    : surge_lag4/7/14/21/28 (all >= 4 days back, so no leakage)
10. Region identity  : 13 dummies (reference = Andhra Pradesh & Telangana)
11. Target (never an input feature): protest_next_3d

Design rules
------------
- Split MUST be temporal (train <= cutoff, test > cutoff). Never split randomly.
- events_today / events_next3d / baseline_next3d are NEVER included as features
  (data leakage: they come from the same GDELT source as the label).
- Regions in post_counts not in labels (Assam, Chandigarh etc.) are silently
  dropped at the join step - they have no GDELT labels to predict.
- Missing n_posts days are filled with 0 (documented in README).
- All rolling windows are **exclusive of the current day** (shift by 1) so there
  is no look-ahead leakage. Rate denominators use the same lagged volume.

Usage:
    python -m src.aggregate
"""

from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRACTED_EVENTS_PATH = os.path.join(BASE_DIR, "data", "processed", "extracted_events.csv")
EXTRACTED_FULL_PATH   = os.path.join(BASE_DIR, "data", "processed", "extracted_events_full.csv")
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

# Richer trigger vocabulary counted over the whole corpus. These are daily
# signal counts per region: how much *protest vocabulary* was used that day,
# as opposed to how many posts there were.
KEYWORD_PATTERNS: Dict[str, str] = {
    "kw_lathicharge": r"\blathi-?charges?\b|\bbaton\s+charges?\b|\bwater\s+cannons?\b",
    "kw_bandh":       r"\bbharat\s*bandh\b|\bbandhs?\b|\bhartals?\b",
    "kw_chakka_jam":  r"\bchakka\s*jams?\b|\bchakka\s*jaam\b",
    "kw_tractor":     r"\btractor\s+(?:march|rall|parade)",
    "kw_rail_roko":   r"\brail\s*rokos?\b|\brasta\s*rokos?\b|\broad\s*rokos?\b",
    "kw_dharna":      r"\bdharnas?\b|\bdharne\b|\bsit-?ins?\b",
    "kw_force":       r"\btear\s*gas\b|\bsection\s+144\b|\bcurfews?\b|\brubber\s+bullets?\b",
    "kw_panchayat":   r"\bmahapanchayats?\b|\bkisan\s+sansad\b",
    "kw_border":      r"\bsinghu\b|\btikri\b|\bghazipur\b|\bgazipur\b|\bshahjahanpur\b",
    "kw_delhi_chalo": r"\bdelhi\s+chalo\b|\bdilli\s+chalo\b",
    "kw_demand":      r"\brepeal\b|\brollback\b|\bwithdraw\b|\btake\s*back\b|\bmsp\b",
    "kw_violence":    r"\bclashes?\b|\bclashed\b|\bstone\s+pelting\b|\bviolence\b",
}

# Fixed calendar facts (national holidays / announced movement dates). Used as a
# binary indicator. These come from the calendar, never from the GDELT label, so
# they carry no leakage.
PROTEST_CALENDAR_DAYS = {
    "2020-11-26",  # announced Delhi Chalo march
    "2020-12-08",  # Bharat Bandh called by farmer unions
    "2021-01-26",  # Republic Day tractor parade
    "2021-02-06",  # announced nationwide chakka jam
    "2021-08-15",  # Independence Day
    "2021-09-27",  # announced nationwide Bharat Bandh
}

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

# posts_full.csv stores the two Telangana-side states separately; labels.csv
# uses the merged name. Without this map every Telangana post is dropped.
REGION_MERGE = {
    "Andhra Pradesh": "Andhra Pradesh & Telangana",
    "Telangana":      "Andhra Pradesh & Telangana",
}


# ---------------------------------------------------------------------------
# Helper: apply temporal rolling BEFORE merging (shift=1 -> no look-ahead)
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
        DataFrame with volume levels and lagged rolling means.
    """
    pc = post_counts[post_counts["region"].isin(FORECAST_REGIONS)].copy()

    # Merge onto full index so every (region, date) exists; fill missing with 0
    vol = full_index.merge(pc, on=["region", "date"], how="left")
    vol["n_posts"] = vol["n_posts"].fillna(0).astype(int)

    vol = add_rolling(vol, "region", "date", ["n_posts"], windows=[3, 7, 14, 28])

    # Acceleration: short window over long window. >1 means the region is
    # heating up relative to its own month-long norm.
    vol["volume_ratio_7_28"] = (
        vol["n_posts_7d_roll"] / (vol["n_posts_28d_roll"] + 1e-5)
    ).astype(np.float32)

    return vol[["region", "date", "n_posts", "n_posts_3d_roll", "n_posts_7d_roll",
                "n_posts_14d_roll", "n_posts_28d_roll", "volume_ratio_7_28"]]


# ---------------------------------------------------------------------------
# Step 2: Event-type count + escalation + density features
# ---------------------------------------------------------------------------
def build_event_features(extracted: pd.DataFrame,
                         full_index: pd.DataFrame,
                         volumes: pd.DataFrame) -> pd.DataFrame:
    """Builds daily event-type, escalation and event-density features.

    Args:
        extracted: Rows from extracted_events[_full].csv.
        full_index: All (region, date) pairs.
        volumes: Output of build_volume_features (provides lagged n_posts).

    Returns:
        Wide DataFrame with counts, escalation, density and their rolling means.
    """
    ev = extracted[extracted["author_region"].isin(FORECAST_REGIONS)].copy()
    ev = ev.rename(columns={"author_region": "region"})

    for etype in EVENT_TYPES:
        ev["n_" + etype.replace("/", "_")] = (ev["event_type"] == etype).astype(int)
    event_count_cols = ["n_" + e.replace("/", "_") for e in EVENT_TYPES]

    daily = ev.groupby(["region", "date"]).agg(
        **{c: (c, "sum") for c in event_count_cols},
        mean_escalation=("escalation", "mean"),
        max_escalation=("escalation", "max"),
        n_esc1=("escalation", lambda x: int((x == 1).sum())),
        n_esc2=("escalation", lambda x: int((x == 2).sum())),
        n_events_total=("escalation", "count"),
    ).reset_index()

    feat = full_index.merge(daily, on=["region", "date"], how="left")
    fill_cols = event_count_cols + ["mean_escalation", "max_escalation",
                                    "n_esc1", "n_esc2", "n_events_total"]
    feat[fill_cols] = feat[fill_cols].fillna(0)

    # Density: events per 1000 lagged posts. Separates "more events" from
    # "more posts overall", which the raw counts conflate.
    lagged_posts = volumes[["region", "date", "n_posts_7d_roll"]]
    feat = feat.merge(lagged_posts, on=["region", "date"], how="left")
    feat["n_posts_7d_roll"] = feat["n_posts_7d_roll"].fillna(0)
    feat["event_rate"] = (
        1000.0 * feat["n_events_total"] / (feat["n_posts_7d_roll"] + 1.0)
    ).astype(np.float32)

    roll_targets = event_count_cols + ["mean_escalation", "n_events_total", "event_rate"]
    feat = add_rolling(feat, "region", "date", roll_targets, windows=[3, 7])

    # Drop the helper volume column: n_posts_7d_roll arrives with vol_feat and a
    # duplicate here would collide on the merge.
    return feat.drop(columns=["n_posts_7d_roll"])


# ---------------------------------------------------------------------------
# Step 3: Keyword features from posts_full.csv (full 831k dataset)
# ---------------------------------------------------------------------------
def build_keyword_features(posts_full_path: str,
                           full_index: pd.DataFrame) -> pd.DataFrame:
    """Counts trigger vocabulary per region/day over the whole corpus.

    Reads in chunks to avoid loading 831k rows of text into RAM at once. Counts
    are shape-normalised into per-1000-post rates so a quiet day with two
    "lathicharge" tweets is not dominated by a loud day with 400 posts.

    Args:
        posts_full_path: Path to posts_full.csv.
        full_index: All (region, date) pairs.

    Returns:
        DataFrame of keyword counts and per-1000-post rates.
    """
    kw_cols = list(KEYWORD_PATTERNS)

    if not os.path.exists(posts_full_path):
        print(f"  [WARNING] posts_full.csv not found at {posts_full_path}. "
              "Keyword features will be 0.")
        kw = full_index.copy()
        for c in kw_cols:
            kw[c] = 0
        return kw

    print("  Reading posts_full.csv in chunks …")
    chunk_records = []
    for chunk in pd.read_csv(
        posts_full_path, usecols=["text", "date", "region"],
        keep_default_na=False, chunksize=100_000,
    ):
        chunk["region"] = chunk["region"].replace(REGION_MERGE)
        chunk = chunk[chunk["region"].isin(FORECAST_REGIONS)]
        if chunk.empty:
            continue
        text = chunk["text"]
        for name, pat in KEYWORD_PATTERNS.items():
            chunk[name] = text.str.contains(pat, regex=True, na=False).astype(np.int8)
        chunk_records.append(
            chunk.groupby(["region", "date"])[kw_cols].sum().reset_index()
        )

    if chunk_records:
        kw_raw = (pd.concat(chunk_records)
                  .groupby(["region", "date"])[kw_cols].sum().reset_index())
    else:
        kw_raw = pd.DataFrame(columns=["region", "date"] + kw_cols)

    kw = full_index.merge(kw_raw, on=["region", "date"], how="left")
    kw[kw_cols] = kw[kw_cols].fillna(0).astype(int)

    # Per-1000-post rates (denominator = same day's post volume)
    pc = pd.read_csv(POST_COUNTS_PATH)
    pc["region"] = pc["region"].replace(REGION_MERGE)
    pc = pc.groupby(["region", "date"], as_index=False)["n_posts"].sum()
    kw = kw.merge(pc, on=["region", "date"], how="left")
    kw["n_posts"] = kw["n_posts"].fillna(0)
    for name in kw_cols:
        kw[f"{name}_p1000"] = (
            1000.0 * kw[name] / (kw["n_posts"] + 1.0)
        ).astype(np.float32)

    keep = ["region", "date"] + kw_cols + [f"{c}_p1000" for c in kw_cols]
    return kw[keep]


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

    Prefers extracted_events_full.csv (whole corpus) and falls back to the
    20k-post sample when it has not been generated.

    Returns:
        Final merged feature DataFrame.
    """
    print("=" * 60)
    print("MEMBER 3 — Feature Aggregation Pipeline")
    print("=" * 60)

    # --- Load labels to define the full (region x date) index ---
    print("\n[1/6] Loading labels …")
    labels = pd.read_csv(labels_path)
    labels["date"] = labels["date"].astype(str)
    labels = labels[["region", "date", "protest_next_3d"]].copy()
    full_index = labels[["region", "date"]].drop_duplicates().copy()
    print(f"      {len(full_index):,} (region, date) pairs | "
          f"{labels['region'].nunique()} regions | "
          f"label positive rate: {labels['protest_next_3d'].mean():.1%}")

    # --- Tweet volume features ---
    print("\n[2/6] Building tweet-volume features …")
    post_counts = pd.read_csv(post_counts_path)
    post_counts["date"] = post_counts["date"].astype(str)
    post_counts["region"] = post_counts["region"].replace(REGION_MERGE)
    post_counts = post_counts.groupby(["region", "date"], as_index=False)["n_posts"].sum()
    vol_feat = build_volume_features(post_counts, full_index)
    print(f"      Volume features shape: {vol_feat.shape}")

    # --- Event-type features ---
    events_path = extracted_events_path
    if os.path.exists(EXTRACTED_FULL_PATH):
        events_path = EXTRACTED_FULL_PATH
        print(f"\n[3/6] Building event features from FULL corpus …")
    else:
        print(f"\n[3/6] Building event features from 20k sample "
              f"(run `python -m src.extract_full` for the full corpus) …")
    extracted = pd.read_csv(events_path, dtype={"post_id": str}, keep_default_na=False)
    extracted["date"] = extracted["date"].astype(str)
    evt_feat = build_event_features(extracted, full_index, vol_feat)
    print(f"      {len(extracted):,} extracted posts | "
          f"event features shape: {evt_feat.shape}")

    # --- Keyword features from posts_full ---
    print("\n[4/6] Building keyword features from posts_full.csv …")
    kw_feat = build_keyword_features(posts_full_path, full_index)
    print(f"      Keyword features shape: {kw_feat.shape}")

    # --- Merge everything ---
    print("\n[5/6] Merging all features with labels …")
    features = full_index.copy()
    features = features.merge(vol_feat, on=["region", "date"], how="left")
    features = features.merge(evt_feat, on=["region", "date"], how="left")
    features = features.merge(kw_feat,  on=["region", "date"], how="left")
    features = features.merge(labels,   on=["region", "date"], how="left")

    num_cols = features.select_dtypes(include=[np.number]).columns.tolist()
    features[num_cols] = features[num_cols].fillna(0)

    features = features.sort_values(["region", "date"]).reset_index(drop=True)

    # --- Temporal features ---
    print("\n[6/6] Adding temporal, national and autoregressive features …")
    date_dt = pd.to_datetime(features["date"])
    protest_start = pd.Timestamp("2020-11-14")

    features["day_of_week"]      = date_dt.dt.dayofweek.astype(np.float32)
    features["is_weekend"]       = (date_dt.dt.dayofweek >= 5).astype(np.int8)
    features["days_since_start"] = ((date_dt - protest_start).dt.days / 365.0).astype(np.float32)
    month = date_dt.dt.month
    features["month_sin"] = np.sin(2 * np.pi * month / 12).astype(np.float32)
    features["month_cos"] = np.cos(2 * np.pi * month / 12).astype(np.float32)
    features["calendar_flag"] = (
        features["date"].isin(PROTEST_CALENDAR_DAYS).astype(np.int8)
    )

    # --- National daily context (all 14 regions summed per day) ---
    pc_14 = post_counts[post_counts["region"].isin(FORECAST_REGIONS)].copy()
    national_daily = (
        pc_14.groupby("date", as_index=False)["n_posts"].sum()
        .rename(columns={"n_posts": "national_n_posts"})
        .sort_values("date")
    )
    national_daily["national_n_posts_7d_roll"] = (
        national_daily["national_n_posts"].shift(1).rolling(7, min_periods=1).mean()
    )
    # Nationwide event density: total events across states / total posts
    nat_events = (
        features.groupby("date", as_index=False)["n_events_total"].sum()
    )
    national_daily = national_daily.merge(nat_events, on="date", how="left")
    national_daily["national_event_rate"] = (
        1000.0 * national_daily["n_events_total"]
        / (national_daily["national_n_posts"] + 1.0)
    )
    national_daily["national_event_rate_7d_roll"] = (
        national_daily["national_event_rate"].shift(1).rolling(7, min_periods=1).mean()
    )
    features = features.merge(
        national_daily[["date", "national_n_posts", "national_n_posts_7d_roll",
                        "national_event_rate", "national_event_rate_7d_roll"]],
        on="date", how="left",
    )

    # --- Activity trend (is posting accelerating or decelerating?) ---
    features["activity_trend"] = (
        features["n_posts_3d_roll"] / (features["n_posts_7d_roll"] + 1e-5)
    ).astype(np.float32)

    # --- Region identity dummies (reference = Andhra Pradesh & Telangana) ---
    region_ref = sorted(FORECAST_REGIONS)[0]
    for region in sorted(FORECAST_REGIONS):
        if region == region_ref:
            continue
        features[f"rgn_{region}"] = (features["region"] == region).astype(np.int8)

    # --- Autoregressive surge lags (minimum safe lag is 4 days: the label at
    # t-4 covers days [t-3, t-1], all known when predicting t) ---
    for lag in [4, 7, 14, 21, 28]:
        features[f"surge_lag{lag}"] = (
            features.groupby("region")["protest_next_3d"]
            .transform(lambda s, k=lag: s.shift(k))
            .fillna(0).astype(int)
        )
    lag_corrs = features[[f"surge_lag{l}" for l in (4, 7, 14, 21, 28)]].corrwith(
        features["protest_next_3d"]
    )
    print(f"  Lag correlations with label: {lag_corrs.round(3).to_dict()}")

    num_cols = features.select_dtypes(include=[np.number]).columns.tolist()
    features[num_cols] = features[num_cols].fillna(0)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    features.to_csv(output_path, index=False)

    print(f"\n✓ Saved features.csv → {output_path}")
    print(f"  Shape   : {features.shape}")
    print(f"  Label positive rate : {features['protest_next_3d'].mean():.1%}")
    print(f"  Missing values      : {features.isnull().sum().sum()}")

    return features


def main() -> None:
    """Main entry point."""
    build_features()


if __name__ == "__main__":
    main()
