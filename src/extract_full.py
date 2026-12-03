"""Full-corpus event extraction (Member 2 extension).

`src/extract.py` only processes the 20,000-post sample in `posts.csv`. The
cleaned corpus in `posts_full.csv` contains 831,020 posts, of which 180,806
carry a usable author region. This script runs the *same* regex/lexicon
extractor over every one of those posts so the forecasting features are built
from the whole dataset instead of an 11% sample.

It also fixes two silent data losses in the original join:

1. `posts_full.csv` still stores "Telangana" and "Andhra Pradesh" separately
   while `labels.csv` uses the merged "Andhra Pradesh & Telangana". Every
   Telangana post (4,492) was being dropped by the aggregate step.
2. Regions that never appear in the input still need zero rows, which the
   aggregate step handles by reindexing, so nothing needs to be invented here.

Output schema is identical to `extracted_events.csv` so the downstream
aggregation code needs no special casing:

    post_id, date, author_region, event_location, has_event, event_type,
    actor, target, scale, escalation

Usage:
    python -m src.extract_full
"""

from __future__ import annotations

import os
from typing import Dict, List

import pandas as pd

from src.extract import extract_post_row

BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POSTS_FULL    = os.path.join(BASE_DIR, "data", "processed", "posts_full.csv")
OUTPUT_PATH   = os.path.join(BASE_DIR, "data", "processed", "extracted_events_full.csv")

# 14 forecast regions (+ the two names that must be merged into one)
FORECAST_REGIONS: Dict[str, str] = {
    "Andhra Pradesh & Telangana": "Andhra Pradesh & Telangana",
    "Andhra Pradesh":             "Andhra Pradesh & Telangana",
    "Telangana":                  "Andhra Pradesh & Telangana",
    "Bihar":                      "Bihar",
    "Delhi":                      "Delhi",
    "Gujarat":                    "Gujarat",
    "Haryana":                    "Haryana",
    "Jammu and Kashmir":          "Jammu and Kashmir",
    "Karnataka":                  "Karnataka",
    "Kerala":                     "Kerala",
    "Maharashtra":                "Maharashtra",
    "Punjab":                     "Punjab",
    "Rajasthan":                  "Rajasthan",
    "Tamil Nadu":                 "Tamil Nadu",
    "Uttar Pradesh":              "Uttar Pradesh",
    "West Bengal":                "West Bengal",
}

OUTPUT_COLS: List[str] = [
    "post_id", "date", "author_region", "event_location", "has_event",
    "event_type", "actor", "target", "scale", "escalation",
]


def run(chunk_size: int = 100_000) -> pd.DataFrame:
    """Extracts events for every geolocated post in posts_full.csv."""
    if not os.path.exists(POSTS_FULL):
        raise FileNotFoundError(f"Missing corpus file: {POSTS_FULL}")

    print(f"Reading {POSTS_FULL} in chunks of {chunk_size:,} …")
    parts: List[pd.DataFrame] = []
    read = kept = 0

    for chunk in pd.read_csv(
        POSTS_FULL,
        dtype={"post_id": str},
        usecols=["post_id", "text", "date", "region"],
        keep_default_na=False,
        chunksize=chunk_size,
    ):
        read += len(chunk)
        chunk = chunk[chunk["region"].isin(FORECAST_REGIONS)].copy()
        if chunk.empty:
            continue
        chunk["author_region"] = chunk["region"].map(FORECAST_REGIONS)

        rows = [
            extract_post_row(pid, dt, rg, txt)
            for pid, txt, dt, rg in zip(
                chunk["post_id"], chunk["text"], chunk["date"], chunk["author_region"]
            )
        ]
        parts.append(pd.DataFrame(rows))
        kept += len(rows)
        print(f"  read {read:,}  kept {kept:,}")

    if not parts:
        raise RuntimeError("No forecast-region posts found in the corpus.")

    out = pd.concat(parts, ignore_index=True)[OUTPUT_COLS]
    out.to_csv(OUTPUT_PATH, index=False, lineterminator="\r\n")

    n_ev = int(out["has_event"].sum())
    print(f"\nSaved {len(out):,} extracted posts → {OUTPUT_PATH}")
    print(f"Event posts: {n_ev:,} ({n_ev / len(out):.1%})")
    print("\nEvent type distribution:")
    print(out["event_type"].value_counts())
    print("\nEscalation distribution:")
    print(out["escalation"].value_counts())
    print("\nPosts per region:")
    print(out.groupby("author_region").size().sort_values(ascending=False))
    return out


if __name__ == "__main__":
    run()
