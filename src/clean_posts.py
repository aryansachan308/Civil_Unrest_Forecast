"""One-time fix applied AFTER preprocess.py.

Why: the cleaned tweets still contain
  * truncated link fragments such as "twitter.com/abc..." (about 31% of posts),
    which can create fake keyword matches (e.g. "telegraphindia.com/india/protesti...")
  * HTML entities such as "&amp;"
  * a stray "@" at the end of some tweets

Run from the project root:  python src/clean_posts.py
Safe to run twice (the second run changes nothing).
Row count and post_ids never change, only the text column.
"""
import html
import os
import re

import pandas as pd

SMALL_FILES = ["data/processed/posts.csv", "data/gold/gold_100_template.csv"]
BIG_FILE = "data/processed/posts_full.csv"  # local only, skipped if missing

FRAGMENT = re.compile(r"\S*[/.]\S*…")   # token with a '.' or '/' that ends in the cut-off mark
LONE_DOTS = re.compile(r"(?<!\S)…(?!\S)")
TRAILING_AT = re.compile(r"\s@\s*$")


def fix_text(s: pd.Series) -> pd.Series:
    s = s.astype(str).map(html.unescape)
    s = s.str.replace(FRAGMENT, "", regex=True)
    s = s.str.replace(LONE_DOTS, "", regex=True)
    s = s.str.replace(TRAILING_AT, "", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def fix_small(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    before = df["text"].str.contains("…").sum()
    df["text"] = fix_text(df["text"])
    df.to_csv(path, index=False)
    short = (df["text"].str.split().str.len() < 3).sum()
    print(f"{path}: {len(df)} rows | fragments before: {before} | after: "
          f"{df['text'].str.contains('…').sum()} | posts under 3 words now: {short}")


def fix_big(path):
    tmp = path + ".tmp"
    first, rows = True, 0
    for ch in pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=200_000):
        ch["text"] = fix_text(ch["text"])
        ch.to_csv(tmp, mode="w" if first else "a", header=first, index=False)
        first, rows = False, rows + len(ch)
    os.replace(tmp, path)
    print(f"{path}: {rows} rows cleaned")


if __name__ == "__main__":
    for f in SMALL_FILES:
        if os.path.exists(f):
            fix_small(f)
        else:
            print("skipped (not found):", f)
    if os.path.exists(BIG_FILE):
        fix_big(BIG_FILE)
    else:
        print("skipped (not found):", BIG_FILE)
