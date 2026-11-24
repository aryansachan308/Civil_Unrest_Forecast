"""Civil Unrest Extraction Evaluation (Member 4).

Evaluates Member 2's event-extraction pipeline (src/extract.py) against
the hand-annotated gold standard (data/gold/gold_100.csv or the template
with partial annotations).

Evaluation fields
-----------------
- event_type  : exact-match accuracy + per-class P/R/F1
- actor       : presence F1 (any non-empty prediction vs gold)
- location    : presence F1 (any non-empty prediction vs gold)
- target      : presence F1 (any non-empty prediction vs gold)
- escalation  : exact-match accuracy (0 / 1 / 2 as integer)

Metric approach
---------------
For the structured fields (actor, location, target, scale) the gold value
is often empty even for event posts because the annotator could not find a
specific mention.  We therefore use **presence F1**: predict-positive if the
extractor produced any non-empty value, gold-positive if the annotator wrote
any non-empty value.  This avoids punishing the extractor for a reasonable
span that the annotator simply left blank.

For event_type we use exact-match; for escalation we use exact-match after
coercing to int.

Inputs
------
- data/gold/gold_100.csv        (preferred – fully annotated)
- data/gold/gold_100_template.csv  (fallback – partially annotated; only
  annotated rows are evaluated)
- data/processed/extracted_events.csv  – extractor output for the 20k posts

Output
------
- data/processed/evaluation_results.json
- Console report

Usage
-----
    python -m src.evaluate
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOLD_PATH      = os.path.join(BASE_DIR, "data", "gold", "gold_100.csv")
GOLD_TMPL_PATH = os.path.join(BASE_DIR, "data", "gold", "gold_100_template.csv")
EXTRACTED_PATH = os.path.join(BASE_DIR, "data", "processed", "extracted_events.csv")
OUTPUT_PATH    = os.path.join(BASE_DIR, "data", "processed", "evaluation_results.json")

# Canonical event types (from lexicon.py)
CANONICAL_TYPES = {
    "protest", "blockade", "boycott",
    "strike/bandh", "march/rally", "clash/violence",
    "state_action", "none",
}


# ---------------------------------------------------------------------------
# Helper: safe precision / recall / F1
# ---------------------------------------------------------------------------

def _prf1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """Returns (precision, recall, F1) from raw counts."""
    p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


def _presence_prf1(
    gold_vals: pd.Series,
    pred_vals: pd.Series,
) -> Tuple[float, float, float]:
    """Binary presence F1: positive iff value is non-empty string."""
    gold_pos = gold_vals.fillna("").str.strip().ne("").astype(int)
    pred_pos = pred_vals.fillna("").str.strip().ne("").astype(int)
    tp = int(((gold_pos == 1) & (pred_pos == 1)).sum())
    fp = int(((gold_pos == 0) & (pred_pos == 1)).sum())
    fn = int(((gold_pos == 1) & (pred_pos == 0)).sum())
    return _prf1(tp, fp, fn)


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

def _load_gold() -> pd.DataFrame:
    """Loads the gold annotation file, preferring the fully annotated version."""
    if os.path.exists(GOLD_PATH):
        path = GOLD_PATH
        print(f"  Loading gold annotations from: {path}")
        gold = pd.read_csv(path, dtype={"post_id": str}, keep_default_na=False)
        # Keep only fully annotated rows (event_type must not be empty)
        gold = gold[gold["event_type"].str.strip().ne("")]
    elif os.path.exists(GOLD_TMPL_PATH):
        path = GOLD_TMPL_PATH
        print(f"  [NOTE] gold_100.csv not found — using partially annotated template: {path}")
        gold = pd.read_csv(path, dtype={"post_id": str}, keep_default_na=False)
        # Template: only rows where event_type is non-null/non-empty are annotated
        gold = gold[gold["event_type"].fillna("").str.strip().ne("")]
    else:
        raise FileNotFoundError(
            "No gold annotation file found. Expected:\n"
            f"  {GOLD_PATH}\n  {GOLD_TMPL_PATH}"
        )

    print(f"  Annotated gold rows loaded: {len(gold)}")
    return gold


def _load_extracted() -> pd.DataFrame:
    """Loads the extractor output CSV."""
    if not os.path.exists(EXTRACTED_PATH):
        raise FileNotFoundError(
            f"Extracted events file not found: {EXTRACTED_PATH}\n"
            "Run `python -m src.extract` first."
        )
    ext = pd.read_csv(EXTRACTED_PATH, dtype={"post_id": str}, keep_default_na=False)
    print(f"  Extractor output rows loaded: {len(ext)}")
    return ext


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def _norm_event_type(val: str) -> str:
    """Lower-strips event_type, maps unknowns to 'none'."""
    v = str(val).strip().lower()
    return v if v in CANONICAL_TYPES else "none"


def _norm_escalation(val) -> Optional[int]:
    """Coerces escalation to 0/1/2 int, returns None if unparsable."""
    try:
        v = int(float(str(val).strip()))
        if v in (0, 1, 2):
            return v
        return None
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Core evaluation function
# ---------------------------------------------------------------------------

def evaluate(gold: pd.DataFrame, extracted: pd.DataFrame) -> Dict[str, Any]:
    """Runs all field-level evaluations and returns a metrics dictionary.

    Args:
        gold: Annotated gold DataFrame (already filtered to annotated rows).
        extracted: Full extractor output DataFrame.

    Returns:
        Dictionary with per-field metrics and summary.
    """
    # Merge on post_id (inner join — only evaluate posts present in both)
    merged = gold.merge(
        extracted[["post_id", "has_event", "event_type", "actor",
                   "event_location", "target", "scale", "escalation"]],
        on="post_id",
        how="inner",
        suffixes=("_gold", "_pred"),
    )

    if merged.empty:
        print("  [WARNING] No matching post_ids between gold and extracted output.")
        print("            Make sure extract.py was run on the same posts.csv that")
        print("            generated gold_100_template.csv.")
        return {"error": "No matching post_ids", "n_matched": 0}

    n = len(merged)
    print(f"  Matched {n} posts for evaluation.")

    results: Dict[str, Any] = {"n_evaluated": n}

    # -------------------------------------------------------------------
    # 1. event_type — exact match accuracy + per-class P/R/F1
    # -------------------------------------------------------------------
    gold_et  = merged["event_type_gold"].apply(_norm_event_type)
    pred_et  = merged["event_type_pred"].apply(_norm_event_type)

    correct  = (gold_et == pred_et).sum()
    accuracy = round(correct / n, 4)

    # Per-class metrics
    classes  = sorted(set(gold_et.unique().tolist()) | set(pred_et.unique().tolist()))
    per_class: Dict[str, Any] = {}
    macro_p, macro_r, macro_f1 = [], [], []

    for cls in classes:
        tp = int(((gold_et == cls) & (pred_et == cls)).sum())
        fp = int(((gold_et != cls) & (pred_et == cls)).sum())
        fn = int(((gold_et == cls) & (pred_et != cls)).sum())
        p, r, f1 = _prf1(tp, fp, fn)
        per_class[cls] = {"precision": p, "recall": r, "f1": f1,
                          "tp": tp, "fp": fp, "fn": fn}
        macro_p.append(p); macro_r.append(r); macro_f1.append(f1)

    results["event_type"] = {
        "accuracy":        accuracy,
        "macro_precision": round(float(np.mean(macro_p)),  4),
        "macro_recall":    round(float(np.mean(macro_r)),  4),
        "macro_f1":        round(float(np.mean(macro_f1)), 4),
        "per_class":       per_class,
    }

    # -------------------------------------------------------------------
    # 2. actor — presence F1
    # -------------------------------------------------------------------
    # gold column: "actor" | pred column: "actor_pred"
    gold_actor = merged.get("actor", pd.Series([""] * n))
    pred_actor = merged.get("actor_pred",
                 merged.get("actor", pd.Series([""] * n)))

    # Handle suffix collision: when both gold and extracted have 'actor',
    # merged will produce actor_gold / actor_pred
    if "actor_gold" in merged.columns:
        gold_actor = merged["actor_gold"]
    if "actor_pred" in merged.columns:
        pred_actor = merged["actor_pred"]

    ap, ar, af1 = _presence_prf1(gold_actor, pred_actor)
    results["actor"] = {"precision": ap, "recall": ar, "f1": af1}

    # -------------------------------------------------------------------
    # 3. location — presence F1
    # -------------------------------------------------------------------
    # gold column: "location" | pred column: "event_location"
    gold_loc = merged.get("location", pd.Series([""] * n))
    pred_loc = merged.get("event_location", pd.Series([""] * n))

    lp, lr, lf1 = _presence_prf1(gold_loc, pred_loc)
    results["location"] = {"precision": lp, "recall": lr, "f1": lf1}

    # -------------------------------------------------------------------
    # 4. target — presence F1
    # -------------------------------------------------------------------
    if "target_gold" in merged.columns:
        gold_tgt = merged["target_gold"]
    else:
        gold_tgt = merged.get("target", pd.Series([""] * n))
    if "target_pred" in merged.columns:
        pred_tgt = merged["target_pred"]
    else:
        pred_tgt = merged.get("target", pd.Series([""] * n))

    tp_p, tp_r, tp_f1 = _presence_prf1(gold_tgt, pred_tgt)
    results["target"] = {"precision": tp_p, "recall": tp_r, "f1": tp_f1}

    # -------------------------------------------------------------------
    # 5. escalation — exact-match accuracy
    # -------------------------------------------------------------------
    gold_esc_raw = merged.get(
        "escalation_gold",
        merged.get("escalation", pd.Series([None] * n))
    )
    pred_esc_raw = merged.get(
        "escalation_pred",
        merged.get("escalation", pd.Series([None] * n))
    )

    esc_pairs = [
        (_norm_escalation(g), _norm_escalation(p))
        for g, p in zip(gold_esc_raw, pred_esc_raw)
    ]
    # Only score rows where gold escalation is a valid integer
    valid_esc  = [(g, p) for g, p in esc_pairs if g is not None]
    esc_n      = len(valid_esc)
    esc_correct = sum(1 for g, p in valid_esc if p is not None and g == p)
    esc_acc    = round(esc_correct / esc_n, 4) if esc_n > 0 else None

    results["escalation"] = {
        "accuracy":    esc_acc,
        "n_evaluated": esc_n,
    }

    # -------------------------------------------------------------------
    # 6. Summary
    # -------------------------------------------------------------------
    results["summary"] = {
        "event_type_accuracy":    results["event_type"]["accuracy"],
        "event_type_macro_f1":    results["event_type"]["macro_f1"],
        "actor_presence_f1":      results["actor"]["f1"],
        "location_presence_f1":   results["location"]["f1"],
        "target_presence_f1":     results["target"]["f1"],
        "escalation_accuracy":    results["escalation"]["accuracy"],
    }

    return results


# ---------------------------------------------------------------------------
# Pretty printer
# ---------------------------------------------------------------------------

def _print_report(results: Dict[str, Any]) -> None:
    """Prints a formatted evaluation report to stdout."""
    sep = "=" * 62
    print(f"\n{sep}")
    print("  MEMBER 4 — Extraction Evaluation Report")
    print(sep)

    n = results.get("n_evaluated", 0)
    print(f"  Posts evaluated : {n}\n")

    if "error" in results:
        print(f"  ERROR: {results['error']}")
        return

    # --- event_type ---
    et = results["event_type"]
    print("  EVENT TYPE")
    print(f"    Accuracy        : {et['accuracy']:.4f}")
    print(f"    Macro Precision : {et['macro_precision']:.4f}")
    print(f"    Macro Recall    : {et['macro_recall']:.4f}")
    print(f"    Macro F1        : {et['macro_f1']:.4f}")
    print("    Per-class breakdown:")
    for cls, m in et["per_class"].items():
        print(f"      {cls:<18}  P={m['precision']:.3f}  "
              f"R={m['recall']:.3f}  F1={m['f1']:.3f}  "
              f"(TP={m['tp']} FP={m['fp']} FN={m['fn']})")

    # --- entity fields ---
    for field, label in [
        ("actor",    "ACTOR    (presence F1)"),
        ("location", "LOCATION (presence F1)"),
        ("target",   "TARGET   (presence F1)"),
    ]:
        m = results[field]
        print(f"\n  {label}")
        print(f"    Precision : {m['precision']:.4f}")
        print(f"    Recall    : {m['recall']:.4f}")
        print(f"    F1        : {m['f1']:.4f}")

    # --- escalation ---
    em = results["escalation"]
    print(f"\n  ESCALATION (exact-match accuracy)")
    if em["accuracy"] is not None:
        print(f"    Accuracy : {em['accuracy']:.4f}  "
              f"(over {em['n_evaluated']} annotated rows)")
    else:
        print("    No annotated escalation rows found.")

    # --- summary ---
    s = results["summary"]
    print(f"\n{sep}")
    print("  SUMMARY")
    print(f"    event_type accuracy  : {s['event_type_accuracy']:.4f}")
    print(f"    event_type macro-F1  : {s['event_type_macro_f1']:.4f}")
    print(f"    actor presence-F1    : {s['actor_presence_f1']:.4f}")
    print(f"    location presence-F1 : {s['location_presence_f1']:.4f}")
    print(f"    target presence-F1   : {s['target_presence_f1']:.4f}")
    print(f"    escalation accuracy  : {s['escalation_accuracy']}")
    print(sep)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_evaluation(
    gold_path: str      = GOLD_PATH,
    gold_tmpl_path: str = GOLD_TMPL_PATH,
    extracted_path: str = EXTRACTED_PATH,
    output_path: str    = OUTPUT_PATH,
) -> Dict[str, Any]:
    """Runs the full evaluation pipeline.

    Args:
        gold_path: Path to the fully annotated gold file (preferred).
        gold_tmpl_path: Fallback path to the partially annotated template.
        extracted_path: Path to extracted_events.csv.
        output_path: Destination for evaluation_results.json.

    Returns:
        Dictionary of all evaluation metrics.
    """
    print("=" * 62)
    print("MEMBER 4 — Evaluation Pipeline")
    print("=" * 62)

    # Override module-level constants with caller-supplied paths
    global GOLD_PATH, GOLD_TMPL_PATH, EXTRACTED_PATH
    GOLD_PATH      = gold_path
    GOLD_TMPL_PATH = gold_tmpl_path
    EXTRACTED_PATH = extracted_path

    print("\n[1/3] Loading gold annotations …")
    gold = _load_gold()

    print("\n[2/3] Loading extractor output …")
    extracted = _load_extracted()

    print("\n[3/3] Running evaluation …")
    results = evaluate(gold, extracted)

    _print_report(results)

    # Save JSON
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"\n  Results saved -> {output_path}")

    return results


def main() -> None:
    """Main entry point."""
    run_evaluation()


if __name__ == "__main__":
    main()
