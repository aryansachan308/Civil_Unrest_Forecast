"""Civil Unrest Forecast — Streamlit Demo (Member 4).

Three-tab interactive demo:
  1. Live Extraction  — paste a tweet and see the event extractor in action.
  2. Forecast Explorer — browse the saved test-set predictions by state and date.
  3. Model Dashboard  — visualise the full metrics from metrics.json and
                        evaluation_results.json.

Design constraints
------------------
- Uses ONLY packages that are installed in the project environment:
  streamlit, pandas, numpy, altair (for charts).
- Does NOT require scikit-learn or xgboost at runtime; all model outputs
  are loaded from pre-computed CSV / JSON files produced by Member 3.
- The extraction tab calls src.extract and src.lexicon directly (pure Python /
  regex — no ML dependencies).
- All data paths are relative to the project root (the directory containing app.py).

Usage
-----
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Project root — make sure src/ is importable
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.extract import extract_post_row
from src.lexicon import ALL_EVENT_TYPES, EVENT_TYPE_NONE

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------
METRICS_PATH     = ROOT / "data" / "processed" / "metrics.json"
PREDS_PATH       = ROOT / "data" / "processed" / "test_predictions.csv"
EVAL_RESULTS_PATH = ROOT / "data" / "processed" / "evaluation_results.json"
FEATURES_PATH    = ROOT / "data" / "processed" / "features.csv"
LABELS_PATH      = ROOT / "data" / "processed" / "labels.csv"

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Civil Unrest Forecast | India Farmers' Protest",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Shared CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .metric-card {
        background: #f0f4f8;
        border-left: 4px solid #1f77b4;
        padding: 10px 16px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    .metric-label { font-size: 0.82rem; color: #555; margin-bottom: 2px; }
    .metric-value { font-size: 1.5rem; font-weight: 700; color: #1f1f1f; }
    .tag {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 2px 3px;
    }
    .tag-protest      { background:#fde8e8; color:#c0392b; }
    .tag-blockade     { background:#fef3cd; color:#856404; }
    .tag-boycott      { background:#e8f4fd; color:#1a5276; }
    .tag-strike       { background:#e8f8f5; color:#1a5632; }
    .tag-march        { background:#f4ecf7; color:#6c3483; }
    .tag-clash        { background:#fce4ec; color:#880e4f; }
    .tag-state_action { background:#fbe9e7; color:#bf360c; }
    .tag-none         { background:#eceff1; color:#546e7a; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------

@st.cache_data
def load_metrics() -> dict:
    """Loads model metrics from metrics.json."""
    if not METRICS_PATH.exists():
        return {}
    with open(METRICS_PATH, encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_eval_results() -> dict:
    """Loads extraction evaluation results from evaluation_results.json."""
    if not EVAL_RESULTS_PATH.exists():
        return {}
    with open(EVAL_RESULTS_PATH, encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def load_predictions() -> pd.DataFrame:
    """Loads test-set predictions CSV."""
    if not PREDS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(PREDS_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["region", "date"]).reset_index(drop=True)


@st.cache_data
def load_labels() -> pd.DataFrame:
    """Loads the GDELT labels CSV."""
    if not LABELS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(LABELS_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["region", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Helper: event-type badge HTML
# ---------------------------------------------------------------------------
_TAG_CSS = {
    "protest":       "tag-protest",
    "blockade":      "tag-blockade",
    "boycott":       "tag-boycott",
    "strike/bandh":  "tag-strike",
    "march/rally":   "tag-march",
    "clash/violence":"tag-clash",
    "state_action":  "tag-state_action",
    "none":          "tag-none",
}


def _event_badge(event_type: str) -> str:
    css = _TAG_CSS.get(event_type, "tag-none")
    return f'<span class="tag {css}">{event_type}</span>'


def _esc_badge(esc: int) -> str:
    colors = {0: ("#eceff1", "#546e7a"), 1: ("#fef3cd", "#856404"), 2: ("#fce4ec", "#880e4f")}
    labels = {0: "0 — Peaceful", 1: "1 — Disruptive", 2: "2 — Violent"}
    bg, fg = colors.get(esc, colors[0])
    lbl = labels.get(esc, str(esc))
    return f'<span class="tag" style="background:{bg};color:{fg};">{lbl}</span>'


# ===========================================================================
# SIDEBAR
# ===========================================================================

with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/4/41/Flag_of_India.svg/320px-Flag_of_India.svg.png",
        width=90,
    )
    st.title("Civil Unrest Forecast")
    st.caption("India — Farmers' Protest | Nov 2020 – Nov 2021")
    st.markdown("---")
    st.markdown(
        """
        **Pipeline overview**
        1. Tweets collected via Kaggle  
        2. Event extraction (Member 2)  
        3. Feature aggregation + modelling (Member 3)  
        4. Evaluation + demo (Member 4)
        """
    )
    st.markdown("---")
    # Mini stat strip
    preds_df = load_predictions()
    if not preds_df.empty:
        n_states = preds_df["region"].nunique()
        n_days   = preds_df["date"].nunique()
        st.metric("Test states", n_states)
        st.metric("Test days", n_days)
    metrics = load_metrics()
    if metrics:
        bm = metrics.get("best_model", "—")
        st.metric("Best model", bm)


# ===========================================================================
# TABS
# ===========================================================================

tab1, tab2, tab3 = st.tabs([
    "🔍  Live Extraction",
    "📈  Forecast Explorer",
    "📊  Model Dashboard",
])


# ===========================================================================
# TAB 1 — Live Extraction
# ===========================================================================

with tab1:
    st.header("Live Event Extraction")
    st.markdown(
        "Paste any tweet about the Indian Farmers' Protest and the extractor "
        "will identify the **event type**, **actor**, **location**, **target**, "
        "**scale**, and **escalation level** in real time."
    )

    # Example tweets for quick demo
    EXAMPLES = [
        "Farmers block NH-9 near UP Gate, demanding repeal of farm laws. "
        "Delhi Police deployed in large numbers.",
        "Bharat Bandh called by SKM. Thousands join chakka jam across Punjab and Haryana.",
        "Protesting farmers hold mahapanchayat in Karnal — police lathicharge reported.",
        "Tractor rally of 50,000 tractors reaches Red Fort on Republic Day.",
        "Opposition parties boycott Parliament session, demand rollback of agricultural bills.",
        "Situation peaceful at Singhu border. Protesters hold sit-in dharna.",
    ]

    example_choice = st.selectbox(
        "Load an example tweet (or type below):",
        ["— type your own —"] + EXAMPLES,
    )

    default_text = "" if example_choice == "— type your own —" else example_choice
    tweet_input = st.text_area(
        "Tweet text:",
        value=default_text,
        height=120,
        placeholder="Paste or type a tweet here …",
    )

    if st.button("Extract", type="primary") and tweet_input.strip():
        result = extract_post_row(
            post_id="DEMO",
            date="2021-01-01",
            author_region="Unknown",
            text=tweet_input.strip(),
        )

        st.markdown("---")
        col_badge, col_esc = st.columns([2, 1])

        with col_badge:
            st.subheader("Event Type")
            st.markdown(_event_badge(result["event_type"]), unsafe_allow_html=True)

        with col_esc:
            st.subheader("Escalation")
            st.markdown(_esc_badge(int(result["escalation"])), unsafe_allow_html=True)

        st.markdown("---")
        c1, c2, c3 = st.columns(3)

        def _show_field(col, label: str, value: str) -> None:
            with col:
                st.markdown(f"**{label}**")
                st.info(value if value else "*(not detected)*")

        _show_field(c1, "Actor",    result["actor"])
        _show_field(c2, "Location", result["event_location"])
        _show_field(c3, "Target",   result["target"])

        st.markdown("---")
        c4, c5 = st.columns(2)
        _show_field(c4, "Scale",          result["scale"])
        _show_field(c5, "Event detected", "Yes" if result["has_event"] else "No")

        # Raw JSON toggle
        with st.expander("Raw extraction output (JSON)"):
            st.json(result)

    elif tweet_input.strip() == "" and st.session_state.get("extract_clicked"):
        st.warning("Please enter a tweet first.")


# ===========================================================================
# TAB 2 — Forecast Explorer
# ===========================================================================

with tab2:
    st.header("Forecast Explorer")
    st.markdown(
        "Explore the **best-model test-set predictions** (produced by Member 3) "
        "per state and date range."
    )

    preds_df = load_predictions()
    labels_df = load_labels()

    if preds_df.empty:
        st.error(
            "test_predictions.csv not found in data/processed/. "
            "Run `python -m src.forecast` first."
        )
    else:
        # --- Filters ---
        all_regions = sorted(preds_df["region"].unique().tolist())
        col_r, col_d = st.columns([1, 2])

        with col_r:
            selected_region = st.selectbox("State / Region", all_regions, index=0)

        min_date = preds_df["date"].min().date()
        max_date = preds_df["date"].max().date()
        with col_d:
            date_range = st.date_input(
                "Date range",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date,
            )

        # Handle single-date selection gracefully
        if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
            d_start, d_end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        else:
            d_start = d_end = pd.Timestamp(date_range[0] if isinstance(date_range, (list, tuple)) else date_range)

        region_df = preds_df[
            (preds_df["region"] == selected_region) &
            (preds_df["date"] >= d_start) &
            (preds_df["date"] <= d_end)
        ].copy()

        if region_df.empty:
            st.info("No predictions in this date range for the selected state.")
        else:
            # --- KPIs ---
            n_total  = len(region_df)
            n_actual = int(region_df["y_true"].sum())
            n_pred   = int(region_df["y_pred"].sum())
            tp_count = int(((region_df["y_true"] == 1) & (region_df["y_pred"] == 1)).sum())

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Days in range", n_total)
            k2.metric("Actual surges", n_actual)
            k3.metric("Predicted surges", n_pred)
            k4.metric("Correct predictions (TP)", tp_count)

            st.markdown("---")

            # --- Time-series chart ---
            chart_df = region_df.copy()
            chart_df["date_str"] = chart_df["date"].dt.strftime("%Y-%m-%d")

            # Probability line
            prob_line = (
                alt.Chart(chart_df)
                .mark_line(color="#1f77b4", strokeWidth=1.5)
                .encode(
                    x=alt.X("date_str:T", title="Date",
                             axis=alt.Axis(format="%b %y", labelAngle=-30)),
                    y=alt.Y("prob_positive:Q", title="Surge probability",
                             scale=alt.Scale(domain=[0, 1])),
                    tooltip=[
                        alt.Tooltip("date_str:T", title="Date"),
                        alt.Tooltip("prob_positive:Q", title="Probability", format=".3f"),
                    ],
                )
            )

            # Actual surge points (y_true == 1)
            actual_pts = (
                alt.Chart(chart_df[chart_df["y_true"] == 1])
                .mark_rule(color="#d62728", strokeDash=[4, 2], strokeWidth=1, opacity=0.6)
                .encode(
                    x="date_str:T",
                    tooltip=[alt.Tooltip("date_str:T", title="Actual surge")],
                )
            )

            # Predicted surge flags
            pred_pts = (
                alt.Chart(chart_df[chart_df["y_pred"] == 1])
                .mark_point(color="#ff7f0e", size=60, filled=True, shape="triangle-up")
                .encode(
                    x="date_str:T",
                    y=alt.value(20),   # fixed y near top of chart
                    tooltip=[alt.Tooltip("date_str:T", title="Predicted surge")],
                )
            )

            threshold_line = (
                alt.Chart(pd.DataFrame({"y": [0.5]}))
                .mark_rule(color="#aaa", strokeDash=[3, 3])
                .encode(y="y:Q")
            )

            chart = (prob_line + actual_pts + pred_pts + threshold_line).properties(
                height=320,
                title=f"{selected_region} — Surge Probability & Predictions",
            ).interactive()

            st.altair_chart(chart, use_container_width=True)

            st.caption(
                "🔵 Blue line = surge probability | "
                "🟠 Orange triangle = model predicted surge | "
                "🔴 Red dashed line = actual GDELT surge day"
            )

            # --- Detail table ---
            with st.expander("Show raw predictions table"):
                display_df = region_df[["date", "y_true", "y_pred", "prob_positive", "model"]].copy()
                display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
                display_df.columns = ["Date", "Actual Surge", "Predicted Surge",
                                       "Surge Probability", "Model"]
                st.dataframe(display_df, use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 3 — Model Dashboard
# ===========================================================================

with tab3:
    st.header("Model Metrics Dashboard")

    metrics   = load_metrics()
    eval_res  = load_eval_results()

    if not metrics:
        st.error(
            "metrics.json not found in data/processed/. "
            "Run `python -m src.forecast` first."
        )
    else:
        st.subheader("Forecasting Model Comparison (Test Set)")
        st.markdown(
            f"**Train / Val cutoff:** {metrics.get('train_cutoff','—')} "
            f"| **Val cutoff:** {metrics.get('val_cutoff','—')} "
            f"| **Best model:** `{metrics.get('best_model','—')}`"
        )

        # --- Side-by-side metric cards for XGBoost vs LSTM ---
        xgb_m  = metrics.get("xgboost", {})
        lstm_m = metrics.get("lstm", {})

        col_xgb, col_lstm = st.columns(2)

        def _metric_card(col, title: str, m: dict, is_best: bool) -> None:
            with col:
                star = " ⭐ Best" if is_best else ""
                st.markdown(f"#### {title}{star}")
                c1, c2 = st.columns(2)
                c1.metric("F1 (positive class)",  f"{m.get('f1', 0):.4f}")
                c2.metric("ROC-AUC",               f"{m.get('roc_auc', 0):.4f}")
                c1.metric("Precision",             f"{m.get('precision', 0):.4f}")
                c2.metric("Recall",                f"{m.get('recall', 0):.4f}")
                st.caption(f"Threshold: {m.get('threshold', '—')}")

        best = metrics.get("best_model", "")
        _metric_card(col_xgb,  "XGBoost",     xgb_m,  best == "XGBoost")
        _metric_card(col_lstm, "LSTM (NumPy)", lstm_m, best == "LSTM (NumPy)")

        st.markdown("---")

        # --- Confusion matrices side-by-side ---
        st.subheader("Confusion Matrices")
        cm_col1, cm_col2 = st.columns(2)

        def _confusion_chart(col, title: str, cm_data: list) -> None:
            if not cm_data or len(cm_data) < 2:
                return
            with col:
                tn, fp = cm_data[0]
                fn, tp = cm_data[1]
                cm_df = pd.DataFrame([
                    {"Actual": "No Surge",   "Predicted": "No Surge",  "Count": tn, "Label": f"TN={tn}"},
                    {"Actual": "No Surge",   "Predicted": "Surge",     "Count": fp, "Label": f"FP={fp}"},
                    {"Actual": "Surge",      "Predicted": "No Surge",  "Count": fn, "Label": f"FN={fn}"},
                    {"Actual": "Surge",      "Predicted": "Surge",     "Count": tp, "Label": f"TP={tp}"},
                ])
                chart = (
                    alt.Chart(cm_df)
                    .mark_rect()
                    .encode(
                        x=alt.X("Predicted:N", sort=["No Surge", "Surge"]),
                        y=alt.Y("Actual:N",    sort=["Surge", "No Surge"]),
                        color=alt.Color(
                            "Count:Q",
                            scale=alt.Scale(scheme="blues"),
                            legend=None,
                        ),
                        tooltip=["Actual", "Predicted", "Count", "Label"],
                    )
                )
                text = (
                    alt.Chart(cm_df)
                    .mark_text(fontSize=18, fontWeight="bold")
                    .encode(
                        x=alt.X("Predicted:N", sort=["No Surge", "Surge"]),
                        y=alt.Y("Actual:N",    sort=["Surge", "No Surge"]),
                        text="Label:N",
                        color=alt.condition(
                            alt.datum.Count > (tn + fp + fn + tp) / 2,
                            alt.value("white"),
                            alt.value("black"),
                        ),
                    )
                )
                col.markdown(f"**{title}**")
                col.altair_chart((chart + text).properties(height=200), use_container_width=True)

        _confusion_chart(cm_col1, "XGBoost",     xgb_m.get("confusion_matrix", []))
        _confusion_chart(cm_col2, "LSTM (NumPy)", lstm_m.get("confusion_matrix", []))

        st.markdown("---")

        # --- Bar chart: F1 / AUC comparison ---
        st.subheader("F1 and ROC-AUC Comparison")
        bar_data = pd.DataFrame([
            {"Model": "XGBoost",     "Metric": "F1",      "Value": xgb_m.get("f1", 0)},
            {"Model": "XGBoost",     "Metric": "ROC-AUC", "Value": xgb_m.get("roc_auc", 0)},
            {"Model": "LSTM (NumPy)","Metric": "F1",      "Value": lstm_m.get("f1", 0)},
            {"Model": "LSTM (NumPy)","Metric": "ROC-AUC", "Value": lstm_m.get("roc_auc", 0)},
        ])
        bar_chart = (
            alt.Chart(bar_data)
            .mark_bar()
            .encode(
                x=alt.X("Model:N"),
                y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
                color=alt.Color("Model:N", legend=None),
                column=alt.Column("Metric:N", header=alt.Header(titleFontSize=13)),
                tooltip=["Model", "Metric", alt.Tooltip("Value:Q", format=".4f")],
            )
            .properties(width=180, height=240)
        )
        st.altair_chart(bar_chart)

        st.markdown("---")

        # --- Class balance info ---
        st.subheader("Dataset Split Statistics")
        split_data = {
            "Split":        ["Train+Val", "Validation", "Test"],
            "Positive Rate": [
                metrics.get("positive_rate_train", "—"),
                metrics.get("positive_rate_val",   "—"),
                metrics.get("positive_rate_test",  "—"),
            ],
        }
        st.dataframe(pd.DataFrame(split_data), use_container_width=False, hide_index=True)

    # --- Extraction evaluation section ---
    st.markdown("---")
    st.subheader("Extraction Evaluation (Member 4 — gold annotations)")

    if not eval_res:
        st.info(
            "evaluation_results.json not found. "
            "Run `python -m src.evaluate` to generate it."
        )
    elif "error" in eval_res:
        st.warning(f"Evaluation issue: {eval_res['error']}")
    else:
        n_eval = eval_res.get("n_evaluated", 0)
        st.markdown(f"**Gold posts evaluated:** {n_eval}")

        summary = eval_res.get("summary", {})
        s1, s2, s3 = st.columns(3)
        s1.metric("event_type accuracy",   f"{summary.get('event_type_accuracy', 0):.4f}")
        s2.metric("event_type macro-F1",   f"{summary.get('event_type_macro_f1', 0):.4f}")
        s3.metric("escalation accuracy",   str(summary.get("escalation_accuracy", "—")))

        s4, s5, s6 = st.columns(3)
        s4.metric("actor presence-F1",    f"{summary.get('actor_presence_f1', 0):.4f}")
        s5.metric("location presence-F1", f"{summary.get('location_presence_f1', 0):.4f}")
        s6.metric("target presence-F1",   f"{summary.get('target_presence_f1', 0):.4f}")

        # Per-class breakdown
        et_metrics = eval_res.get("event_type", {}).get("per_class", {})
        if et_metrics:
            with st.expander("Per event-type breakdown"):
                rows = []
                for cls, m in et_metrics.items():
                    rows.append({
                        "Event Type": cls,
                        "Precision":  m["precision"],
                        "Recall":     m["recall"],
                        "F1":         m["f1"],
                        "TP":         m["tp"],
                        "FP":         m["fp"],
                        "FN":         m["fn"],
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
