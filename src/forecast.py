"""Civil Unrest Forecasting Pipeline (Member 3).

Trains and evaluates two models to predict protest surge (protest_next_3d == 1)
3 days ahead, one state at a time.

Models
------
1. XGBoost Classifier  – tree-based with RandomizedSearchCV + TimeSeriesSplit.
2. LSTM (NumPy)        – sequence model with class-weighted BCE loss.
   Implemented in pure NumPy (PyTorch may be blocked by OS policy).

Both models are trained on the same temporal split, thresholds are tuned on a
held-out validation window carved from the train period, and final metrics are
reported on the held-out test set only.

Temporal split (mandated by README – NEVER random):
    Model train : dates ≤ VAL_CUTOFF   (2021-06-15, 85% of train)
    Validation  : VAL_CUTOFF < dates ≤ TRAIN_CUTOFF (2021-07-31)
    Test        : dates > TRAIN_CUTOFF

Input:
    data/processed/features.csv         – output of src/aggregate.py

Outputs:
    models/xgboost_model.json            – trained XGBoost model
    models/lstm_weights.npz              – LSTM weights (NumPy arrays)
    models/scaler.pkl                    – StandardScaler fitted on train set
    data/processed/metrics.json          – full evaluation metrics for both models
    data/processed/test_predictions.csv  – test-set predictions from best model

Usage:
    python -m src.forecast
"""

from __future__ import annotations

import json
import os
import pickle
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_PATH = os.path.join(BASE_DIR, "data", "processed", "features.csv")
METRICS_PATH  = os.path.join(BASE_DIR, "data", "processed", "metrics.json")
PREDS_PATH    = os.path.join(BASE_DIR, "data", "processed", "test_predictions.csv")
MODELS_DIR    = os.path.join(BASE_DIR, "models")

XGB_MODEL_PATH    = os.path.join(MODELS_DIR, "xgboost_model.json")
LSTM_WEIGHTS_PATH = os.path.join(MODELS_DIR, "lstm_weights.npz")
SCALER_PATH       = os.path.join(MODELS_DIR, "scaler.pkl")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TRAIN_CUTOFF = "2021-07-31"   # inclusive upper bound for train+val together
VAL_CUTOFF   = "2021-06-15"   # inclusive upper bound for model_train;
                               # dates (VAL_CUTOFF, TRAIN_CUTOFF] are validation

# LSTM hyperparameters
LSTM_HIDDEN  = 64
LSTM_SEQ_LEN = 7
LSTM_EPOCHS  = 40
LSTM_LR      = 5e-3
LSTM_BATCH   = 64

XGB_N_ITER  = 30   # RandomizedSearch iterations
XGB_CV_FOLDS = 5   # TimeSeriesSplit folds

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Feature columns (must exactly match features.csv columns, excluding
# region, date, protest_next_3d)
# ---------------------------------------------------------------------------
FEATURE_COLS: List[str] = [
    # Tweet volume
    "n_posts",
    "n_posts_3d_roll",
    "n_posts_7d_roll",
    "n_posts_14d_roll",
    # Event-type counts
    "n_protest",
    "n_blockade",
    "n_boycott",
    "n_strike_bandh",
    "n_march_rally",
    "n_clash_violence",
    "n_state_action",
    # Escalation
    "mean_escalation",
    "max_escalation",
    "n_esc2",
    # Event-type rolling means (lagged – no look-ahead)
    "n_protest_3d_roll",
    "n_protest_7d_roll",
    "n_blockade_3d_roll",
    "n_blockade_7d_roll",
    "n_boycott_3d_roll",
    "n_boycott_7d_roll",
    "n_strike_bandh_3d_roll",
    "n_strike_bandh_7d_roll",
    "n_march_rally_3d_roll",
    "n_march_rally_7d_roll",
    "n_clash_violence_3d_roll",
    "n_clash_violence_7d_roll",
    "n_state_action_3d_roll",
    "n_state_action_7d_roll",
    "mean_escalation_3d_roll",
    "mean_escalation_7d_roll",
    # Keyword signals from full corpus
    "n_lathicharge_kw",
    "n_bandh_kw",
    "n_tractor_kw",
    # Autoregressive surge lag features (safe: lag >= 4 days, no leakage)
    "surge_lag4",
    "surge_lag7",
    "surge_lag14",
    # Temporal features (day of week captures weekend/weekday protest cycle)
    "day_of_week",
    # National tweet volume (cross-region mobilisation signal)
    "national_n_posts",
    "national_n_posts_7d_roll",
    # Activity trend (is posting accelerating or decelerating?)
    "activity_trend",
    # Region identity dummies (reference = Andhra Pradesh & Telangana)
    "rgn_Bihar",
    "rgn_Delhi",
    "rgn_Gujarat",
    "rgn_Haryana",
    "rgn_Jammu and Kashmir",
    "rgn_Karnataka",
    "rgn_Kerala",
    "rgn_Maharashtra",
    "rgn_Punjab",
    "rgn_Rajasthan",
    "rgn_Tamil Nadu",
    "rgn_Uttar Pradesh",
    "rgn_West Bengal",
]


# ===========================================================================
# SECTION 1 — Data Loading & Splitting
# ===========================================================================

def load_and_split(
    features_path: str = FEATURES_PATH,
    train_cutoff: str  = TRAIN_CUTOFF,
    val_cutoff: str    = VAL_CUTOFF,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Loads features.csv and applies a temporal three-way split.

    Args:
        features_path: Path to features.csv.
        train_cutoff: Last date (inclusive) in the combined train+val window.
        val_cutoff: Last date (inclusive) for the model training sub-split.

    Returns:
        Tuple of (model_train_df, val_df, test_df).
    """
    df = pd.read_csv(features_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["region", "date"]).reset_index(drop=True)

    model_train = df[df["date"] <= val_cutoff].copy()
    val         = df[(df["date"] > val_cutoff) & (df["date"] <= train_cutoff)].copy()
    test        = df[df["date"] > train_cutoff].copy()

    print(f"  Model train : {len(model_train):,} rows | "
          f"{model_train['date'].min().date()} → {model_train['date'].max().date()} | "
          f"pos={model_train['protest_next_3d'].mean():.1%}")
    print(f"  Validation  : {len(val):,} rows | "
          f"{val['date'].min().date()} → {val['date'].max().date()} | "
          f"pos={val['protest_next_3d'].mean():.1%}")
    print(f"  Test        : {len(test):,} rows | "
          f"{test['date'].min().date()} → {test['date'].max().date()} | "
          f"pos={test['protest_next_3d'].mean():.1%}")

    return model_train, val, test


def get_xy(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts feature matrix X and label vector y.

    Args:
        df: DataFrame with FEATURE_COLS and 'protest_next_3d' columns.

    Returns:
        Tuple (X, y) as NumPy float32/int32 arrays.
    """
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df["protest_next_3d"].values.astype(np.int32)
    return X, y


# ===========================================================================
# SECTION 2 — XGBoost Model
# ===========================================================================

def train_xgboost_tuned(
    X_train: np.ndarray,
    y_train: np.ndarray,
    scale_pos_weight: float,
    n_iter: int = XGB_N_ITER,
    cv_folds: int = XGB_CV_FOLDS,
) -> xgb.XGBClassifier:
    """Trains XGBoost with RandomizedSearchCV over TimeSeriesSplit folds.

    Uses ROC-AUC as the CV scoring metric (threshold-independent) and returns
    the best estimator refitted on the full training data.

    Args:
        X_train: Training features.
        y_train: Training labels.
        scale_pos_weight: Ratio of negatives to positives for class imbalance.
        n_iter: Number of random hyperparameter combinations to try.
        cv_folds: Number of TimeSeriesSplit folds.

    Returns:
        Best XGBClassifier refitted on all training data.
    """
    tscv = TimeSeriesSplit(n_splits=cv_folds)

    base = xgb.XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )

    param_dist = {
        "n_estimators":     [100, 200, 300, 500],
        "max_depth":        [3, 4, 5, 6],
        "learning_rate":    [0.01, 0.03, 0.05, 0.1],
        "subsample":        [0.6, 0.7, 0.8, 0.9],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9],
        "min_child_weight": [1, 3, 5, 10],
        "gamma":            [0.0, 0.1, 0.5, 1.0],
        "reg_alpha":        [0.0, 0.1, 0.5, 1.0],
        "reg_lambda":       [0.5, 1.0, 1.5, 2.0],
    }

    search = RandomizedSearchCV(
        base,
        param_dist,
        n_iter=n_iter,
        cv=tscv,
        scoring="roc_auc",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        refit=True,     # refit best model on full X_train
        verbose=0,
    )
    search.fit(X_train, y_train)

    print(f"  Best CV ROC-AUC : {search.best_score_:.4f}")
    print(f"  Best params     : {search.best_params_}")

    return search.best_estimator_


def find_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Tuple[float, float]:
    """Finds the classification threshold maximising macro-F1 on a validation set.

    Avoids degenerate all-positive or all-negative operating points.

    Args:
        y_true: Ground-truth binary labels.
        y_prob: Predicted positive-class probabilities.

    Returns:
        Tuple of (best_threshold, val_pos_f1).
    """
    thresholds = np.arange(0.20, 0.80, 0.02)
    best_t, best_macro_f1 = 0.5, -1.0
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        # Never select a trivial all-0 or all-1 predictor
        if pred.sum() == 0 or pred.sum() == len(pred):
            continue
        mf1 = f1_score(y_true, pred, average="macro", zero_division=0)
        if mf1 > best_macro_f1:
            best_macro_f1 = mf1
            best_t = round(float(t), 2)
    val_pos_f1 = f1_score(y_true, (y_prob >= best_t).astype(int), zero_division=0)
    return best_t, val_pos_f1


# ===========================================================================
# SECTION 3 — LSTM (Pure NumPy)
# ===========================================================================

def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class NumpyLSTM:
    """Single-layer LSTM + linear head in pure NumPy.

    Architecture:
        Input[T, I] → LSTM(hidden=H) → last hidden → Linear(H → 1) → Sigmoid

    Training uses mini-batch SGD with BPTT (truncated to seq_len).
    Gradient clipping to [-5, 5] prevents exploding gradients.
    Class-weighted BCE loss handles the ~22% positive-rate imbalance.
    """

    def __init__(self, input_size: int, hidden_size: int = LSTM_HIDDEN,
                 lr: float = LSTM_LR, seed: int = RANDOM_SEED) -> None:
        rng = np.random.default_rng(seed)
        H, I = hidden_size, input_size

        # LSTM: concatenated [i, f, g, o] gate weight matrices
        self.Wx = rng.normal(0, 0.1, (4 * H, I)).astype(np.float32)
        self.Wh = rng.normal(0, 0.1, (4 * H, H)).astype(np.float32)
        self.b  = np.zeros(4 * H, dtype=np.float32)

        # Output linear layer
        self.Wo = rng.normal(0, 0.1, (1, H)).astype(np.float32)
        self.bo = np.zeros(1, dtype=np.float32)

        self.H  = H
        self.lr = lr

    # ------------------------------------------------------------------
    def _forward_seq(self, x_seq: np.ndarray) -> Tuple[np.ndarray, list]:
        T, _ = x_seq.shape
        H = self.H
        h = np.zeros(H, dtype=np.float32)
        c = np.zeros(H, dtype=np.float32)
        cache = []
        for t in range(T):
            x = x_seq[t]
            raw = self.Wx @ x + self.Wh @ h + self.b
            i = _sigmoid(raw[0:H]);    f = _sigmoid(raw[H:2*H])
            g = np.tanh(raw[2*H:3*H]); o = _sigmoid(raw[3*H:4*H])
            c = f * c + i * g
            h = o * np.tanh(c)
            cache.append((x, i, f, g, o, c, h, raw))
        return h, cache

    # ------------------------------------------------------------------
    def _backward(self, x_seq: np.ndarray, cache: list,
                  dh_next: np.ndarray) -> Dict[str, np.ndarray]:
        H = self.H
        dWx = np.zeros_like(self.Wx)
        dWh = np.zeros_like(self.Wh)
        db  = np.zeros_like(self.b)
        dh  = dh_next.copy()
        dc  = np.zeros(H, dtype=np.float32)

        for t in reversed(range(len(cache))):
            x, i, f, g, o, c, h, raw = cache[t]
            c_prev = cache[t-1][5] if t > 0 else np.zeros(H, dtype=np.float32)
            h_prev = cache[t-1][6] if t > 0 else np.zeros(H, dtype=np.float32)

            tanh_c = np.tanh(c)
            do = dh * tanh_c
            dc += dh * o * (1 - tanh_c**2)
            di = dc * g;  dg = dc * i;  df = dc * c_prev

            dgates = np.concatenate([
                di * i * (1 - i),     # sigmoid'(i)
                df * f * (1 - f),     # sigmoid'(f)
                dg * (1 - g**2),      # tanh'(g)
                do * o * (1 - o),     # sigmoid'(o)
            ])
            dgates = np.clip(dgates, -5, 5)

            dWx += np.outer(dgates, x)
            dWh += np.outer(dgates, h_prev)
            db  += dgates
            dh   = self.Wh.T @ dgates
            dc   = dc * f

        return {"dWx": dWx, "dWh": dWh, "db": db}

    # ------------------------------------------------------------------
    def predict_proba_seq(self, x_seq: np.ndarray) -> float:
        h, _ = self._forward_seq(x_seq)
        return float(_sigmoid(self.Wo @ h + self.bo)[0])

    # ------------------------------------------------------------------
    def fit(self, X_seq: np.ndarray, y: np.ndarray,
            epochs: int = LSTM_EPOCHS, batch_size: int = LSTM_BATCH,
            pos_weight: float = 1.0) -> None:
        """Trains with class-weighted binary cross-entropy.

        Args:
            X_seq: Shape [N, T, I] – sequences.
            y: Shape [N] – binary labels.
            epochs: Training epochs.
            batch_size: Mini-batch size.
            pos_weight: Weight multiplier for positive-class samples in loss.
                        Set to neg/pos ratio for severe imbalance.
        """
        N = len(X_seq)
        rng = np.random.default_rng(RANDOM_SEED)

        for epoch in range(epochs):
            perm    = rng.permutation(N)
            ep_loss = 0.0

            for start in range(0, N, batch_size):
                idx     = perm[start:start + batch_size]
                batch_X = X_seq[idx]
                batch_y = y[idx]
                bs      = len(idx)

                dWx_t = np.zeros_like(self.Wx)
                dWh_t = np.zeros_like(self.Wh)
                db_t  = np.zeros_like(self.b)
                dWo_t = np.zeros_like(self.Wo)
                dbo_t = np.zeros_like(self.bo)

                for x_i, yi in zip(batch_X, batch_y):
                    h, cache = self._forward_seq(x_i)
                    logit = self.Wo @ h + self.bo
                    prob  = float(_sigmoid(logit)[0])
                    prob  = max(1e-7, min(1 - 1e-7, prob))

                    # Class-weighted BCE loss
                    w = pos_weight if yi == 1 else 1.0
                    ep_loss += w * (-yi * np.log(prob) - (1 - yi) * np.log(1 - prob))

                    dloss  = w * (prob - yi)
                    dWo_t += dloss * h[np.newaxis, :]
                    dbo_t += dloss * np.ones_like(self.bo)
                    dh_last = dloss * self.Wo[0]

                    grads  = self._backward(x_i, cache, dh_last)
                    dWx_t += grads["dWx"]
                    dWh_t += grads["dWh"]
                    db_t  += grads["db"]

                self.Wx -= self.lr * dWx_t / bs
                self.Wh -= self.lr * dWh_t / bs
                self.b  -= self.lr * db_t  / bs
                self.Wo -= self.lr * dWo_t / bs
                self.bo -= self.lr * dbo_t / bs

            if (epoch + 1) % 10 == 0:
                print(f"      Epoch {epoch+1:3d}/{epochs} | loss={ep_loss/N:.4f}")

    # ------------------------------------------------------------------
    def save(self, path: str) -> None:
        np.savez(path, Wx=self.Wx, Wh=self.Wh, b=self.b,
                 Wo=self.Wo, bo=self.bo,
                 hidden_size=np.array([self.H]),
                 lr=np.array([self.lr]))
        print(f"  LSTM weights saved → {path}")

    @classmethod
    def load(cls, path: str) -> "NumpyLSTM":
        d = np.load(path)
        inst = cls(input_size=d["Wx"].shape[1],
                   hidden_size=int(d["hidden_size"][0]),
                   lr=float(d["lr"][0]))
        inst.Wx = d["Wx"]; inst.Wh = d["Wh"]; inst.b = d["b"]
        inst.Wo = d["Wo"]; inst.bo = d["bo"]
        return inst


# ===========================================================================
# SECTION 4 — Sequence Builder for LSTM
# ===========================================================================

def build_sequences(
    df: pd.DataFrame,
    scaler: StandardScaler,
    seq_len: int   = LSTM_SEQ_LEN,
    fit_scaler: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Converts flat features into 3-D (N, T, I) sequences for the LSTM.

    Each sample is a window of seq_len consecutive days for one region.
    Label = protest_next_3d at the LAST day of the window.

    Args:
        df: Feature DataFrame, sorted by [region, date].
        scaler: StandardScaler (fitted on model_train only).
        seq_len: Look-back window length in days.
        fit_scaler: If True, fits the scaler before transforming.

    Returns:
        Tuple (X_seq, y_seq, regions_seq, dates_seq).
    """
    df = df.sort_values(["region", "date"]).copy()

    if fit_scaler:
        scaler.fit(df[FEATURE_COLS].values)

    X_scaled = scaler.transform(df[FEATURE_COLS].values).astype(np.float32)
    y_all    = df["protest_next_3d"].values.astype(np.int32)
    reg_all  = df["region"].values
    date_all = df["date"].values

    X_seqs, y_seqs, regions, dates = [], [], [], []

    for region in df["region"].unique():
        mask = reg_all == region
        X_r  = X_scaled[mask]
        y_r  = y_all[mask]
        d_r  = date_all[mask]
        T_r  = len(X_r)

        for t in range(seq_len, T_r):
            X_seqs.append(X_r[t - seq_len:t])
            y_seqs.append(y_r[t])
            regions.append(region)
            dates.append(d_r[t])

    return (np.array(X_seqs,  dtype=np.float32),
            np.array(y_seqs,  dtype=np.int32),
            np.array(regions),
            np.array(dates))


# ===========================================================================
# SECTION 5 — Evaluation
# ===========================================================================

def evaluate(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Computes, prints, and returns full evaluation metrics.

    Args:
        name: Model name string.
        y_true: Ground-truth binary labels.
        y_pred: Predicted binary labels.
        y_prob: Predicted positive-class probabilities.
        threshold: Classification threshold used (for reporting).

    Returns:
        Dictionary of all metrics.
    """
    p  = precision_score(y_true, y_pred, zero_division=0)
    r  = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    cm     = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(y_true, y_pred, zero_division=0)

    metrics = {
        "model":            name,
        "threshold":        threshold,
        "precision":        round(p,   4),
        "recall":           round(r,   4),
        "f1":               round(f1,  4),
        "roc_auc":          round(auc, 4),
        "confusion_matrix": cm,
    }

    print(f"\n{'='*58}")
    print(f"  {name}  (threshold={threshold:.2f})")
    print(f"{'='*58}")
    print(f"  Precision : {p:.4f}")
    print(f"  Recall    : {r:.4f}")
    print(f"  F1        : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"\n  Confusion Matrix (rows=actual, cols=pred):")
    print(f"    TN={cm[0][0]:5d}  FP={cm[0][1]:5d}")
    print(f"    FN={cm[1][0]:5d}  TP={cm[1][1]:5d}")
    print(f"\n  Classification Report:\n{report}")

    return metrics


# ===========================================================================
# SECTION 6 — Main Pipeline
# ===========================================================================

def run_forecast(
    features_path: str = FEATURES_PATH,
    metrics_path:  str = METRICS_PATH,
    preds_path:    str = PREDS_PATH,
    models_dir:    str = MODELS_DIR,
) -> None:
    """Runs the full forecasting pipeline end-to-end.

    Args:
        features_path: Path to features.csv.
        metrics_path: Where to write metrics.json.
        preds_path: Where to write test_predictions.csv.
        models_dir: Directory for trained model files.
    """
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)

    print("=" * 60)
    print("MEMBER 3 — Forecasting Pipeline")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load & split
    # ------------------------------------------------------------------
    print(f"\n[1/7] Loading features and splitting …")
    model_train_df, val_df, test_df = load_and_split(features_path)

    # Also build combined train+val for final LSTM refit
    all_train_df = pd.concat([model_train_df, val_df]).sort_values(
        ["region", "date"]
    ).reset_index(drop=True)

    X_train, y_train = get_xy(model_train_df)
    X_val,   y_val   = get_xy(val_df)
    X_test,  y_test  = get_xy(test_df)

    neg = int((y_train == 0).sum())
    pos = int((y_train == 1).sum())
    scale_pos_weight = neg / max(pos, 1)
    print(f"  Class imbalance weight: {scale_pos_weight:.2f} (neg/pos)")

    # ------------------------------------------------------------------
    # 2. XGBoost – tune hyperparameters
    # ------------------------------------------------------------------
    print(f"\n[2/7] Tuning XGBoost (RandomizedSearch, {XGB_N_ITER} iters, "
          f"{XGB_CV_FOLDS}-fold TSS) …")
    xgb_model = train_xgboost_tuned(
        X_train, y_train, scale_pos_weight,
        n_iter=XGB_N_ITER, cv_folds=XGB_CV_FOLDS,
    )

    # ------------------------------------------------------------------
    # 3. XGBoost – tune threshold on validation set
    # ------------------------------------------------------------------
    print("\n[3/7] Tuning XGBoost threshold on validation set …")
    xgb_val_prob = xgb_model.predict_proba(X_val)[:, 1]
    xgb_thresh, xgb_val_f1 = find_best_threshold(y_val, xgb_val_prob)
    print(f"  Optimal threshold: {xgb_thresh:.2f}  (val F1={xgb_val_f1:.4f})")

    # Save model
    xgb_model.save_model(XGB_MODEL_PATH)
    print(f"  XGBoost model saved → {XGB_MODEL_PATH}")

    # Evaluate on test set
    xgb_test_prob = xgb_model.predict_proba(X_test)[:, 1]
    xgb_test_pred = (xgb_test_prob >= xgb_thresh).astype(int)
    xgb_metrics   = evaluate("XGBoost", y_test, xgb_test_pred,
                              xgb_test_prob, threshold=xgb_thresh)

    # ------------------------------------------------------------------
    # 4. Scaler + LSTM sequences
    # ------------------------------------------------------------------
    print("\n[4/7] Building LSTM sequences …")
    scaler = StandardScaler()
    X_seq_tr, y_seq_tr, _, _ = build_sequences(
        model_train_df, scaler, seq_len=LSTM_SEQ_LEN, fit_scaler=True
    )
    X_seq_val, y_seq_val, _, _ = build_sequences(
        val_df, scaler, seq_len=LSTM_SEQ_LEN, fit_scaler=False
    )
    # For final test evaluation, build from all_train so the LSTM sees
    # the first seq_len days of test; then predict on test sequences.
    X_seq_test, y_seq_test, reg_seq_test, date_seq_test = build_sequences(
        test_df, scaler, seq_len=LSTM_SEQ_LEN, fit_scaler=False
    )

    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"  Scaler saved → {SCALER_PATH}")
    print(f"  LSTM train seqs : {X_seq_tr.shape}  "
          f"| val: {X_seq_val.shape}  | test: {X_seq_test.shape}")

    # ------------------------------------------------------------------
    # 5. LSTM – train with class-weighted loss
    # ------------------------------------------------------------------
    print(f"\n[5/7] Training LSTM (hidden={LSTM_HIDDEN}, seq_len={LSTM_SEQ_LEN}, "
          f"epochs={LSTM_EPOCHS}, pos_weight={scale_pos_weight:.2f}) …")
    lstm = NumpyLSTM(input_size=len(FEATURE_COLS),
                     hidden_size=LSTM_HIDDEN, lr=LSTM_LR)
    lstm.fit(X_seq_tr, y_seq_tr,
             epochs=LSTM_EPOCHS, batch_size=LSTM_BATCH,
             pos_weight=scale_pos_weight)
    lstm.save(LSTM_WEIGHTS_PATH)

    # ------------------------------------------------------------------
    # 6. LSTM – tune threshold on validation set
    # ------------------------------------------------------------------
    print("\n[6/7] Tuning LSTM threshold on validation set …")
    lstm_val_prob = np.array(
        [lstm.predict_proba_seq(x) for x in X_seq_val], dtype=np.float32
    )
    lstm_thresh, lstm_val_f1 = find_best_threshold(y_seq_val, lstm_val_prob)
    print(f"  Optimal threshold: {lstm_thresh:.2f}  (val F1={lstm_val_f1:.4f})")

    # Evaluate on test set
    lstm_test_prob = np.array(
        [lstm.predict_proba_seq(x) for x in X_seq_test], dtype=np.float32
    )
    lstm_test_pred = (lstm_test_prob >= lstm_thresh).astype(int)
    lstm_metrics   = evaluate("LSTM (NumPy)", y_seq_test, lstm_test_pred,
                               lstm_test_prob, threshold=lstm_thresh)

    # ------------------------------------------------------------------
    # 7. Compare, save metrics + best-model predictions
    # ------------------------------------------------------------------
    print("\n[7/7] Comparing models and saving outputs …")
    xgb_f1  = xgb_metrics["f1"]
    lstm_f1 = lstm_metrics["f1"]

    print(f"\n  XGBoost  — test F1={xgb_f1:.4f} | ROC-AUC={xgb_metrics['roc_auc']:.4f}")
    print(f"  LSTM     — test F1={lstm_f1:.4f} | ROC-AUC={lstm_metrics['roc_auc']:.4f}")

    if xgb_f1 >= lstm_f1:
        best_name    = "XGBoost"
        best_pred    = xgb_test_pred
        best_prob    = xgb_test_prob
        best_y       = y_test
        best_regions = test_df["region"].values
        best_dates   = test_df["date"].values
    else:
        best_name    = "LSTM (NumPy)"
        best_pred    = lstm_test_pred
        best_prob    = lstm_test_prob
        best_y       = y_seq_test
        best_regions = reg_seq_test
        best_dates   = date_seq_test

    print(f"\n  ★ Best model: {best_name}  (test F1={max(xgb_f1, lstm_f1):.4f})")

    # Save metrics
    all_metrics = {
        "train_cutoff":          TRAIN_CUTOFF,
        "val_cutoff":            VAL_CUTOFF,
        "positive_rate_train":   round(float(y_train.mean()), 4),
        "positive_rate_val":     round(float(y_val.mean()),   4),
        "positive_rate_test":    round(float(y_test.mean()),  4),
        "best_model":            best_name,
        "xgboost":               xgb_metrics,
        "lstm":                  lstm_metrics,
    }
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"  Metrics saved → {metrics_path}")

    # Save best-model predictions
    preds_df = pd.DataFrame({
        "region":        best_regions,
        "date":          best_dates,
        "y_true":        best_y,
        "y_pred":        best_pred,
        "prob_positive": np.round(best_prob, 4),
        "model":         best_name,
    })
    preds_df.to_csv(preds_path, index=False)
    print(f"  Predictions saved → {preds_path}")

    print("\n" + "=" * 60)
    print("  FORECASTING PIPELINE COMPLETE")
    print(f"  Best model : {best_name}")
    print(f"  Test F1    : {max(xgb_f1, lstm_f1):.4f}")
    print(f"  Test AUC   : {all_metrics[best_name.lower().replace(' (numpy)','').replace(' ','')]['roc_auc']:.4f}"
          if best_name.lower().replace(" (numpy)", "").replace(" ", "") in all_metrics
          else "")
    print("=" * 60)


def main() -> None:
    """Main entry point."""
    run_forecast()


if __name__ == "__main__":
    main()
