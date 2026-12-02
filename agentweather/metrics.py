"""Evaluation helpers.

The EDA shows that several targets are almost perfectly autocorrelated at 24 h (uv 0.98,
temp 0.97, humidity 0.84). A model that simply repeats yesterday's value therefore scores very
well on R²/RMSE, which makes raw accuracy a misleading headline number. Everything here exists to
report a model against that persistence baseline instead.

`skill_score` = 1 - model_error / baseline_error. Positive means the model beats "same as
yesterday"; zero means it is no better; negative means it is worse.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# Metrics whose target is a probability/class, evaluated with PR-AUC rather than R².
CLASSIFICATION_METRICS = {"rain"}


def persistence_baseline(feats: pd.DataFrame, metric: str, horizon: int = C.HORIZON) -> pd.Series:
    """Prediction = the value `horizon` hours before the target time.

    feats must be sorted by ts. For a target column `target_<metric>` at time t (which is the
    value at t+horizon), the matching naive prediction is the value at t, i.e. the column
    `<metric>` itself. Returned aligned to feats' index.
    """
    return pd.to_numeric(feats[metric], errors="coerce")


def _err(y_true: np.ndarray, y_pred: np.ndarray, kind: str) -> float:
    if kind == "mae":
        return float(np.mean(np.abs(y_true - y_pred)))
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def skill_score(y_true, y_pred, y_naive, kind: str = "rmse") -> float:
    """1 - model_error / naive_error. >0 beats persistence, <0 is worse than doing nothing."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_naive = np.asarray(y_naive, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & np.isfinite(y_naive)
    if mask.sum() == 0:
        return float("nan")
    base = _err(y_true[mask], y_naive[mask], kind)
    if base == 0:
        return float("nan")
    return float(1.0 - _err(y_true[mask], y_pred[mask], kind) / base)


def regression_report(y_true, y_pred, y_naive) -> dict:
    """RMSE/MAE for model and baseline, plus the skill score that actually matters."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_naive = np.asarray(y_naive, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    ss_tot = float(np.sum((yt - yt.mean()) ** 2)) if len(yt) else 0.0
    ss_res = float(np.sum((yt - yp) ** 2)) if len(yt) else 0.0
    return {
        "n": int(mask.sum()),
        "rmse": _err(yt, yp, "rmse"),
        "mae": _err(yt, yp, "mae"),
        "r2": 1.0 - ss_res / ss_tot if ss_tot else float("nan"),
        "baseline_rmse": _err(y_true[mask], y_naive[mask], "rmse"),
        "skill_rmse": skill_score(y_true, y_pred, y_naive, "rmse"),
        "skill_mae": skill_score(y_true, y_pred, y_naive, "mae"),
    }


def classification_report(y_true, y_prob, threshold: float = 0.5) -> dict:
    """PR-AUC and F1 for a 0/1 target.

    Accuracy is deliberately not the headline: `rain` is ~7% positive, so predicting "no rain"
    always scores ~93% accuracy while being useless.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    yt, yp = y_true[mask], y_prob[mask]
    out: dict = {"n": int(mask.sum()), "positive_rate": float(yt.mean()) if len(yt) else float("nan")}
    if len(yt) == 0:
        return out
    try:
        from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

        out["pr_auc"] = float(average_precision_score(yt, yp)) if yt.min() != yt.max() else float("nan")
        out["roc_auc"] = float(roc_auc_score(yt, yp)) if yt.min() != yt.max() else float("nan")
        out["f1"] = float(f1_score(yt, (yp >= threshold).astype(int), zero_division=0))
    except ImportError:  # sklearn is a pipeline-only dependency
        out["note"] = "scikit-learn not installed"
    out["accuracy"] = float(np.mean((yp >= threshold) == yt))
    return out


def evaluate_target(feats: pd.DataFrame, metric: str, y_pred, horizon: int = C.HORIZON) -> dict:
    """Score one metric's predictions against the persistence baseline.

    feats must be the rows the predictions correspond to, sorted by ts.
    """
    y_true = feats[f"target_{metric}"].to_numpy()
    y_naive = persistence_baseline(feats, metric, horizon).to_numpy()
    if metric in CLASSIFICATION_METRICS:
        return classification_report(y_true, y_pred)
    return regression_report(y_true, y_pred, y_naive)
