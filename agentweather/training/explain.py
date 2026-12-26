"""Explainability, stored in the table `explainability` that the dashboard plots.

* permutation importance for the model IN USE of every target (works for any model family,
  including SARIMAX and the LSTM): how much worse the error gets when one input is shuffled
* SHAP (global) and LIME (local) for a tabular model of every target: the model in use when it
  is Ridge or Random Forest, otherwise the Random Forest
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .. import config as C
from ..features.engineering import FEATURE_COLS, SEQ_COLS
from ..models.base import train_origins

log = logging.getLogger(__name__)


def _inputs(model, metric: str) -> list[str]:
    """The table columns a model reads."""
    return {"classical_ml": FEATURE_COLS, "deep_learning": SEQ_COLS}.get(model.family, [metric])


def permutation_importance(model, df, metric: str, origins) -> pd.Series:
    def rmse(table):
        err = model.predict_origins(table, origins) - df.loc[origins, f"target_{metric}"]
        return float(np.sqrt(np.nanmean(err ** 2)))

    base = rmse(df)
    rng = np.random.default_rng(C.SEED)
    # shuffle the validation period (plus the history that sequence models look back on)
    part = df.index[(df.index >= origins.min() - pd.Timedelta(days=7)) & (df.index <= origins.max())]
    out = {}
    for col in _inputs(model, metric):
        shuffled = df.copy()
        shuffled.loc[part, col] = rng.permutation(df.loc[part, col].values)
        out[col] = rmse(shuffled) - base
    return pd.Series(out).nlargest(15)


def _tabular_shap(model, Xtr: pd.DataFrame, sample: pd.DataFrame):
    import shap

    if model.name == "ridge":
        scaler, ridge = model.model[0], model.model[-1]
        return shap.LinearExplainer(ridge, scaler.transform(Xtr.values)).shap_values(scaler.transform(sample.values))
    return shap.TreeExplainer(model.model).shap_values(sample.values)


def explain_models(store, df, train_end, origins, rf_models: dict, champions: dict, now) -> None:
    rows = []

    def add(metric, method, model_name, values):
        for f, v in values:
            rows.append({"explain_id": f"{now:%Y%m%dT%H%M%S}_{metric}_{method}_{f}", "trained_at": now,
                         "metric_name": metric, "method": method, "model_name": model_name,
                         "feature_name": f, "weight": float(v)})

    for metric, champ in champions.items():
        if champ is None:
            continue
        try:
            add(metric, "permutation", champ.name, permutation_importance(champ, df, metric, origins).items())
        except Exception as exc:  # one model must not stop the others
            log.exception("Permutation importance failed for %s: %s", metric, exc)
        m = champ if champ.family == "classical_ml" else rf_models.get(metric)
        if m is None:
            continue
        try:
            from lime.lime_tabular import LimeTabularExplainer

            Xtr = train_origins(df, metric, train_end)[FEATURE_COLS].fillna(m.medians)
            Xv = df.loc[origins, FEATURE_COLS].fillna(m.medians)
            # ---- SHAP: mean |SHAP value| over validation rows
            sample = Xv.sample(min(150, len(Xv)), random_state=C.SEED)
            sv = _tabular_shap(m, Xtr, sample)
            imp = pd.Series(np.abs(np.asarray(sv)).mean(axis=0), index=FEATURE_COLS).nlargest(15)
            add(metric, "shap", m.name, imp.items())
            # ---- LIME: explain the newest validation forecast
            lime = LimeTabularExplainer(Xtr.values, feature_names=FEATURE_COLS, mode="regression",
                                        random_state=C.SEED, discretize_continuous=True)
            exp = lime.explain_instance(Xv.values[-1], m.model.predict, num_features=10)
            add(metric, "lime", m.name, exp.as_list())
        except Exception as exc:
            log.exception("SHAP/LIME failed for %s: %s", metric, exc)
    store.append(C.FG_EXPLAIN, pd.DataFrame(rows))
    log.info("Stored %d explanation rows", len(rows))
