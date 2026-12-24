"""Training pipeline core: fetch features -> time split -> train 5 candidates per target ->
compare with the naive baseline -> promote champion ONLY if better -> log everything.
 
Candidates per target:   naive_24h (baseline) | SARIMAX (statistical) | Ridge + Random Forest
                         (classical ML) | LSTM (deep learning)
"""
from __future__ import annotations
 
import json
import logging
import uuid
from datetime import datetime, timezone
 
import numpy as np
import pandas as pd
 
from .. import config as C
from ..features.engineering import BASE_COLS, CORE, TARGET_COLS, FEATURE_COLS
from ..models.base import NaiveModel, regression_metrics
from ..models.lstm_model import TORCH_OK, LSTMModel
from ..models.sarimax_model import SarimaxModel
from ..models.sklearn_models import RandomForestModel, RidgeModel
 
log = logging.getLogger(__name__)
 
 
def load_feature_frame(store) -> pd.DataFrame:
    df = store.read(C.FG_FEATURES)
    if df.empty:
        raise RuntimeError("Feature store is empty - run the backfill first")
    df = df.sort_values("ts").drop_duplicates("ts", keep="last").set_index("ts")
    df = df.asfreq("h")  # strict hourly grid
    return df
 
 
def split_points(df: pd.DataFrame):
    last = df.index.max()
    last_origin = last - pd.Timedelta(hours=C.HORIZON)           # newest origin that has a target
    val_start = last_origin - pd.Timedelta(days=C.VAL_DAYS) + pd.Timedelta(hours=1)
    train_end = val_start - pd.Timedelta(hours=1)
    origins = df.index[(df.index >= val_start) & (df.index <= last_origin)][:: C.EVAL_STRIDE]
    return train_end, origins
 
 
def candidate_models(metric: str):
    models = [NaiveModel(metric), SarimaxModel(metric), RidgeModel(metric), RandomForestModel(metric)]
    if TORCH_OK:
        models.append(LSTMModel(metric))
    else:
        log.warning("PyTorch missing - LSTM skipped (install requirements-pipeline.txt)")
    return models
 
 
def _rmse_of(model, df, origins, metric) -> float:
    pred = model.predict_origins(df, origins)
    m = regression_metrics(df.loc[origins, f"target_{metric}"], pred)
    return m["rmse"]
 
 
def run_training(store, registry, reason: str = "scheduled", metrics: list[str] | None = None,
                 explain: bool = True) -> pd.DataFrame:
    df = load_feature_frame(store)
    n_usable = int(df.dropna(subset=FEATURE_COLS + TARGET_COLS).shape[0])
    if n_usable < C.MIN_TRAIN_ROWS:
        raise RuntimeError(f"Only {n_usable} usable rows; need >= {C.MIN_TRAIN_ROWS}. Run the backfill.")
    train_end, origins = split_points(df)
    log.info("train_end=%s  validation origins=%d (%s -> %s)", train_end, len(origins), origins.min(), origins.max())
 
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    run_label = now.strftime("%Y%m%dT%H%M%S")
    rows, fitted_rf = [], {}
    for metric in (metrics or C.METRICS):
        y_true = df.loc[origins, f"target_{metric}"]
        results = []
        for model in candidate_models(metric):
            try:
                model.fit(df, train_end)
                pred = model.predict_origins(df, origins)
                m = regression_metrics(y_true, pred)
            except Exception as exc:  # one failing family must not kill the pipeline
                log.exception("%s/%s failed: %s", metric, model.name, exc)
                continue
            results.append((model, m))
            if model.name == "random_forest":
                fitted_rf[metric] = model
            log.info("%-13s %-14s RMSE=%.4f MAE=%.4f R2=%.3f", metric, model.name, m["rmse"], m["mae"], m["r2"])
        naive_rmse = next(m["rmse"] for mdl, m in results if mdl.name == "naive_24h")
 
        best_model, best_m = min(results, key=lambda r: np.inf if np.isnan(r[1]["rmse"]) else r[1]["rmse"])
        # ---- champion / challenger: re-score the CURRENT champion on the SAME validation window
        champ, champ_info = registry.get_champion(metric)
        champ_rmse = _rmse_of(champ, df, origins, metric) if champ is not None else np.inf
        promoted = bool(best_m["rmse"] < champ_rmse * (1 - 1e-6))  # ignore float rounding noise
        version = champ_info["version"] if champ_info else None
        if promoted:
            info = {"family": best_model.family, "model_name": best_model.name, "val_rmse": best_m["rmse"],
                    "val_mae": best_m["mae"], "val_r2": best_m["r2"], "naive_rmse": naive_rmse,
                    "trained_at": now.isoformat(), "train_end": str(train_end), "reason": reason}
            version = registry.register(metric, best_model, info)
            log.info("PROMOTED %s -> v%s (%s, RMSE %.4f < champion %.4f)", metric, version,
                     best_model.name, best_m["rmse"], champ_rmse)
            champion_name, champion_family = best_model.name, best_model.family
        else:
            log.info("KEPT champion for %s (v%s %s, RMSE %.4f <= challenger %.4f)", metric, version,
                     champ_info.get("model_name"), champ_rmse, best_m["rmse"])
            champion_name, champion_family = champ_info.get("model_name"), champ_info.get("family")
 
        for model, m in results:
            is_champ = model.name == champion_name
            rows.append({
                "run_id": f"{run_label}_{metric}_{model.name}", "trained_at": now, "metric_name": metric,
                "model_name": model.name, "family": model.family, "rmse": m["rmse"], "mae": m["mae"],
                "r2": m["r2"], "n_val": m["n"], "naive_rmse": naive_rmse,
                "skill_vs_naive": 1 - m["rmse"] / naive_rmse if naive_rmse else np.nan,
                "beats_baseline": bool(m["rmse"] < naive_rmse) and model.name != "naive_24h",
                "is_champion": bool(is_champ), "promoted": bool(is_champ and promoted),
                "champion_val_rmse": float(min(champ_rmse, best_m["rmse"])) if is_champ else np.nan,
                "model_version": int(version) if version else 0, "reason": reason,
            })
    summary = pd.DataFrame(rows)
    store.append(C.FG_MODEL_METRICS, summary)
    _save_drift_reference(store, df, train_end, now)
    if explain:
        try:
            from .explain import explain_models
            explain_models(store, df, train_end, origins, fitted_rf, now)
        except Exception as exc:  # explainability must never block model promotion
            log.exception("Explainability step failed: %s", exc)
    return summary
 
 
def _save_drift_reference(store, df: pd.DataFrame, train_end, now) -> None:
    """Store decile edges + expected bin proportions of each core variable in the TRAINING
    window. The Drift Agent compares live data against them with the PSI statistic."""
    tr = df.loc[:train_end]
    rows = []
    for v in CORE:
        x = tr[v].dropna().values
        edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
        inner = np.r_[-np.inf, edges[1:-1], np.inf]
        counts, _ = np.histogram(x, bins=inner)
        rows.append({"ref_id": f"{now:%Y%m%dT%H%M%S}_{v}", "trained_at": now, "metric_name": v,
                     "edges_json": json.dumps([float(e) for e in edges[1:-1]]),
                     "expected_json": json.dumps((counts / counts.sum()).tolist()),
                     "n_train": int(len(x)), "mean": float(x.mean()), "std": float(x.std())})
    store.append(C.FG_DRIFT_REF, pd.DataFrame(rows))
