"""Common model interface, naive baseline and metrics.
 
All models work on the full, hourly, gap-free feature table indexed by `ts`:
    fit(df, train_end)            - learn using only information up to `train_end`
    predict_origins(df, origins)  - forecast y(t+24h) for every origin t using data <= t
This single interface is used for validation (many origins) and for live forecasting
(one origin = newest row), so training and serving can never diverge.
"""
from __future__ import annotations
 
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
 
from .. import config as C
from ..features.engineering import FEATURE_COLS
 
CLIP = {
    "aqi": (0, 500), "temp": (-30, 60), "precip_mm": (0, 300), "rain": (0, 1), "humidity": (0, 100),
    "uv": (0, 16), "wind_speed": (0, 60), "wind_dir_sin": (-1, 1), "wind_dir_cos": (-1, 1),
}
 
 
def clip_pred(metric: str, x):
    lo, hi = CLIP[metric]
    return np.clip(x, lo, hi)
 
 
def regression_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[ok], y_pred[ok]
    if len(y_true) < 2:
        return {"rmse": np.nan, "mae": np.nan, "r2": np.nan, "n": int(len(y_true))}
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "n": int(len(y_true)),
    }
 
 
def train_origins(df: pd.DataFrame, metric: str, train_end: pd.Timestamp) -> pd.DataFrame:
    """Rows usable for supervised training: complete features, known target, and the target
    time (t+24h) not later than train_end -> no leakage into the validation window."""
    cutoff = train_end - pd.Timedelta(hours=C.HORIZON)
    sub = df.loc[:cutoff]
    return sub.dropna(subset=FEATURE_COLS + [f"target_{metric}"])
 
 
class BaseModel:
    family = "base"
    name = "base"
 
    def __init__(self, metric: str):
        self.metric = metric
 
    def fit(self, df: pd.DataFrame, train_end: pd.Timestamp) -> "BaseModel":
        return self
 
    def predict_origins(self, df: pd.DataFrame, origins: pd.DatetimeIndex) -> pd.Series:
        raise NotImplementedError
 
 
class NaiveModel(BaseModel):
    """Baseline: the value from 24 hours ago.  For a forecast of y(t+24) issued at t this is
    simply y(t): 'tomorrow at this hour looks like today at this hour'."""
    family = "baseline"
    name = "naive_24h"
 
    def predict_origins(self, df, origins):
        return clip_pred(self.metric, df.loc[origins, self.metric]).rename(self.metric)
