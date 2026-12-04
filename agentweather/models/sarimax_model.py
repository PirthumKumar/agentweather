"""Statistical family: SARIMAX = ARMA(1,1) errors + daily Fourier terms as exogenous regressors.
 
A full seasonal (24h) SARIMAX is extremely slow on hourly data, so the daily seasonality is
modelled with Fourier terms (a standard trick, see Hyndman FPP3 ch.12). Parameters are fitted
once on the training window; for each forecast origin the Kalman filter is *applied* to the
last 7 days of observations with those fixed parameters (`smooth`) and rolled 24 steps ahead.
"""
from __future__ import annotations
 
import logging
import warnings
 
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
 
from .. import config as C
from .base import BaseModel, clip_pred
 
log = logging.getLogger(__name__)
ORDER = (1, 0, 1)
WINDOW = 24 * 7
FIT_TAIL = 24 * 60
 
 
def _fourier(index: pd.DatetimeIndex, k: int = 2) -> np.ndarray:
    h = index.hour.values + index.minute.values / 60
    cols = []
    for i in range(1, k + 1):
        cols += [np.sin(2 * np.pi * i * h / 24), np.cos(2 * np.pi * i * h / 24)]
    return np.column_stack(cols)
 
 
class SarimaxModel(BaseModel):
    family = "statistical"
    name = "sarimax"
 
    def __init__(self, metric: str):
        super().__init__(metric)
        self.params = None
        self.fallback_mean = 0.0
 
    def fit(self, df, train_end):
        y = df.loc[:train_end, self.metric].tail(FIT_TAIL)
        self.fallback_mean = float(y.mean())
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod = SARIMAX(y.values, exog=_fourier(y.index), order=ORDER, trend="c")
                res = mod.fit(disp=False, maxiter=60)
            self.params = np.asarray(res.params)
        except Exception as exc:  # pragma: no cover - numerical failure
            log.warning("SARIMAX fit failed for %s: %s (using mean fallback)", self.metric, exc)
            self.params = None
        return self
 
    def predict_origins(self, df, origins):
        preds = []
        series = df[self.metric]
        for t in origins:
            if self.params is None:
                preds.append(self.fallback_mean)
                continue
            w = series.loc[: t].tail(WINDOW)
            fidx = pd.date_range(t + pd.Timedelta(hours=1), periods=C.HORIZON, freq="h")
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    mod = SARIMAX(w.values, exog=_fourier(w.index), order=ORDER, trend="c")
                    r = mod.smooth(self.params)
                    fc = r.forecast(C.HORIZON, exog=_fourier(fidx))
                preds.append(float(np.asarray(fc)[-1]))
            except Exception:  # pragma: no cover
                preds.append(self.fallback_mean)
        return pd.Series(clip_pred(self.metric, np.array(preds)), index=origins, name=self.metric)
