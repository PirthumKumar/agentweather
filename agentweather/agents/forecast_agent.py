"""Forecast Agent: latest features + champion models -> 24h-ahead forecast of every metric -> ledger."""
from __future__ import annotations
 
import logging
import time

import pandas as pd
 
from .. import config as C
from ..features.engineering import decode_wind_dir
from ..models.base import NaiveModel
from .logs import RunLog, utcnow
 
log = logging.getLogger(__name__)
HISTORY_ROWS = 24 * 14
 
 
def load_recent_features(store, rows: int = HISTORY_ROWS) -> pd.DataFrame:
    df = store.read(C.FG_FEATURES)
    if df.empty:
        raise RuntimeError("No features in the store - run the backfill / feature pipeline first")
    df = df.sort_values("ts").drop_duplicates("ts", keep="last").tail(rows).set_index("ts").asfreq("h")
    return df
 
 
def predict_dict(df: pd.DataFrame, registry, origin: pd.Timestamp, run_log: RunLog | None = None):
    """Return ({metric: value}, {metric: (model_name, version, family)}) for one origin."""
    raw, used = {}, {}
    for metric in C.METRICS:
        model, info = registry.get_champion(metric)
        if model is None:
            if run_log:
                run_log.failure("forecast_agent", "model", "no_champion",
                                f"No registered model for {metric}; using naive baseline", resolution="naive fallback")
            model, info = NaiveModel(metric), {"model_name": "naive_24h", "version": 0, "family": "baseline"}
        try:
            raw[metric] = float(model.predict_origins(df, pd.DatetimeIndex([origin])).iloc[0])
        except Exception as exc:
            if run_log:
                run_log.failure("forecast_agent", "model", "predict_error", f"{metric}: {exc!r}", resolution="naive fallback")
            raw[metric] = float(NaiveModel(metric).predict_origins(df, pd.DatetimeIndex([origin])).iloc[0])
            info = {"model_name": "naive_24h", "version": 0, "family": "baseline"}
        used[metric] = (info.get("model_name"), int(info.get("version", 0)), info.get("family"))
    return raw, used
 
 
def to_forecast_dict(raw: dict) -> dict:
    """Human-facing forecast: wind direction decoded from sin/cos, rain flag -> probability."""
    return {
        "aqi": raw["aqi"], "temp": raw["temp"], "precip_mm": raw["precip_mm"], "rain_prob": raw["rain"],
        "humidity": raw["humidity"], "uv": raw["uv"], "wind_speed": raw["wind_speed"],
        "wind_dir": decode_wind_dir(raw["wind_dir_sin"], raw["wind_dir_cos"]),
    }
 
 
def ledger_rows(origin: pd.Timestamp, raw: dict, used: dict) -> list[dict]:
    rows = []
    for metric, value in raw.items():
        name, version, family = used[metric]
        rows.append({"forecast_id": f"{origin:%Y%m%d%H}_{metric}", "issued_at": origin,
                     "target_ts": origin + pd.Timedelta(hours=C.HORIZON), "metric_name": metric,
                     "forecast_value": float(value), "model_name": name, "model_version": version,
                     "model_family": family, "written_at": utcnow()})
    return rows
 
 
class _CachedRegistry:
    """Load each champion once per run, not once per forecast hour."""

    def __init__(self, registry):
        self.registry, self.cache = registry, {}

    def get_champion(self, metric):
        if metric not in self.cache:
            self.cache[metric] = self.registry.get_champion(metric)
        return self.cache[metric]


def fill_outlook(store, registry, df: pd.DataFrame, run_log: RunLog) -> None:
    """Add the forecasts still missing for the earlier hours of the last day. Their targets are
    all in the future, so the dashboard gets a full next-24h curve even if hourly runs were skipped."""
    ledger = store.read(C.FG_LEDGER)
    have = set(ledger["forecast_id"]) if not ledger.empty else set()
    for past in df.index[-C.HORIZON:-1]:
        if pd.isna(df.at[past, "temp"]) or f"{past:%Y%m%d%H}_temp" in have:
            continue
        raw, used = predict_dict(df, registry, past)
        for r in ledger_rows(past, raw, used):
            run_log.add(C.FG_LEDGER, **r)


def next_day_outlook(store, run_log: RunLog, origin: pd.Timestamp) -> list[dict]:
    """The newest forecast of each of the next 24 hours (the same values the dashboard shows)."""
    ledger = pd.concat([store.read(C.FG_LEDGER), pd.DataFrame(run_log.buf[C.FG_LEDGER])], ignore_index=True)
    ledger = ledger[(ledger.target_ts > origin) & (ledger.target_ts <= origin + pd.Timedelta(hours=C.HORIZON))]
    ledger = ledger.sort_values("issued_at", kind="stable").drop_duplicates(["metric_name", "target_ts"], keep="last")
    wide = ledger.pivot(index="target_ts", columns="metric_name", values="forecast_value").sort_index()
    wide = wide.reindex(columns=C.METRICS).dropna()
    return [{**to_forecast_dict(row), "target_ts": ts} for ts, row in wide.to_dict("index").items()]


def run(store, registry, run_log: RunLog) -> dict:
    # Retry the read: the Feature Store read occasionally comes back short while its offline
    # table is being rewritten, and forecasting from a stale origin silently freezes the ledger
    # (every hourly run then re-issues "tomorrow" from the same old day). A fresh origin matters
    # more than a little latency, so a run that still reads stale data fails loudly instead.
    df = load_recent_features(store)
    for _ in range(2):
        origin = df.index.max()
        if (pd.Timestamp(utcnow()) - origin) <= pd.Timedelta(hours=3):
            break
        time.sleep(30)
        df = load_recent_features(store)
    origin = df.index.max()
    age_h = (pd.Timestamp(utcnow()) - origin) / pd.Timedelta(hours=1)
    msg_extra = ""
    if age_h > 3:
        run_log.failure("forecast_agent", "data", "stale_features",
                        f"Newest features are {age_h:.1f} h old (origin {origin})", resolution="forecast from stale data")
    registry = _CachedRegistry(registry)
    raw, used = predict_dict(df, registry, origin, run_log)
    for r in ledger_rows(origin, raw, used):
        run_log.add(C.FG_LEDGER, **r)
    fill_outlook(store, registry, df, run_log)
    fc = to_forecast_dict(raw)
    return {"origin": origin, "target_ts": origin + pd.Timedelta(hours=C.HORIZON), "forecast": fc,
            "outlook": next_day_outlook(store, run_log, origin),
            "raw_forecast": raw, "models_used": {m: u[0] for m, u in used.items()},
            "message": f"Forecast for {origin + pd.Timedelta(hours=C.HORIZON)} UTC issued from {origin} UTC{msg_extra}"}
