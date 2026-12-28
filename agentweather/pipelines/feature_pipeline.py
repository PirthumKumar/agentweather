# HOURLY feature pipeline run by GitHub Actions
from __future__ import annotations
 
import logging
 
import numpy as np
import pandas as pd

 
from .. import config as C
from ..features.engineering import BASE_COLS, build_feature_table
from ..features.fusion import conform_raw, fuse
from ..sources import aqicn, openmeteo, openweather
from ..storage import get_store
 
log = logging.getLogger("feature_pipeline")
HISTORY_HOURS = 24 * 8   # enough context for lag_24 / roll_24 and for filling targets of older rows
 
 
def fetch_live_raw(now: pd.Timestamp, since: pd.Timestamp | None = None) -> pd.DataFrame:
    """Raw rows from `since` (default: the current hour) up to `now`; sources that fail are left NaN.

    Open-Meteo is asked for several past days on EVERY run, so a skipped hour is repaired on the
    next run instead of leaving a permanent hole (the hourly cron does not fire reliably).
    `since` also lets the caller extend the window when the Feature Store already holds data.
    """
    since = now if since is None else min(since, now)
    days = max(C.INGEST_LOOKBACK_DAYS, int((now - since) / pd.Timedelta(days=1)) + 1)
    om = openmeteo.fetch_recent(past_days=days)
    if not om.empty:
        om = om[(om.ts >= since) & (om.ts <= now)]
    if om.empty:
        om = pd.DataFrame({"ts": [now]})
    rows = om.copy()
    # OpenWeather / AQICN only report the current hour, so they top up the newest row.
    live = {"ts": now}
    live.update(openweather.fetch_current())
    live.update(aqicn.fetch_current())
    newest = rows["ts"] == now
    if newest.any():
        for k, v in live.items():
            if k != "ts" and v is not None:
                rows.loc[newest, k] = v
    else:
        rows = pd.concat([rows, pd.DataFrame([live])], ignore_index=True)
    return rows.sort_values("ts").reset_index(drop=True)
 
 
def keep_stored(raw_new: pd.DataFrame, stored: pd.DataFrame) -> pd.DataFrame:
    """Fill gaps in the new raw rows with the values already stored for the same hour.

    OpenWeather and AQICN only report the current hour, so when a later run fetches that hour
    again (from Open-Meteo only) it must not erase their readings.
    """
    if stored.empty:
        return raw_new
    old = conform_raw(stored).drop_duplicates("ts", keep="last").set_index("ts")
    new = raw_new.set_index("ts")
    return new.fillna(old.reindex(new.index)).reset_index()


def keep_imputed_marks(table: pd.DataFrame, stored: pd.DataFrame, fetched: pd.Series) -> pd.DataFrame:
    """Keep `n_imputed` of hours that were not fetched again in this run.

    Stored values are already filled in, so recomputing the count from them gives 0 and the row
    would be used for training as if it were real data.
    """
    if stored.empty or "n_imputed" not in stored:
        return table
    old = stored.drop_duplicates("ts", keep="last").set_index("ts")["n_imputed"]
    previous = table["ts"].map(old).where(~table["ts"].isin(fetched))
    table["n_imputed"] = previous.fillna(table["n_imputed"]).astype("int64")
    return table


def run(now: pd.Timestamp | None = None, raw_override: pd.DataFrame | None = None) -> pd.DataFrame:
    store = get_store()
    now = now or pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h")

    # read the history FIRST: its newest timestamp tells us how big the hole since the last
    # successful run is, so this run can fill every skipped hour instead of only the current one.
    cutoff = now - pd.Timedelta(hours=HISTORY_HOURS + 24)
    hist = pd.DataFrame()
    try:
        hist = store.read(C.FG_FEATURES)  # TODO: add where-clause to filter server-side when hsfs API supports it
        hist = hist[hist["ts"] >= cutoff] if not hist.empty else hist
    except Exception as exc:
        log.warning("Could not read feature history (using local fallback): %s", str(exc)[:150])
        hist = pd.DataFrame()
    since = now - pd.Timedelta(days=C.INGEST_LOOKBACK_DAYS)
    if not hist.empty:
        since = min(since, pd.Timestamp(hist["ts"].max()).floor("h"))

    raw_new = conform_raw(raw_override if raw_override is not None else fetch_live_raw(now, since))
    if raw_override is not None:
        raw_new = raw_new[raw_new["ts"] <= now]
    n_src = int(raw_new.drop(columns="ts").notna().sum(axis=1).max() or 0)
    log.info("Fetched %d raw rows for %s -> %s (%d values in the newest row)",
             len(raw_new), raw_new["ts"].min() if len(raw_new) else now, now, n_src)
    if C.STORE_RAW:   # raw table = EDA / source cross-checks only; it must never stop the feature rows
        try:
            raw_new = keep_stored(raw_new, store.read(C.FG_RAW))
            store.append(C.FG_RAW, raw_new, retries=1)
        except Exception as exc:
            log.error("Could not store raw observations (continuing with features): %s", str(exc)[:200])
 
    # history = what is already in the feature store base columns only + the new fused rows
    new_base = fuse(raw_new)[["ts"] + BASE_COLS + ["n_sources"]]
    if hist.empty:
        base = new_base
    else:
        hist = hist.sort_values("ts").tail(HISTORY_HOURS)
        kept = ["ts"] + BASE_COLS + (["n_sources"] if "n_sources" in hist else [])
        base = pd.concat([hist[kept], new_base], ignore_index=True)
        base = base.drop_duplicates("ts", keep="last")
    if new_base[BASE_COLS].isna().all(axis=1).iloc[-1]:
        log.error("ALL sources failed this hour - row will be imputed from history")
    table = build_feature_table(base)
    table = keep_imputed_marks(table, hist, new_base["ts"])
    # Upsert every row this run created or refreshed: the gap-filled hours, the current row AND the
    # older rows whose 24h-ahead target just became known. Writing only the last 25 rows leaves the
    # skipped hours as permanent holes.
    refreshed = pd.Timedelta(hours=C.HORIZON + 1)
    n_new = len(new_base)
    out = table.tail(max(n_new, 1) + C.HORIZON + 1).copy()
    out = out[out["ts"] >= table["ts"].iloc[-n_new] - refreshed]
    out["n_sources"] = out["ts"].map(dict(zip(base.ts, base.get("n_sources", np.nan)))).fillna(0).astype("int64")
    try:
        store.append(C.FG_FEATURES, out)
        log.info("Upserted %d feature rows (%s -> %s)", len(out), out.ts.min(), out.ts.max())
    except Exception as exc:
        log.error("Could not store feature rows: %s", str(exc)[:200])
        raise   # show the run as failed instead of green with no data written
    return out
 
 
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run()
