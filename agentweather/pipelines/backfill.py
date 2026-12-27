"""HISTORICAL BACKFILL: run the *same* fuse -> impute -> features -> targets code over past dates.

    python -m agentweather.pipelines.backfill --days 730
    python -m agentweather.pipelines.backfill --days 60 --synthetic     # dev only, no API needed

Targets are created by shifting 24 h ahead; the newest 24 rows keep NaN targets (forecast-only rows).

The whole range is fetched into memory (the Open-Meteo archive API is still queried in
31-day chunks because IT times out on multi-year requests - that is a network limit, not a
storage one) and then stored with ONE insert per feature group.
"""
from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime, timedelta, timezone

import pandas as pd

from .. import config as C
from ..features.engineering import BASE_COLS, build_feature_table
from ..features.fusion import conform_raw, fuse
from .feature_pipeline import keep_stored
from ..sources import openmeteo, openweather
from ..storage import get_store

log = logging.getLogger("backfill")

# The archive API cannot handle a multi-year request in one go, so the FETCH is chunked
# (network limit). Everything is held in memory and stored in one insert at the end.
FETCH_CHUNK_DAYS = int(os.getenv("BACKFILL_CHUNK_DAYS", "31"))


def _fetch_all_raw(start, end) -> pd.DataFrame:
    """Fetch the full [start, end] hourly history into one DataFrame."""
    parts: list[pd.DataFrame] = []
    cur = start
    while cur <= end:
        nxt = min(end, cur + timedelta(days=FETCH_CHUNK_DAYS - 1))
        raw = openmeteo.fetch_history(cur, nxt)
        if raw.empty:
            log.warning("Open-Meteo returned no rows for %s -> %s", cur, nxt)
        else:
            parts.append(raw)
            log.info("Fetched Open-Meteo %s -> %s: %d rows", cur, nxt, len(raw))
        cur = nxt + timedelta(days=1)
    if not parts:
        raise RuntimeError("Open-Meteo returned no history - check network / dates")
    raw = pd.concat(parts, ignore_index=True).drop_duplicates("ts").sort_values("ts")

    # OpenWeather air pollution history is an OPTIONAL extra source: never aborts the backfill.
    ow_start = datetime.combine(start, datetime.min.time())
    ow_end = datetime.combine(end, datetime.min.time()) + timedelta(days=1) - timedelta(seconds=1)
    try:
        ow = openweather.fetch_air_history(ow_start, ow_end)
    except Exception as exc:
        log.warning("OpenWeather air history failed: %s - continuing without it", exc)
        ow = pd.DataFrame()
    if not ow.empty:
        raw = raw.merge(ow, on="ts", how="left")
    return raw


def restore_air_history(days: int = 730, step: int = 3, give_up: int = 5) -> int:
    """Put OpenWeather air-pollution history back into the stored raw rows.

    Only empty values are filled, and only the raw table is written: features and models stay as
    they are. OpenWeather keeps this history free; AQICN and OpenWeather weather history are not.

    The endpoint often times out, so it is read `step` days at a time, newest first, and every
    piece is saved at once. A later run asks only for the hours that are still empty.
    """
    store = get_store()
    stored = store.read(C.FG_RAW)
    if stored.empty:
        raise RuntimeError("The raw table is empty - run the normal backfill first")
    rows = conform_raw(stored).set_index("ts")
    cols = ["ow_pm25", "ow_pm10", "ow_aqi"]
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    first = end - timedelta(days=days)
    total = failed_in_a_row = 0
    while end > first and failed_in_a_row < give_up:
        start = max(first, end - timedelta(days=step))
        part = rows[(rows.index >= start) & (rows.index <= end)]
        if part["ow_pm25"].isna().any():
            ow = openweather.fetch_air_history(start, end)
            if ow.empty:
                failed_in_a_row += 1
                log.warning("No OpenWeather history for %s -> %s", start.date(), end.date())
            else:
                failed_in_a_row = 0
                new = part.fillna(ow.set_index("ts")[cols].reindex(part.index))
                changed = new[(new[cols].notna() & part[cols].isna()).any(axis=1)]
                store.append(C.FG_RAW, changed.reset_index())
                total += len(changed)
                log.info("Restored %d hours for %s -> %s", len(changed), start.date(), end.date())
        end = start
    log.info("Restored OpenWeather air values in %d hours in total", total)
    if not total and failed_in_a_row:
        raise RuntimeError("OpenWeather returned no air history - try again later")
    return total


def run(days: int = 730, synthetic: bool = False) -> pd.DataFrame:
    store = get_store()
    end = datetime.now(timezone.utc).date()
    start = end - timedelta(days=days)
    if synthetic:
        from ..synthetic import make_raw
        raw = make_raw(days=days)
        log.warning("USING SYNTHETIC DATA - for development only")
    else:
        raw = _fetch_all_raw(start, end)

    raw = conform_raw(raw)          # same columns + float types on every insert
    base = fuse(raw)[["ts"] + BASE_COLS + ["n_sources"]]
    table = build_feature_table(base)
    table["n_sources"] = table["ts"].map(dict(zip(base.ts, base.n_sources))).fillna(0).astype("int64")

    # Store EVERYTHING at once: one insert into raw, one insert into features.
    raw = keep_stored(raw, store.read(C.FG_RAW))   # never erase live readings already saved
    store.append(C.FG_RAW, raw)
    store.append(C.FG_FEATURES, table)
    log.info("Backfilled %d rows: %s -> %s (%d rows with targets, %d forecast-only)", len(table),
             table.ts.min(), table.ts.max(), table.target_aqi.notna().sum(), table.target_aqi.isna().sum())
    return table


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=730)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--air-only", action="store_true", help="only restore OpenWeather air history")
    a = ap.parse_args()
    if a.air_only:
        restore_air_history(a.days)
    else:
        run(a.days, a.synthetic)
