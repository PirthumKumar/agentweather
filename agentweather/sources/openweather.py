"""OpenWeather (free tier): current weather + air pollution. Prefix: ow_"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone

import pandas as pd

from .. import config as C
from .aqi import pm25_to_aqi
from .http import get_json

log = logging.getLogger(__name__)
BASE = "https://api.openweathermap.org/data/2.5"

# One history request per chunk - the free endpoint can time out on a multi-year
# range (30-day requests timed out). Override with the OW_HISTORY_CHUNK_DAYS env var.
HISTORY_CHUNK_DAYS = int(os.getenv("OW_HISTORY_CHUNK_DAYS", "5"))


def _utc_naive(dt: datetime) -> datetime:
    """Interpret naive datetimes as UTC; convert aware datetimes to UTC and drop tz."""
    return dt if dt.tzinfo is None else dt.astimezone(timezone.utc).replace(tzinfo=None)


def fetch_current() -> dict:
    """Return one dict of ow_* values for 'now' ({} if the API is down / key missing)."""
    if not C.OPENWEATHER_API_KEY:
        log.warning("OPENWEATHER_API_KEY not set - skipping OpenWeather")
        return {}
    p = {"lat": C.LAT, "lon": C.LON, "appid": C.OPENWEATHER_API_KEY, "units": "metric"}
    out: dict = {}
    w = get_json(f"{BASE}/weather", p)
    if w:
        out.update(
            ow_temp=w["main"]["temp"], ow_humidity=w["main"]["humidity"],
            ow_wind_speed=w["wind"].get("speed"), ow_wind_dir=w["wind"].get("deg"),
            ow_precip=(w.get("rain", {}).get("1h", 0.0) + w.get("snow", {}).get("1h", 0.0)),
        )
    a = get_json(f"{BASE}/air_pollution", p)
    if a and a.get("list"):
        comp = a["list"][0]["components"]
        out.update(ow_pm25=comp.get("pm2_5"), ow_pm10=comp.get("pm10"), ow_aqi=pm25_to_aqi(comp.get("pm2_5")))
    return out


def fetch_air_history(start: datetime, end: datetime) -> pd.DataFrame:
    """Hourly air-pollution history (free endpoint) - used by the backfill.

    The range is fetched in ``HISTORY_CHUNK_DAYS``-sized pieces so a multi-year
    request cannot time out the endpoint. Chunks are concatenated and deduplicated
    by hour, so adjacent chunks never produce duplicate rows.
    """
    if not C.OPENWEATHER_API_KEY:
        return pd.DataFrame()
    start, end = _utc_naive(start), _utc_naive(end)
    frames: list[pd.DataFrame] = []
    cur = start
    failed_in_a_row = 0      # stop when the endpoint is down, or the backfill job times out
    while cur <= end and failed_in_a_row < 5:
        nxt = min(end, cur + timedelta(days=HISTORY_CHUNK_DAYS - 1))
        p = {
            "lat": C.LAT, "lon": C.LON, "appid": C.OPENWEATHER_API_KEY,
            "start": int(cur.replace(tzinfo=timezone.utc).timestamp()),
            "end": int(nxt.replace(tzinfo=timezone.utc).timestamp()),
        }
        j = get_json(f"{BASE}/air_pollution/history", p, retries=2, timeout=60)
        failed_in_a_row = 0 if j else failed_in_a_row + 1
        if j and j.get("list"):
            frames.append(
                pd.DataFrame(
                    {
                        "ts": [pd.to_datetime(i["dt"], unit="s") for i in j["list"]],
                        "ow_pm25": [i["components"].get("pm2_5") for i in j["list"]],
                        "ow_pm10": [i["components"].get("pm10") for i in j["list"]],
                    }
                )
            )
        cur = nxt + timedelta(days=1)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["ow_aqi"] = df["ow_pm25"].map(pm25_to_aqi)
    df["ts"] = df["ts"].dt.floor("h")
    return df.groupby("ts", as_index=False).mean()
