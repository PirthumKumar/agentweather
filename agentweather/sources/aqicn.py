"""AQICN / WAQI: station air quality. Prefix: aq_
 
Used as a REAL ground-station cross-check and as a fallback source (Open-Meteo is the primary
source of the model inputs). A fixed station (AQICN_STATION=@uid) is recommended; a station
farther than AQICN_MAX_KM from the city is ignored, so a far-away city never pollutes your data.
"""
from __future__ import annotations
 
import logging
import math
 
from .. import config as C
from .http import get_json
 
log = logging.getLogger(__name__)
 
 
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None
 
 
def _km(lat1, lon1, lat2, lon2) -> float:
    """Distance in km between two coordinates (haversine formula)."""
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))
 
 
def _log_nearby() -> None:
    """Log nearby stations that report a value, to help choose AQICN_STATION."""
    box = f"{C.LAT - 0.4},{C.LON - 0.4},{C.LAT + 0.4},{C.LON + 0.4}"
    j = get_json("https://api.waqi.info/v2/map/bounds",
                 {"latlng": box, "networks": "all", "token": C.AQICN_TOKEN})
    if not j or j.get("status") != "ok" or not isinstance(j.get("data"), list):
        return
    live = [s for s in j["data"] if _num(s.get("aqi")) is not None]
    log.info("AQICN nearby stations with a value: %d", len(live))
    for s in live[:25]:
        st = s.get("station", {})
        log.info("  uid=%s aqi=%s time=%s name=%s", s.get("uid"), s.get("aqi"), st.get("time"), st.get("name"))


def fetch_current() -> dict:
    if not C.AQICN_TOKEN:
        log.warning("AQICN_TOKEN not set - skipping AQICN")
        return {}
    target = C.AQICN_STATION or f"geo:{C.LAT};{C.LON}"
    j = get_json(f"https://api.waqi.info/feed/{target}/", {"token": C.AQICN_TOKEN})
    if not j or j.get("status") != "ok":
        # on an error AQICN puts the reason (a short text) in "data"
        log.warning("AQICN %s: status=%s reason=%s", target,
                    (j or {}).get("status"), (j or {}).get("data"))
        _log_nearby()
        return {}
    d = j["data"]
    geo = d.get("city", {}).get("geo")
    if geo and len(geo) == 2:
        km = _km(C.LAT, C.LON, float(geo[0]), float(geo[1]))
        if km > C.AQICN_MAX_KM:
            log.warning("AQICN station '%s' is %.0f km away - ignored", d.get("city", {}).get("name"), km)
            _log_nearby()
            return {}
    iaqi = d.get("iaqi", {})
    out = {
        "aq_aqi": _num(d.get("aqi")),
        "aq_pm25": _num(iaqi.get("pm25", {}).get("v")),
        "aq_pm10": _num(iaqi.get("pm10", {}).get("v")),
    }
    log.info("AQICN %s (%s) updated %s: %s", target, d.get("city", {}).get("name"),
             d.get("time", {}).get("s"), out)
    if all(v is None for v in out.values()):
        _log_nearby()
    return out
