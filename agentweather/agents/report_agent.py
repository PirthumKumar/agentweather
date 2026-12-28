"""Weather Report Agent: one news-style report from forecasts + alerts.
Runs daily (REPORT_HOUR_UTC) and right after any NEW alert. LLM first, deterministic template as fallback."""
from __future__ import annotations
 
import pandas as pd
 
from .. import config as C
from . import rules
from .llm import LLMClient
from .logs import RunLog, uid, utcnow
 
SYSTEM = ("You are a weather presenter for a local news site. Write a short news-style weather and air-quality "
          "report: a headline on the first line, then 2 short paragraphs and one line of practical advice. "
          "120-170 words. Plain text, no markdown. Use ONLY the numbers provided; never invent values. "
          "Cover the whole of the next 24 hours, using next_24_hours when it is given.")
 
 
def facts(forecast: dict, alerts: list[dict], target_ts) -> dict:
    local = target_ts + pd.Timedelta(hours=C.LOCAL_UTC_OFFSET_HOURS)
    return {
        "city": C.CITY_NAME, "valid_for_local_time": local.strftime("%A %d %B, %H:%M"),
        "temperature_c": round(forecast["temp"], 1), "humidity_pct": round(forecast["humidity"]),
        "rain_probability_pct": round(forecast["rain_prob"] * 100), "rain_mm_per_hour": round(forecast["precip_mm"], 1),
        "uv_index": round(forecast["uv"], 1), "wind_speed_ms": round(forecast["wind_speed"], 1),
        "wind_from": rules.compass(forecast["wind_dir"]), "aqi": round(forecast["aqi"]),
        "aqi_category": rules.aqi_category(forecast["aqi"]),
        "alerts": [f'{a["title"]} ({a["alert_level"]})' for a in alerts],
    }
 
 
def _local(ts) -> str:
    return (pd.Timestamp(ts) + pd.Timedelta(hours=C.LOCAL_UTC_OFFSET_HOURS)).strftime("%a %H:%M")


def day_summary(outlook: list[dict]) -> dict:
    """Highs and lows over all forecast hours, each with its local time."""
    def pick(key, fn, digits=1, scale=1):
        f = fn(outlook, key=lambda x: x[key])
        return {"value": round(f[key] * scale, digits), "at": _local(f["target_ts"])}

    return {
        "highest_temperature_c": pick("temp", max), "lowest_temperature_c": pick("temp", min),
        "highest_aqi": pick("aqi", max, 0), "lowest_humidity_pct": pick("humidity", min, 0),
        "highest_uv_index": pick("uv", max), "strongest_wind_ms": pick("wind_speed", max),
        "highest_rain_probability_pct": pick("rain_prob", max, 0, 100),
        "most_rain_mm_per_hour": pick("precip_mm", max),
    }


def template_report(f: dict) -> str:
    head = f"{f['city']}: {f['temperature_c']}°C with {'rain likely' if f['rain_probability_pct'] >= 60 else 'mostly dry conditions'}"
    if f["alerts"]:
        head = f"{f['city']}: {f['alerts'][0].split(' (')[0]} alert for the next 24 hours"
    p1 = (f"For {f['valid_for_local_time']} (24 hours from the latest observation), {f['city']} can expect a temperature of "
          f"{f['temperature_c']}°C, relative humidity near {f['humidity_pct']}% and a {f['rain_probability_pct']}% chance of rain "
          f"({f['rain_mm_per_hour']} mm/h). Winds will blow from the {f['wind_from']} at {f['wind_speed_ms']} m/s.")
    p2 = (f"Air quality is forecast at AQI {f['aqi']} ({f['aqi_category']}) and the UV index should reach {f['uv_index']}.")
    day = f.get("next_24_hours")
    if day:
        p2 += (f" Over the next 24 hours the temperature ranges from {day['lowest_temperature_c']['value']}°C to "
               f"{day['highest_temperature_c']['value']}°C, and the highest AQI is {day['highest_aqi']['value']:.0f} "
               f"around {day['highest_aqi']['at']}.")
    adv = ("Active alerts: " + "; ".join(f["alerts"]) + ". Check the alert panel for advice for your group.") if f["alerts"] \
        else "No weather or air-quality hazards are forecast."
    return "\n\n".join([head, p1, p2, adv])
 
 
def should_run(now: pd.Timestamp, new_alert: bool, last_report_at) -> tuple[bool, str]:
    if new_alert:
        return True, "new_alert"
    if last_report_at is None:
        return True, "first_report"
    age = (now - pd.Timestamp(last_report_at)) / pd.Timedelta(hours=1)
    if now.hour == C.REPORT_HOUR_UTC and age >= 20:
        return True, "daily"
    if age >= 30:   # safety net: the daily slot was missed (e.g. GitHub cron delay)
        return True, "overdue"
    return False, ""
 
 
def run(forecast: dict, alerts: list[dict], target_ts, trigger: str, llm: LLMClient, run_log: RunLog,
        outlook: list[dict] | None = None) -> dict:
    f = facts(forecast, alerts, target_ts)
    if outlook:
        f["next_24_hours"] = day_summary(outlook)
    import json
    res = llm.chat("report_agent", "write_weather_report", SYSTEM, json.dumps(f), max_tokens=500, temperature=0.5)
    ok = res.ok and len(res.text) >= 200 and f["city"].lower() in res.text.lower()
    if res.ok and not ok:
        run_log.failure("report_agent", "llm", "rejected_output", f"LLM text rejected ({len(res.text)} chars)", res.model, "template fallback")
    text, source, model = (res.text, "llm", res.model) if ok else (template_report(f), "template", "")
    run_log.add(C.FG_REPORTS, report_id=uid(), generated_at=utcnow(), target_ts=target_ts, trigger=trigger,
                report_text=text, text_source=source, llm_model=model)
    return {"report": text, "report_source": source, "message": f"Report written ({source}, trigger={trigger})"}
