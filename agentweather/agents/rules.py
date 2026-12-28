"""FIXED alert rules + hard-coded fallback texts (no LLM needed for correctness).
 
Every rule: if the forecast value crosses a threshold -> alert with level advisory/warning/danger.
Thresholds follow US EPA AQI categories, NWS heat-index bands, AMS rain-rate classes, WHO/EPA UV
index bands and the Beaufort wind scale. Tune them here.
"""
from __future__ import annotations
 
import math
 
LEVELS = ["advisory", "warning", "danger"]
RANK = {l: i + 1 for i, l in enumerate(LEVELS)}
 
# rule_id: (metric key in the forecast dict, direction, [(threshold, level), ...], title, unit)
RULES = {
    "aqi": ("aqi", "ge", [(101, "advisory"), (151, "warning"), (201, "danger")], "Poor air quality", "AQI"),
    "heat": ("heat_index", "ge", [(35, "advisory"), (41, "warning"), (54, "danger")], "Heat stress", "°C feels-like"),
    "cold": ("temp", "le", [(5, "advisory"), (0, "warning"), (-10, "danger")], "Cold weather", "°C"),
    "rain_amount": ("precip_mm", "ge", [(2.5, "advisory"), (7.6, "warning"), (20, "danger")], "Heavy rain", "mm/h"),
    "rain_prob": ("rain_prob", "ge", [(0.6, "advisory")], "Rain likely", ""),
    "humid": ("humidity", "ge", [(90, "advisory")], "Very humid air", "%"),
    "dry": ("humidity", "le", [(20, "advisory"), (10, "warning")], "Very dry air", "%"),
    "uv": ("uv", "ge", [(6, "advisory"), (8, "warning"), (11, "danger")], "High UV radiation", "UV index"),
    "wind": ("wind_speed", "ge", [(10.8, "advisory"), (17.2, "warning"), (24.5, "danger")], "Strong wind", "m/s"),
}
 
TEMPLATES = {  # audience -> text.  {v} = forecast value, {u} = unit, {lvl} = level
    "aqi": {
        "public": "Air quality is forecast to be poor (AQI {v:.0f}). Limit long outdoor exercise.",
        "sensitive": "AQI {v:.0f}: children, older adults and people with asthma or heart disease should stay indoors, keep medication close and consider a mask.",
        "workers": "AQI {v:.0f}: outdoor workers should wear an N95/FFP2 mask, take more breaks in clean air and reduce heavy exertion.",
    },
    "heat": {
        "public": "Feels-like temperature near {v:.0f}°C. Drink water often and avoid the midday sun.",
        "sensitive": "Feels-like {v:.0f}°C: infants, older adults and people with chronic illness should stay in cool, ventilated rooms.",
        "workers": "Feels-like {v:.0f}°C: follow a work/rest/water schedule, use shade, and stop work immediately if dizzy or nauseous.",
    },
    "cold": {
        "public": "Temperature near {v:.0f}°C. Dress in warm layers.",
        "sensitive": "{v:.0f}°C: older adults and young children should limit time outdoors and keep homes heated.",
        "workers": "{v:.0f}°C: wear insulated clothing and gloves and take warm-up breaks.",
    },
    "rain_amount": {
        "public": "Heavy rain of about {v:.1f} mm/h is forecast. Expect slippery roads and possible flooding; plan extra travel time.",
        "sensitive": "Heavy rain ({v:.1f} mm/h): avoid unnecessary travel; people with mobility limits should stay home.",
        "workers": "Heavy rain ({v:.1f} mm/h): secure equipment, avoid work at height and near electrical hazards or drains.",
    },
    "rain_prob": {
        "public": "Rain is likely ({v:.0%} chance). Carry an umbrella.",
        "sensitive": "Rain is likely ({v:.0%}); wet surfaces increase fall risk - take care when walking.",
        "workers": "Rain likely ({v:.0%}): plan outdoor tasks for dry spells and protect materials.",
    },
    "humid": {
        "public": "Very humid air ({v:.0f}%) will feel sticky; sweat evaporates slowly.",
        "sensitive": "Humidity {v:.0f}%: people with breathing problems may find it harder to breathe; stay in air-conditioning.",
        "workers": "Humidity {v:.0f}%: body cooling is reduced - hydrate more and rest more often.",
    },
    "dry": {
        "public": "Air is very dry ({v:.0f}% humidity). Drink water and use lip balm / moisturiser.",
        "sensitive": "Humidity {v:.0f}%: dry air can irritate airways and eyes - consider a humidifier.",
        "workers": "Humidity {v:.0f}%: dust and static risk - drink water and protect eyes.",
    },
    "uv": {
        "public": "UV index {v:.0f}. Use SPF 30+ sunscreen, sunglasses and a hat.",
        "sensitive": "UV index {v:.0f}: children, fair skin and people on photosensitising medicine should avoid direct sun 10:00-16:00.",
        "workers": "UV index {v:.0f}: wear long sleeves, a wide-brim hat, reapply sunscreen every 2 hours and use shade.",
    },
    "wind": {
        "public": "Strong winds near {v:.0f} m/s. Secure loose objects outdoors.",
        "sensitive": "Wind {v:.0f} m/s: dust and pollen may be blown around - people with allergies or asthma should take care.",
        "workers": "Wind {v:.0f} m/s: stop crane/lifting and work at height if gusts increase; secure scaffolding and tools.",
    },
}
 
 
def heat_index_c(temp_c: float, rh: float) -> float:
    """Rothfusz regression (NWS). Below 27 °C the heat index is just the air temperature."""
    if temp_c < 27:
        return temp_c
    t = temp_c * 9 / 5 + 32
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh - 6.83783e-3 * t * t
          - 5.481717e-2 * rh * rh + 1.22874e-3 * t * t * rh + 8.5282e-4 * t * rh * rh - 1.99e-6 * t * t * rh * rh)
    return (hi - 32) * 5 / 9
 
 
def compass(deg: float) -> str:
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return dirs[int((deg % 360) / 22.5 + 0.5) % 16]
 
 
def aqi_category(aqi: float) -> str:
    for hi, name in [(50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"),
                     (200, "Unhealthy"), (300, "Very unhealthy")]:
        if aqi <= hi:
            return name
    return "Hazardous"
 
 
def evaluate(forecast: dict) -> list[dict]:
    """Apply every rule to a forecast dict -> list of hits (highest level per rule)."""
    f = dict(forecast)
    f["heat_index"] = heat_index_c(f["temp"], f["humidity"])
    hits = []
    for rule_id, (key, direction, levels, title, unit) in RULES.items():
        v = f[key]
        hit = None
        for thr, lvl in levels:
            if (direction == "ge" and v >= thr) or (direction == "le" and v <= thr):
                hit = (thr, lvl)
        if hit:
            hits.append({"rule_id": rule_id, "metric_name": key, "value": float(v), "threshold": float(hit[0]),
                         "alert_level": hit[1], "title": title, "unit": unit})
    return hits
 
 
def evaluate_outlook(outlook: list[dict]) -> list[dict]:
    """Apply the rules to every forecast hour -> one hit per rule, for its worst hour.

    `outlook` is a list of forecast dicts that also carry `target_ts`. Each hit gets `peak_ts`
    (the worst hour) and `hours` (every hour in which the rule fires).
    """
    worst: dict[str, dict] = {}
    hours: dict[str, list] = {}
    for f in outlook:
        for h in evaluate(f):
            rid = h["rule_id"]
            hours.setdefault(rid, []).append(f["target_ts"])
            best = worst.get(rid)
            sign = -1 if RULES[rid][1] == "le" else 1
            if best is None or (RANK[h["alert_level"]], sign * h["value"]) > (RANK[best["alert_level"]], sign * best["value"]):
                worst[rid] = {**h, "peak_ts": f["target_ts"]}
    return [{**worst[rid], "hours": hours[rid]} for rid in RULES if rid in worst]


def template_text(rule_id: str, audience: str, value: float) -> str:
    return TEMPLATES[rule_id][audience].format(v=value)
