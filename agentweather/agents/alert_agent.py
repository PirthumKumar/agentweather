"""Alert Agent: FIXED rules decide WHETHER to alert; the LLM only writes the wording for the
three audiences (general public / sensitive groups / outdoor workers). If the LLM fails, the
hard-coded templates are used, so a hazard is never silently dropped."""
from __future__ import annotations
 
import json
 
from .. import config as C
from . import rules
from .llm import LLMClient, extract_json
from .logs import RunLog, uid, utcnow
 
AUDIENCES = {"public": "general public", "sensitive": "sensitive groups (children, elderly, asthma/heart/pregnancy)",
             "workers": "outdoor workers"}
SYSTEM = ("You write short, calm, practical public-safety alerts. Use ONLY the numbers given. "
          "No medical diagnosis. Each message is 1-2 sentences, max 45 words. Reply with JSON only.")
 
 
def run(forecast: dict, target_ts, prev_active: dict, llm: LLMClient, run_log: RunLog,
        outlook: list[dict] | None = None) -> dict:
    hits = rules.evaluate_outlook(outlook or [{**forecast, "target_ts": target_ts}])
    new = [h for h in hits if prev_active.get(h["rule_id"], {}).get("alert_level") != h["alert_level"]]
    texts: dict[str, dict] = {}
    source, model = "template", ""
    if new:
        user = json.dumps({
            "city": C.CITY_NAME, "period": "the next 24 hours (do not mention clock times or dates)",
            "alerts": [{"rule_id": h["rule_id"], "hazard": h["title"], "level": h["alert_level"],
                        "forecast_value": round(h["value"], 1), "unit": h["unit"], "threshold": h["threshold"]} for h in new],
            "audiences": AUDIENCES,
            "output_format": {"alerts": [{"rule_id": "...", "public": "...", "sensitive": "...", "workers": "..."}]},
        })
        res = llm.chat("alert_agent", "write_alert_texts", SYSTEM, user, json_mode=True, max_tokens=900)
        parsed = extract_json(res.text) if res.ok else None
        if parsed and isinstance(parsed.get("alerts"), list):
            for item in parsed["alerts"]:
                if isinstance(item, dict) and item.get("rule_id") in rules.RULES:
                    texts[item["rule_id"]] = {a: str(item.get(a, "")).strip() for a in AUDIENCES}
            source, model = "llm", res.model
        elif res.ok:
            run_log.failure("alert_agent", "llm", "bad_json", "LLM reply was not valid alert JSON", res.model, "template fallback")
 
    active: dict[str, dict] = {}
    out_rows = []
    now = utcnow()
    for h in hits:
        is_new = h in new
        if is_new:
            t = texts.get(h["rule_id"], {})
            msgs, srcs = {}, set()
            for a in AUDIENCES:      # per-audience fallback: a missing/empty LLM text -> template
                txt = t.get(a, "")
                if 10 <= len(txt) <= 400:
                    msgs[a] = txt
                    srcs.add("llm")
                else:
                    msgs[a] = rules.template_text(h["rule_id"], a, h["value"])
                    srcs.add("template")
            src = "llm" if srcs == {"llm"} else ("template" if srcs == {"template"} else "mixed")
        else:
            msgs, src = prev_active[h["rule_id"]]["messages"], prev_active[h["rule_id"]].get("text_source", "template")
        active[h["rule_id"]] = {"alert_level": h["alert_level"], "messages": msgs, "text_source": src}
        active[h["rule_id"]]["peak_ts"] = str(h["peak_ts"])
        out_rows.append({"alert_id": uid(), "issued_at": now, "target_ts": h["peak_ts"], "rule_id": h["rule_id"],
                         "warned_hours": json.dumps([str(t) for t in h["hours"]]),
                         "metric_name": h["metric_name"], "alert_level": h["alert_level"], "title": h["title"],
                         "value": h["value"], "threshold": h["threshold"], "is_new": bool(is_new),
                         "message_public": msgs["public"], "message_sensitive": msgs["sensitive"],
                         "message_workers": msgs["workers"], "text_source": src, "llm_model": model if is_new else ""})
    for r in out_rows:
        run_log.add(C.FG_ALERTS, **r)
    return {"alerts": out_rows, "active_alerts": active, "new_alert": bool(new),
            "message": (f"{len(hits)} active alert(s), {len(new)} new" if hits else "No hazards forecast")}
