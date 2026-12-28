"""Agent performance numbers for the report, computed from the logs in the store.

    python scripts/agent_report.py          # writes docs/agent_performance.md
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentweather import config as C          # noqa: E402
from agentweather.agents import rules         # noqa: E402
from agentweather.storage import get_store    # noqa: E402


def md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows yet._\n"
    cell = lambda v: "-" if pd.isna(v) else (f"{v:.3f}" if isinstance(v, float) else str(v))
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.astype(object).itertuples(index=False)]
    return "\n".join(lines) + "\n"


def counts(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    cols = [c for c in cols if c in df]
    if df.empty or not cols:
        return pd.DataFrame()
    return df.fillna({c: "-" for c in cols}).groupby(cols).size().reset_index(name="count")


def forecast_accuracy(ledger: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Live forecasts whose hour has arrived, against what happened and against 'same as 24 h ago'."""
    rows = []
    for metric, g in ledger.groupby("metric_name"):
        if metric not in feats:
            continue
        actual = feats[metric].reindex(g.target_ts).to_numpy(float)
        naive = feats[metric].reindex(g.issued_at).to_numpy(float)
        pred = g.forecast_value.to_numpy(float)
        ok = ~(np.isnan(actual) | np.isnan(naive) | np.isnan(pred))
        if not ok.any():
            continue
        err, base = pred[ok] - actual[ok], naive[ok] - actual[ok]
        rows.append({"metric": metric, "forecasts": int(ok.sum()), "MAE": float(np.abs(err).mean()),
                     "RMSE": float(np.sqrt((err ** 2).mean())), "naive RMSE": float(np.sqrt((base ** 2).mean()))})
    return pd.DataFrame(rows)


def alert_quality(alerts: pd.DataFrame, state: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    """Per rule, over the hours the Alert Agent checked and that have arrived: was the hazard there?"""
    if state.empty:
        return pd.DataFrame()
    checked = set()
    for s in state.state_json:
        saved = json.loads(s)      # older runs checked one hour only and saved just target_ts
        checked |= {pd.to_datetime(t, errors="coerce")
                    for t in saved.get("checked_hours") or [saved.get("target_ts")]}
    hours = sorted(checked & set(feats.index))
    happened = set()
    for ts in hours:
        r = feats.loc[ts]
        actual = {"aqi": r.aqi, "temp": r.temp, "precip_mm": r.precip_mm, "rain_prob": float(r.precip_mm >= 0.1),
                  "humidity": r.humidity, "uv": r.uv, "wind_speed": r.wind_speed}
        happened |= {(h["rule_id"], ts) for h in rules.evaluate(actual)}
    warned = set()
    for a in alerts.to_dict("records"):      # an hour counts as warned if any run warned about it
        listed = a.get("warned_hours")
        times = [pd.to_datetime(t) for t in json.loads(listed)] if isinstance(listed, str) else [a["target_ts"]]
        warned |= {(a["rule_id"], t) for t in times if t in set(hours)}
    rows = []
    for rule in sorted({k for k, _ in warned | happened}):
        w = {t for k, t in warned if k == rule}
        h = {t for k, t in happened if k == rule}
        rows.append({"rule": rule, "hours warned": len(w), "hours it happened": len(h), "correct": len(w & h),
                     "precision": len(w & h) / len(w) if w else np.nan, "recall": len(w & h) / len(h) if h else np.nan})
    return pd.DataFrame(rows)


def build(store) -> str:
    feats = store.read(C.FG_FEATURES).drop_duplicates("ts", keep="last").set_index("ts").sort_index()
    raw, ledger = store.read(C.FG_RAW), store.read(C.FG_LEDGER)
    alerts, drift = store.read(C.FG_ALERTS), store.read(C.FG_DRIFT)
    llm, fails = store.read(C.FG_LLM_CALLS), store.read(C.FG_FAILURES)
    reports, mm = store.read(C.FG_REPORTS), store.read(C.FG_MODEL_METRICS)
    out = ["# Agent performance (generated from the logs)", "",
           f"Created {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by scripts/agent_report.py.", ""]

    def add(title, table):
        out.extend([f"## {title}", "", md(table)])

    add("Data", pd.DataFrame([{"feature rows": len(feats), "from": str(feats.index.min()), "to": str(feats.index.max()),
                               "hours with imputed values": int((feats.n_imputed > 0).sum())}]))
    cov = [c for c in raw.columns if c != "ts"]
    add("Raw source coverage (hours with a value)",
        pd.DataFrame({"column": cov, "hours": [int(raw[c].notna().sum()) for c in cov]}))
    if not mm.empty:
        last = mm.sort_values("trained_at").drop_duplicates(["metric_name", "model_name"], keep="last")
        add("Validation results of every model (latest training run)",
            last[["metric_name", "model_name", "rmse", "mae", "r2", "skill_vs_naive", "is_champion"]]
            .sort_values(["metric_name", "rmse"]))
        add("Training runs", pd.DataFrame([{"runs": mm.trained_at.nunique(), "first": str(mm.trained_at.min()),
                                            "last": str(mm.trained_at.max())}]))
    add("Live forecast accuracy", forecast_accuracy(ledger, feats) if not ledger.empty else ledger)
    add("Alert quality (compared with what happened)", alert_quality(alerts, store.read(C.FG_AGENT_STATE), feats))
    add("Alerts written", counts(alerts[alerts.is_new] if not alerts.empty else alerts,
                                 ["rule_id", "alert_level", "text_source"]))
    add("Weather reports", counts(reports, ["trigger", "text_source", "llm_model"]))
    add("Drift checks", counts(drift, ["metric_name", "drift_type", "drifted"]))
    add("Drift actions", counts(drift[drift.drifted] if not drift.empty else drift, ["action_taken"]))
    add("LLM calls", counts(llm, ["purpose", "model", "call_status", "http_status"]))
    if not llm.empty:
        ok = llm[llm.call_status == "success"].latency_ms
        add("LLM latency (successful calls)", pd.DataFrame([{"calls": len(llm), "successful": len(ok),
            "median ms": float(ok.median()), "95th percentile ms": float(ok.quantile(0.95))}]))
    add("Failures", counts(fails, ["agent", "component", "error_type", "model", "resolution"]))
    return "\n".join(out)


if __name__ == "__main__":
    target = ROOT / "docs" / "agent_performance.md"
    target.parent.mkdir(exist_ok=True)
    text = build(get_store())
    target.write_text(text, encoding="utf-8")
    print(text)
