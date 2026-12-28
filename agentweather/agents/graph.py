"""One LangGraph graph, four agents, one shared state.
 
    START -> forecast_agent -> alert_agent --(new alert / daily / overdue)--> report_agent -> drift_agent -> END
                                           \\--(otherwise)----------------------------------> drift_agent
 
State carried BETWEEN runs (active alerts, last report time, last retrain trigger) is persisted in the
Feature Store (`agent_state`) next to the Forecast Ledger and re-loaded at the start of every run.
"""
from __future__ import annotations
 
import json
import logging
from typing import Any, Callable, TypedDict
 
import pandas as pd
from langgraph.graph import END, START, StateGraph
 
from .. import config as C
from . import alert_agent, drift_agent, forecast_agent, report_agent
from .llm import LLMClient
from .logs import RunLog, uid, utcnow
 
log = logging.getLogger(__name__)
 
 
class AgentState(TypedDict, total=False):
    persisted: dict          # state loaded from the previous run
    origin: Any
    target_ts: Any
    forecast: dict
    outlook: list
    raw_forecast: dict
    models_used: dict
    alerts: list
    active_alerts: dict
    new_alert: bool
    report: str
    report_source: str
    report_trigger: str
    last_report_at: Any
    drift_results: list
    drift_action: str
    last_retrain_trigger_at: Any
    activity: list
 
 
def build_graph(store, registry, run_log: RunLog, llm: LLMClient):
    def safe(name: str, fn: Callable[[AgentState], dict]):
        def wrapper(state: AgentState) -> dict:
            try:
                upd = fn(state)
                msg = upd.pop("message", "ok")
            except Exception as exc:       # one failing agent must not stop the others
                log.exception("%s failed", name)
                run_log.failure(name, "agent", type(exc).__name__, str(exc), resolution="node skipped")
                upd, msg = {}, f"FAILED: {exc!r}"
            act = list(state.get("activity", [])) + [{"agent": name, "time": str(utcnow()), "message": msg}]
            return {**upd, "activity": act}
        return wrapper
 
    def forecast_node(state):
        return forecast_agent.run(store, registry, run_log)
 
    def alert_node(state):
        if "forecast" not in state:
            return {"new_alert": False, "alerts": [], "message": "skipped - no forecast"}
        prev = state.get("persisted", {}).get("active_alerts", {})
        return alert_agent.run(state["forecast"], state["target_ts"], prev, llm, run_log, state.get("outlook"))
 
    def route(state) -> str:
        if "forecast" not in state:
            return "skip"
        last = state.get("persisted", {}).get("last_report_at")
        go, _ = report_agent.should_run(pd.Timestamp(utcnow()), state.get("new_alert", False), last)
        return "report" if go else "skip"
 
    def report_node(state):
        # worked out here: a change made to the state inside the routing function is not kept
        last = state.get("persisted", {}).get("last_report_at")
        _, why = report_agent.should_run(pd.Timestamp(utcnow()), state.get("new_alert", False), last)
        upd = report_agent.run(state["forecast"], state.get("alerts", []), state["target_ts"], why, llm, run_log,
                               state.get("outlook"))
        upd["last_report_at"] = utcnow().isoformat()
        return upd
 
    def drift_node(state):
        feats = forecast_agent.load_recent_features(store, rows=C.DRIFT_LIVE_HOURS + 24)
        return drift_agent.run(store, feats, state.get("persisted", {}).get("last_retrain_trigger_at"), run_log)
 
    g = StateGraph(AgentState)
    g.add_node("forecast_agent", safe("forecast_agent", forecast_node))
    g.add_node("alert_agent", safe("alert_agent", alert_node))
    g.add_node("report_agent", safe("report_agent", report_node))
    g.add_node("drift_agent", safe("drift_agent", drift_node))
    g.add_edge(START, "forecast_agent")
    g.add_edge("forecast_agent", "alert_agent")
    g.add_conditional_edges("alert_agent", route, {"report": "report_agent", "skip": "drift_agent"})
    g.add_edge("report_agent", "drift_agent")
    g.add_edge("drift_agent", END)
    return g.compile()
 
 
# --------------------------------------------------------------------------- persistence of shared state
def load_state(store) -> dict:
    df = store.read(C.FG_AGENT_STATE)
    if df.empty:
        return {}
    return json.loads(df.sort_values("saved_at").iloc[-1]["state_json"])
 
 
def save_state(store, prev: dict, final: AgentState) -> None:
    new = {
        "active_alerts": final.get("active_alerts", prev.get("active_alerts", {})),
        "last_report_at": final.get("last_report_at", prev.get("last_report_at")),
        "last_retrain_trigger_at": final.get("last_retrain_trigger_at", prev.get("last_retrain_trigger_at")),
        "forecast": final.get("forecast"), "target_ts": str(final.get("target_ts")),
        "checked_hours": [str(f["target_ts"]) for f in final.get("outlook", [])],
        "activity": final.get("activity", []), "models_used": final.get("models_used", {}),
    }
    store.append(C.FG_AGENT_STATE, pd.DataFrame([{"state_id": uid(), "saved_at": utcnow(), "state_json": json.dumps(new, default=str)}]))
