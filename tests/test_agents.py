import json
 
import numpy as np
import pandas as pd
 
from agentweather import config as C
from agentweather.agents import alert_agent, drift_agent, report_agent, rules
from agentweather.agents.llm import LLMClient, extract_json
from agentweather.agents.logs import RunLog
from agentweather.storage import get_store
 
CALM = dict(aqi=40, temp=26, precip_mm=0, rain_prob=0.1, humidity=60, uv=3, wind_speed=3, wind_dir=90)
BAD = dict(aqi=180, temp=36, precip_mm=9, rain_prob=0.9, humidity=75, uv=10, wind_speed=12, wind_dir=200)
 
 
def test_rules_calm_has_no_alerts():
    assert rules.evaluate(CALM) == []
 
 
def test_rules_cover_all_metrics_and_levels():
    hits = {h["rule_id"]: h["alert_level"] for h in rules.evaluate(BAD)}
    assert hits["aqi"] == "warning" and hits["rain_amount"] == "warning" and hits["uv"] == "warning"
    assert hits["wind"] == "advisory" and "heat" in hits and "rain_prob" in hits
 
 
def test_alert_agent_template_fallback_when_llm_down(env):
    store = get_store()
    rl = RunLog(store)
    out = alert_agent.run(BAD, pd.Timestamp("2026-11-16 12:00"), {}, LLMClient(rl), rl)
    assert out["new_alert"] and all(a["text_source"] == "template" for a in out["alerts"])
    assert all(len(a["message_public"]) > 10 and len(a["message_workers"]) > 10 for a in out["alerts"])
    rl.flush()
    assert len(store.read(C.FG_FAILURES)) >= 1 and len(store.read(C.FG_LLM_CALLS)) >= 1   # failure + call logged
 
 
def test_alert_not_repeated_when_unchanged(env):
    rl = RunLog(get_store())
    first = alert_agent.run(BAD, pd.Timestamp("2026-11-16 12:00"), {}, LLMClient(rl), rl)
    second = alert_agent.run(BAD, pd.Timestamp("2026-11-16 13:00"), first["active_alerts"], LLMClient(rl), rl)
    assert first["new_alert"] and not second["new_alert"]
 
 
def test_llm_json_extraction():
    assert extract_json('Sure! ```json\n{"alerts": []}\n```') == {"alerts": []}
    assert extract_json("no json here") is None
 
 
def test_report_fallback_and_schedule(env):
    rl = RunLog(get_store())
    res = report_agent.run(BAD, [], pd.Timestamp("2026-11-16 12:00"), "daily", LLMClient(rl), rl)
    assert res["report_source"] == "template" and C.CITY_NAME in res["report"]
    now = pd.Timestamp("2026-11-16 22:00")
    assert report_agent.should_run(now, True, now)[0]                           # new alert -> always
    assert report_agent.should_run(now, False, None)[0]                         # never written
    assert not report_agent.should_run(pd.Timestamp("2026-11-16 10:00"), False, pd.Timestamp("2026-11-16 08:00"))[0]
 
 
def test_psi_detects_shift_and_ignores_same_distribution():
    rng = np.random.default_rng(0)
    train = rng.normal(0, 1, 5000)
    edges = list(np.unique(np.quantile(train, np.linspace(0, 1, 11)))[1:-1])
    exp = (np.histogram(train, np.r_[-np.inf, edges, np.inf])[0] / len(train)).tolist()
    assert drift_agent.psi(rng.normal(0, 1, 168), edges, exp) < 0.25
    assert drift_agent.psi(rng.normal(2, 1, 168), edges, exp) > 0.25
 
 
def test_full_graph_runs_without_models_or_llm(backfilled):
    from agentweather.pipelines import agent_run
    final = agent_run.run()                                   # no champion + no LLM -> every fallback path
    assert set(final["forecast"]) >= {"aqi", "temp", "rain_prob", "wind_dir"}
    store = get_store()
    ledger = store.read(C.FG_LEDGER)
    assert len(ledger) == len(C.METRICS) * C.HORIZON          # one forecast per hour of the next day
    assert (ledger.target_ts > final["origin"]).all() and ledger.target_ts.nunique() == C.HORIZON
    assert len(store.read(C.FG_REPORTS)) == 1 and len(store.read(C.FG_AGENT_STATE)) == 1
    assert len(store.read(C.FG_FAILURES)) > 0
 
 
def test_drift_agent_flags_and_logs(backfilled, monkeypatch):
    from agentweather.agents.forecast_agent import load_recent_features
    from agentweather.registry import get_registry
    from agentweather.training.train import run_training
    store = get_store()
    run_training(store, get_registry(), metrics=["temp"], explain=False)
    feats = load_recent_features(store, rows=24 * 9)
    feats = feats.copy()
    feats["temp"] += 8                                         # simulate a sensor / climate shift
    monkeypatch.setattr(C, "GITHUB_TOKEN", "")
    rl = RunLog(store)
    out = drift_agent.run(store, feats, None, rl)
    assert any(r["drifted"] and r["metric_name"] == "temp" for r in out["drift_results"])
    assert "retrain_skipped_cooldown" in out["drift_action"]      # model was trained seconds ago -> cooldown
    monkeypatch.setattr(C, "RETRAIN_COOLDOWN_HOURS", 0)
    out = drift_agent.run(store, feats, None, rl)
    assert "retrain_not_triggered" in out["drift_action"]          # cooldown over, but no GitHub token set
    rl.flush()
    log = store.read(C.FG_DRIFT)
    assert {"metric_name", "drift_type", "score", "threshold", "action_taken"} <= set(log.columns)


def test_drift_limit_learns_normal_week_to_week_variation():
    from agentweather.training.train import normal_limit
    rng = np.random.default_rng(1)
    steady = rng.normal(0, 1, 24 * 7 * 12)
    jumpy = steady + np.repeat(rng.normal(0, 2, 12), 24 * 7)     # every week has its own level
    assert normal_limit(steady) == C.PSI_THRESHOLD
    assert normal_limit(jumpy) > 1


def test_alerts_cover_every_hour_of_the_outlook(env):
    """A hazard in any of the next 24 hours must alert, not only one 24 hours ahead."""
    start = pd.Timestamp("2026-11-16 12:00")
    outlook = [{**CALM, "target_ts": start + pd.Timedelta(hours=h)} for h in range(24)]
    outlook[3] = {**outlook[3], "aqi": 104}
    outlook[5] = {**outlook[5], "aqi": 160}
    rl = RunLog(get_store())
    out = alert_agent.run(CALM, outlook[-1]["target_ts"], {}, LLMClient(rl), rl, outlook)
    (alert,) = out["alerts"]
    assert alert["rule_id"] == "aqi" and alert["alert_level"] == "warning" and alert["value"] == 160
    assert alert["target_ts"] == outlook[5]["target_ts"] and len(json.loads(alert["warned_hours"])) == 2
    report = report_agent.run(CALM, out["alerts"], outlook[-1]["target_ts"], "new_alert", LLMClient(rl), rl, outlook)
    assert "highest AQI is 160" in report["report"]
