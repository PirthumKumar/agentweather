"""Drift Agent.
 * DATA drift  - live features (last 7 days) vs the training-window distribution, PSI per variable
 * MODEL drift - recent forecast error (matured ledger rows) vs the usual validation error, RMSE ratio
When a threshold is crossed: log the event, alert the team (webhook) and trigger an extra training run
(GitHub Actions workflow_dispatch) - at most once per RETRAIN_COOLDOWN_HOURS."""
from __future__ import annotations
 
import json
import logging
 
import numpy as np
import pandas as pd
import requests
 
from .. import config as C
from ..features.engineering import CORE
from .logs import RunLog, uid, utcnow
 
log = logging.getLogger(__name__)
 
 
def psi(live: np.ndarray, edges: list[float], expected: list[float]) -> float:
    live = live[~np.isnan(live)]
    if len(live) < 10:
        return float("nan")
    bins = np.r_[-np.inf, edges, np.inf]
    a = np.histogram(live, bins=bins)[0] / len(live)
    e = np.asarray(expected)
    a, e = np.clip(a, 1e-4, None), np.clip(e, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))
 
 
def data_drift(feats: pd.DataFrame, refs: pd.DataFrame) -> list[dict]:
    out = []
    live = feats.tail(C.DRIFT_LIVE_HOURS)
    if refs.empty:
        return out
    latest = refs.sort_values("trained_at").groupby("metric_name").tail(1)
    for _, r in latest.iterrows():
        v = r["metric_name"]
        if v not in live:
            continue
        score = psi(live[v].values.astype(float), json.loads(r["edges_json"]), json.loads(r["expected_json"]))
        limit = r.get("threshold")          # learned from normal weeks of the same season
        limit = float(limit) if pd.notna(limit) else C.PSI_THRESHOLD
        out.append({"metric_name": v, "drift_type": "data", "score": score, "threshold": limit,
                    "drifted": bool(score > limit) if score == score else False})
    return out
 
 
def model_drift(feats: pd.DataFrame, ledger: pd.DataFrame, model_metrics: pd.DataFrame) -> list[dict]:
    out = []
    if ledger.empty or model_metrics.empty:
        return out
    champ = model_metrics[model_metrics["is_champion"]].sort_values("trained_at").groupby("metric_name").tail(1)
    val_rmse = dict(zip(champ["metric_name"], champ["rmse"]))
    last_ts = feats.index.max()
    led = ledger[(ledger["target_ts"] <= last_ts) & (ledger["target_ts"] > last_ts - pd.Timedelta(hours=C.DRIFT_ERROR_HOURS))]
    for metric, grp in led.groupby("metric_name"):
        if metric not in val_rmse or metric not in feats:
            continue
        actual = feats[metric].reindex(grp["target_ts"]).values
        err = grp["forecast_value"].values - actual
        err = err[~np.isnan(err)]
        if len(err) < C.DRIFT_MIN_SAMPLES:
            continue
        recent = float(np.sqrt(np.mean(err ** 2)))
        ratio = recent / max(val_rmse[metric], 1e-6)
        out.append({"metric_name": metric, "drift_type": "model", "score": ratio, "threshold": C.MODEL_DRIFT_RATIO,
                    "drifted": bool(ratio > C.MODEL_DRIFT_RATIO), "recent_rmse": recent, "val_rmse": float(val_rmse[metric])})
    return out
 
 
ISSUE_TITLE = "Drift alert: AgentWeather"


def open_issue(text: str, run_log: RunLog) -> str:
    """Alert the team through a GitHub issue (GitHub e-mails the repository owner). One open issue is
    reused, with at most one new comment a day, so repeated drift does not flood the inbox."""
    api = f"https://api.github.com/repos/{C.GITHUB_REPOSITORY}/issues"
    head = {"Authorization": f"Bearer {C.GITHUB_TOKEN}", "Accept": "application/vnd.github+json"}
    try:
        r = requests.get(api, headers=head, params={"state": "open", "per_page": 100}, timeout=20)
        r.raise_for_status()
        old = next((i for i in r.json() if i.get("title") == ISSUE_TITLE), None)
        if old is None:
            r = requests.post(api, headers=head, json={"title": ISSUE_TITLE, "body": text}, timeout=20)
            done = "github_issue_opened"
        elif pd.Timestamp(utcnow()) - pd.Timestamp(old["updated_at"]).tz_localize(None) < pd.Timedelta(hours=24):
            return "github_issue_already_open"
        else:
            r = requests.post(f"{api}/{old['number']}/comments", headers=head, json={"body": text}, timeout=20)
            done = "github_issue_updated"
        r.raise_for_status()
        return done
    except Exception as exc:
        run_log.failure("drift_agent", "notify", "github_issue_error", repr(exc))
        return "github_issue_failed"


def notify_team(text: str, run_log: RunLog) -> str:
    sent = []
    if C.GITHUB_TOKEN and C.GITHUB_REPOSITORY:
        sent.append(open_issue(text, run_log))
    if C.ALERT_WEBHOOK_URL:
        sent.append(_webhook(text, run_log))
    if not sent:
        log.warning("DRIFT ALERT (no alert channel configured): %s", text)
        return "logged_only"
    return ",".join(sent)


def _webhook(text: str, run_log: RunLog) -> str:
    try:
        r = requests.post(C.ALERT_WEBHOOK_URL, json={"content": text, "text": text}, timeout=15)
        return "webhook_sent" if r.status_code < 300 else f"webhook_http_{r.status_code}"
    except Exception as exc:
        run_log.failure("drift_agent", "notify", "webhook_error", repr(exc))
        return "webhook_failed"
 
 
def trigger_training(reason: str, run_log: RunLog) -> str:
    """Dispatch the training workflow through the GitHub REST API (works with the default
    GITHUB_TOKEN of Actions when the job has `permissions: actions: write`)."""
    if not (C.GITHUB_TOKEN and C.GITHUB_REPOSITORY):
        return "retrain_not_triggered_no_github_token"
    url = f"https://api.github.com/repos/{C.GITHUB_REPOSITORY}/actions/workflows/{C.TRAIN_WORKFLOW_FILE}/dispatches"
    try:
        r = requests.post(url, headers={"Authorization": f"Bearer {C.GITHUB_TOKEN}", "Accept": "application/vnd.github+json"},
                          json={"ref": "main", "inputs": {"reason": reason[:100]}}, timeout=20)
        if r.status_code == 204:
            return "retrain_triggered"
        run_log.failure("drift_agent", "github", "dispatch_failed", f"HTTP {r.status_code}: {r.text[:200]}")
        return f"retrain_failed_http_{r.status_code}"
    except Exception as exc:
        run_log.failure("drift_agent", "github", "dispatch_error", repr(exc))
        return "retrain_failed"
 
 
def run(store, feats: pd.DataFrame, last_trigger_at, run_log: RunLog) -> dict:
    # Stale live data is a data-quality problem, not a distribution shift: comparing a frozen
    # 3-day-old window against the training reference reports drift on every variable and, with a
    # short cooldown, dispatches a training run every hour. Skip the check instead of crying wolf.
    if not feats.empty:
        age_h = (pd.Timestamp(utcnow()) - pd.Timestamp(feats.index.max())) / pd.Timedelta(hours=1)
        if age_h > C.DRIFT_MAX_AGE_HOURS:
            return {"drift_results": [], "drift_action": "skipped_stale_data",
                    "last_retrain_trigger_at": last_trigger_at,
                    "message": f"Drift not evaluated: live features are {age_h:.0f} h old"}
    refs = store.read(C.FG_DRIFT_REF)
    results = data_drift(feats, refs) + model_drift(feats, store.read(C.FG_LEDGER), store.read(C.FG_MODEL_METRICS))
    drifted = [r for r in results if r["drifted"]]
    action, trigger_time = "none", last_trigger_at
    if drifted:
        mm = store.read(C.FG_MODEL_METRICS)
        last_train = pd.Timestamp(mm["trained_at"].max()) if not mm.empty else None
        now = pd.Timestamp(utcnow())
        recent = [t for t in (last_train, pd.Timestamp(last_trigger_at) if last_trigger_at else None) if t is not None]
        in_cooldown = bool(recent) and (now - max(recent)) < pd.Timedelta(hours=C.RETRAIN_COOLDOWN_HOURS)
        summary = ", ".join(f"{r['metric_name']}[{r['drift_type']}] {r['score']:.2f}>{r['threshold']}" for r in drifted)
        notify = notify_team(f"AgentWeather drift detected in {C.CITY_NAME}: {summary}", run_log)
        if in_cooldown:
            action = f"alerted_team({notify});retrain_skipped_cooldown"
        else:
            res = trigger_training(f"drift: {summary}", run_log)
            action = f"alerted_team({notify});{res}"
            if res == "retrain_triggered":
                trigger_time = now.isoformat()
    for r in results:
        run_log.add(C.FG_DRIFT, drift_id=uid(), logged_at=utcnow(), metric_name=r["metric_name"], drift_type=r["drift_type"],
                    score=float(r["score"]), threshold=float(r["threshold"]), drifted=r["drifted"],
                    action_taken=action if r["drifted"] else "none")
    return {"drift_results": results, "drift_action": action, "last_retrain_trigger_at": trigger_time,
            "message": (f"{len(drifted)} drift event(s): {action}" if drifted else f"No drift ({len(results)} checks)")}
