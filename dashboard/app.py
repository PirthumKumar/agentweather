"""AgentWeather dashboard (Streamlit).  Run locally:  streamlit run dashboard/app.py"""
import json
import os
import sys
from pathlib import Path
 
import streamlit as st
 
# --- Streamlit Cloud secrets -> environment variables (must happen BEFORE importing the package)
try:
    for _k in ("MONGODB_URI", "MONGODB_DB", "HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT", "CITY_NAME", "CITY_LAT", "CITY_LON",
               "LOCAL_UTC_OFFSET_HOURS", "FG_VERSION", "HOPSWORKS_HOST"):
        if _k in st.secrets:
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
 
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
 
from agentweather import config as C
from agentweather.agents import rules
from agentweather.storage import get_store
 
st.set_page_config(page_title=f"AgentWeather - {C.CITY_NAME}", page_icon="⛅", layout="wide")
st.markdown("""<style>
.card{border-radius:14px;padding:14px 16px;background:linear-gradient(135deg,#1e3a5f,#2b6cb0);color:#fff;margin-bottom:8px}
.card h4{margin:0;font-size:0.85rem;opacity:.85;font-weight:500}.card .v{font-size:1.9rem;font-weight:700;line-height:1.2}
.card .s{font-size:0.8rem;opacity:.9}
.news{border-left:5px solid #2b6cb0;padding:6px 18px;background:rgba(43,108,176,.08);border-radius:6px}
.badge{padding:2px 8px;border-radius:10px;font-size:.75rem;color:#fff}
.b-advisory{background:#d69e2e}.b-warning{background:#dd6b20}.b-danger{background:#c53030}
</style>""", unsafe_allow_html=True)
 
LEVEL_ICON = {"advisory": "🟡", "warning": "🟠", "danger": "🔴"}
 
 
@st.cache_resource
def store():
    return get_store()
 
 
@st.cache_data(ttl=600, show_spinner="Reading Feature Store ...")
def table(name: str) -> pd.DataFrame:
    return store().read(name)
 
 
def local(ts) -> pd.Timestamp:
    return pd.Timestamp(ts) + pd.Timedelta(hours=C.LOCAL_UTC_OFFSET_HOURS)
 
 
# ------------------------------------------------------------------ data
feats, ledger = table(C.FG_FEATURES), table(C.FG_LEDGER)
reports, alerts, state = table(C.FG_REPORTS), table(C.FG_ALERTS), table(C.FG_AGENT_STATE)
 
with st.sidebar:
    st.title("⛅ AgentWeather")
    st.caption(f"24-hour weather & air-quality forecasts for **{C.CITY_NAME}**")
    st.caption(f"Data store: `{store().name}`")
    if st.button("🔄 Refresh data"):
        st.cache_data.clear()
        st.rerun()
    if not feats.empty:
        st.caption(f"Latest observation: {local(feats.ts.max()):%d %b %H:%M} local")
    st.caption("Stack: MongoDB Atlas · LangGraph · GitHub Actions · Streamlit")
 
if feats.empty:
    st.warning("The feature store is empty. Run the backfill first (see README).")
    st.stop()
feats = feats.sort_values("ts").set_index("ts")
 
tab_fc, tab_agents, tab_eda, tab_xai, tab_mon = st.tabs(
    ["🌤 Forecast", "🤖 Agent activity", "📊 EDA", "🔍 Explainability", "🛰 Monitoring & drift"])
 
# ================================================================== FORECAST
with tab_fc:
    st.header(f"{C.CITY_NAME}: next 24 hours")
    if ledger.empty:
        st.info("No forecasts in the ledger yet - run the agent pipeline.")
    else:
        latest_issue = ledger.issued_at.max()
        # Say out loud when what is shown is out of date: the dashboard never generates data itself,
        # it only mirrors the Feature Store, so a stopped / skipped hourly run looks identical to a
        # healthy one unless the age is surfaced.
        data_age_h = (pd.Timestamp.utcnow().tz_localize(None) - feats.index.max()) / pd.Timedelta(hours=1)
        if data_age_h > 3:
            st.warning(f"The newest observation is **{data_age_h:.0f} h old** "
                       f"({local(feats.index.max()):%d %b %H:%M} local). The hourly pipeline has not "
                       "written fresh data — the forecast below is for that older date, not for tomorrow.")
        cur = ledger[ledger.issued_at == latest_issue].set_index("metric_name")["forecast_value"]
        if {"wind_dir_sin", "wind_dir_cos"} <= set(cur.index):
            wd = rules.compass(np.rad2deg(np.arctan2(cur["wind_dir_sin"], cur["wind_dir_cos"])) % 360)
        else:
            wd = "-"
        st.caption(f"Forecast for **{local(latest_issue + pd.Timedelta(hours=24)):%A %d %b, %H:%M}** (local time), "
                   f"issued {local(latest_issue):%d %b %H:%M}")
        cards = [
            ("Air quality (US AQI)", f"{cur.get('aqi', np.nan):.0f}", rules.aqi_category(cur.get("aqi", 0))),
            ("Temperature", f"{cur.get('temp', np.nan):.1f} °C", f"feels like {rules.heat_index_c(cur.get('temp', 0), cur.get('humidity', 50)):.0f} °C"),
            ("Precipitation", f"{cur.get('precip_mm', 0):.1f} mm/h", f"rain probability {cur.get('rain', 0) * 100:.0f}%"),
            ("Humidity", f"{cur.get('humidity', np.nan):.0f} %", ""),
            ("UV index", f"{cur.get('uv', np.nan):.1f}", ""),
            ("Wind", f"{cur.get('wind_speed', np.nan):.1f} m/s", f"from the {wd}"),
        ]
        cols = st.columns(6)
        for c, (t, v, s) in zip(cols, cards):
            c.markdown(f'<div class="card"><h4>{t}</h4><div class="v">{v}</div><div class="s">{s or "&nbsp;"}</div></div>', unsafe_allow_html=True)
 
        # ---- 24h curves: forecasts whose target time lies in the next 24 h (latest issue per target hour)
        now = feats.index.max()
        led = ledger.sort_values("issued_at").drop_duplicates(["metric_name", "target_ts"], keep="last")
        fut = led[(led.target_ts > now) & (led.target_ts <= now + pd.Timedelta(hours=24))]
        panels = [("aqi", "AQI"), ("temp", "Temperature (°C)"), ("precip_mm", "Precipitation (mm/h)"),
                  ("humidity", "Humidity (%)"), ("uv", "UV index"), ("wind_speed", "Wind speed (m/s)")]
        st.subheader("Hour-by-hour outlook")
        grid = st.columns(3)
        for i, (m, label) in enumerate(panels):
            fig = go.Figure()
            hist = feats[m].tail(24)
            fig.add_scatter(x=hist.index.map(local), y=hist.values, name="observed", line=dict(color="#718096"))
            f = fut[fut.metric_name == m].sort_values("target_ts")
            fig.add_scatter(x=f.target_ts.map(local), y=f.forecast_value, name="forecast", line=dict(color="#2b6cb0", width=3))
            if m == "precip_mm":
                p = fut[fut.metric_name == "rain"].sort_values("target_ts")
                fig.add_scatter(x=p.target_ts.map(local), y=p.forecast_value, name="rain probability", yaxis="y2",
                                line=dict(color="#38a169", dash="dot"))
                fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 1], showgrid=False))
            fig.update_layout(title=label, height=260, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
            grid[i % 3].plotly_chart(fig, width="stretch")
        w = fut[fut.metric_name.isin(["wind_dir_sin", "wind_dir_cos"])].pivot(index="target_ts", columns="metric_name", values="forecast_value")
        if not w.empty:
            deg = (np.rad2deg(np.arctan2(w["wind_dir_sin"], w["wind_dir_cos"])) + 360) % 360
            st.caption("Wind direction (degrees, hourly): " + ", ".join(f"{local(t):%H}h {rules.compass(d)}" for t, d in deg.items()))
        if len(fut.target_ts.unique()) < 20:
            st.caption("ℹ The curve fills up as the hourly pipeline keeps running (one forecast per hour).")
 
    st.subheader("📰 Weather report")
    if reports.empty:
        st.info("No report yet.")
    else:
        r = reports.sort_values("generated_at").iloc[-1]
        text = str(r.report_text).split("\n", 1)
        st.markdown(f'<div class="news"><h3>{text[0]}</h3>' + (f"<p>{text[1].strip()}</p>".replace("\n\n", "</p><p>") if len(text) > 1 else "") + "</div>", unsafe_allow_html=True)
        st.caption(f"Written {local(r.generated_at):%d %b %H:%M} · trigger: {r.trigger} · written by: "
                   f"{'LLM (' + r.llm_model + ')' if r.text_source == 'llm' else 'rule-based fallback template'}")
 
# ================================================================== AGENTS
with tab_agents:
    st.header("Agent activity")
    st.subheader("🚨 Alerts (latest run)")
    if alerts.empty:
        st.success("No alerts have been raised yet.")
    else:
        last = alerts[alerts.issued_at == alerts.issued_at.max()]
        for _, a in last.sort_values("alert_level", key=lambda s: s.map(rules.RANK), ascending=False).iterrows():
            with st.expander(f"{LEVEL_ICON[a.alert_level]} {a.title} - {a.alert_level.upper()} (forecast {a.value:.1f}, threshold {a.threshold})", expanded=True):
                st.markdown(f"**General public:** {a.message_public}")
                st.markdown(f"**Sensitive groups:** {a.message_sensitive}")
                st.markdown(f"**Outdoor workers:** {a.message_workers}")
                st.caption(f"Wording by: {a.text_source}")
        with st.expander("Alert history"):
            st.dataframe(alerts.sort_values("issued_at", ascending=False)[["issued_at", "title", "alert_level", "value", "is_new", "text_source"]].head(200), width="stretch")
    st.subheader("Recent agent runs")
    if not state.empty:
        rows = []
        for _, s in state.sort_values("saved_at", ascending=False).head(12).iterrows():
            for a in json.loads(s.state_json).get("activity", []):
                rows.append({"run": local(s.saved_at).strftime("%d %b %H:%M"), "agent": a["agent"], "what happened": a["message"]})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.subheader("LLM calls")
    calls, fails = table(C.FG_LLM_CALLS), table(C.FG_FAILURES)
    if calls.empty:
        st.info("No LLM calls logged yet.")
    else:
        ok = (calls.call_status == "success").mean()
        c1, c2, c3 = st.columns(3)
        c1.metric("Calls logged", len(calls))
        c2.metric("Success rate", f"{ok:.0%}")
        c3.metric("Median latency (successful)", f"{calls[calls.call_status == 'success'].latency_ms.median():.0f} ms" if ok else "-")
        st.dataframe(calls.sort_values("logged_at", ascending=False)[["logged_at", "agent", "purpose", "model", "latency_ms", "call_status", "error_message"]].head(100), width="stretch", hide_index=True)
        with st.expander("Inspect a prompt / response"):
            row = calls.sort_values("logged_at", ascending=False).head(30).reset_index(drop=True)
            i = st.number_input("Row (0 = newest)", 0, len(row) - 1, 0)
            st.text_area("Prompt", row.loc[i, "prompt"], height=160)
            st.text_area("Response", row.loc[i, "response_text"], height=160)
    st.subheader("❌ Failed agent calls")
    if fails.empty:
        st.success("No failures logged.")
    else:
        st.dataframe(fails.sort_values("logged_at", ascending=False)[["logged_at", "agent", "component", "model", "error_type", "error_message", "resolution"]].head(200), width="stretch", hide_index=True)
 
# ================================================================== EDA
with tab_eda:
    st.header("Exploratory data analysis")
    names = {"aqi": "AQI", "temp": "Temperature °C", "precip_mm": "Precipitation mm/h", "humidity": "Humidity %", "uv": "UV index", "wind_speed": "Wind speed m/s", "wind_dir": "Wind direction °"}
    m = st.selectbox("Metric", list(names), format_func=names.get)
    d = feats[[m]].dropna()
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.line(d.reset_index(), x="ts", y=m, title=f"{names[m]} over time").update_layout(height=300), width="stretch")
    c2.plotly_chart(px.histogram(d, x=m, nbins=50, title="Distribution").update_layout(height=300), width="stretch")
    c3, c4 = st.columns(2)
    prof = d.assign(hour=d.index.hour)
    c3.plotly_chart(px.box(prof, x="hour", y=m, title="Daily cycle (UTC hour)").update_layout(height=300), width="stretch")
    ac = [d[m].autocorr(l) for l in range(1, 73)]
    c4.plotly_chart(px.bar(x=list(range(1, 73)), y=ac, labels={"x": "lag (h)", "y": "autocorrelation"}, title="Autocorrelation (peak at 24 h = daily pattern)").update_layout(height=300), width="stretch")
    c5, c6 = st.columns(2)
    core = ["aqi", "temp", "precip_mm", "humidity", "uv", "wind_speed"]
    c5.plotly_chart(px.imshow(feats[core].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Correlation").update_layout(height=380), width="stretch")
    if "n_imputed" in feats:
        miss = feats["n_imputed"].resample("D").sum()
        c6.plotly_chart(px.bar(miss, title="Imputed values per day (data-quality check)").update_layout(height=380, showlegend=False), width="stretch")
    st.dataframe(feats[core + ["wind_dir"]].describe().T.round(2), width="stretch")
 
# ================================================================== XAI
with tab_xai:
    st.header("Why does the model predict this?")
    ex = table(C.FG_EXPLAIN)
    if ex.empty:
        st.info("Explanations are created by the training pipeline - run it once.")
    else:
        ex = ex[ex.trained_at == ex.trained_at.max()]
        metric = st.selectbox("Target", sorted(ex.metric_name.unique()), format_func=lambda x: C.METRIC_LABELS.get(x, x))
        a, b = st.columns(2)
        s = ex[(ex.metric_name == metric) & (ex.method == "shap")].sort_values("weight")
        a.plotly_chart(px.bar(s, x="weight", y="feature_name", orientation="h", title="SHAP - global importance (mean |impact|)").update_layout(height=480), width="stretch")
        l = ex[(ex.metric_name == metric) & (ex.method == "lime")].sort_values("weight")
        b.plotly_chart(px.bar(l, x="weight", y="feature_name", orientation="h", color=l.weight > 0, title="LIME - why the newest validation forecast came out as it did").update_layout(height=480, showlegend=False), width="stretch")
        st.caption("Explanations are computed on the Random Forest of each target. SHAP: average push (in target units) a feature gives to the forecast. LIME: positive = pushes the forecast up, negative = down, for one specific forecast.")
 
# ================================================================== MONITORING
with tab_mon:
    st.header("Model performance & drift")
    mm, dl = table(C.FG_MODEL_METRICS), table(C.FG_DRIFT)
    if mm.empty:
        st.info("No training runs yet.")
    else:
        run = mm[mm.trained_at == mm.trained_at.max()]
        st.subheader(f"Latest training run ({local(run.trained_at.iloc[0]):%d %b %H:%M})")
        st.dataframe(run[["metric_name", "model_name", "family", "rmse", "mae", "r2", "skill_vs_naive", "beats_baseline", "is_champion", "promoted"]].round(3), width="stretch", hide_index=True)
        st.plotly_chart(px.bar(run, x="metric_name", y="skill_vs_naive", color="model_name", barmode="group", title="Skill vs naive baseline (>0 = beats 'same as 24 h ago')").update_layout(height=380), width="stretch")
        hist = mm[mm.is_champion].sort_values("trained_at")
        st.plotly_chart(px.line(hist, x="trained_at", y="rmse", color="metric_name", title="Champion validation RMSE per training run").update_layout(height=320), width="stretch")
        st.caption(f"Promotions so far: {int(mm.promoted.sum())} · training runs: {mm.trained_at.nunique()}")
    st.subheader("Drift")
    if dl.empty:
        st.info("No drift checks logged yet.")
    else:
        latest = dl[dl.logged_at == dl.logged_at.max()]
        st.plotly_chart(px.bar(latest, x="metric_name", y="score", color="drift_type", barmode="group", title="Latest drift scores (PSI for data, RMSE ratio for model)").update_layout(height=340), width="stretch")
        ev = dl[dl.drifted].sort_values("logged_at", ascending=False)
        st.metric("Drift events (all time)", len(ev))
        st.dataframe(ev[["logged_at", "metric_name", "drift_type", "score", "threshold", "action_taken"]].head(200), width="stretch", hide_index=True) if len(ev) else st.success("No drift events so far.")
        st.dataframe(dl.sort_values("logged_at", ascending=False).head(100), width="stretch", hide_index=True)
