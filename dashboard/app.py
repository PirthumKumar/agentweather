"""AgentWeather dashboard (Streamlit).  Run locally:  streamlit run dashboard/app.py"""
import json
import os
import sys
from pathlib import Path

import streamlit as st

# --- Streamlit Cloud secrets -> environment variables (must happen BEFORE importing the package)
try:
    for _k in ("MONGODB_URI", "MONGODB_DB", "CITY_NAME", "CITY_LAT", "CITY_LON", "LOCAL_UTC_OFFSET_HOURS"):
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
.card{border-radius:14px;padding:14px 16px;color:#fff;margin-bottom:10px;min-height:128px}
.card .t{font-size:.9rem;opacity:.9}.card .v{font-size:1.8rem;font-weight:700;line-height:1.3}
.card .s{font-size:.82rem;opacity:.95}
.news{border-left:5px solid #2b6cb0;padding:6px 18px;background:rgba(43,108,176,.08);border-radius:6px}
</style>""", unsafe_allow_html=True)

BLUE = "#2b6cb0"
LEVEL_ICON = {"advisory": "🟡", "warning": "🟠", "danger": "🔴"}
AQI_STYLE = {
    "Good": ("#2f855a", "Air is clean. Enjoy outdoor activities."),
    "Moderate": ("#b7791f", "Air is acceptable. Very sensitive people should take care."),
    "Unhealthy for sensitive groups": ("#c05621", "Children, older people and people with breathing problems should reduce outdoor activity."),
    "Unhealthy": ("#c53030", "Everyone should reduce long outdoor activity. A mask helps."),
    "Very unhealthy": ("#6b46c1", "Avoid outdoor activity."),
    "Hazardous": ("#742a2a", "Stay indoors with windows closed."),
}
# column -> (name, unit, decimals)
PANELS = {"aqi": ("Air quality (AQI)", "", 0), "temp": ("Temperature", "°C", 1), "precip_mm": ("Rain amount", "mm/h", 1),
          "humidity": ("Humidity", "%", 0), "uv": ("UV index", "", 1), "wind_speed": ("Wind speed", "m/s", 1)}


@st.cache_resource
def store():
    return get_store()


@st.cache_data(ttl=600, show_spinner="Loading data ...")
def table(name: str) -> pd.DataFrame:
    return store().read(name)


def local(ts):
    return pd.Timestamp(ts) + pd.Timedelta(hours=C.LOCAL_UTC_OFFSET_HOURS)


def card(col, title, value, note="", color=BLUE):
    col.markdown(f'<div class="card" style="background:{color}"><div class="t">{title}</div>'
                 f'<div class="v">{value}</div><div class="s">{note or "&nbsp;"}</div></div>', unsafe_allow_html=True)


def uv_word(v):
    return "Low" if v < 3 else "Medium" if v < 6 else "High" if v < 8 else "Very high"


def wind_from(sin, cos):
    return rules.compass(np.rad2deg(np.arctan2(sin, cos)) % 360)


def chart(fig, height=300, **kw):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=45, b=10), **kw)
    return fig


# ------------------------------------------------------------------ data
feats, ledger = table(C.FG_FEATURES), table(C.FG_LEDGER)

with st.sidebar:
    st.title("⛅ AgentWeather")
    st.write(f"Weather and air-quality forecast for **{C.CITY_NAME}**")
    if st.button("🔄 Refresh data"):
        st.cache_data.clear()
        st.rerun()
    st.caption("All times are Karachi local time." if C.CITY_NAME == "Karachi" else "All times are local time.")
    st.caption("Built with MongoDB Atlas · LangGraph · GitHub Actions · Streamlit")

if feats.empty:
    if store().name != "mongodb":
        st.error("Not connected to MongoDB. Open the app Settings, then Secrets, add MONGODB_URI, save and reboot the app.")
    else:
        st.warning(f"Connected to MongoDB, but database '{C.MONGODB_DB}' has no data. Check MONGODB_DB in Secrets, then press Refresh data.")
    st.stop()
feats = feats.sort_values("ts").set_index("ts")
now, last = feats.index.max(), feats.sort_index().iloc[-1]

st.title(f"⛅ {C.CITY_NAME} weather and air quality")
age_h = (pd.Timestamp.now(tz="UTC").tz_localize(None) - now) / pd.Timedelta(hours=1)
st.caption(f"Latest data: **{local(now):%A %d %b, %H:%M}**")
if age_h > 3:
    st.warning(f"⚠️ The data is **{age_h:.0f} hours old**. The hourly update has not run, so this forecast may be out of date.")

tab_fc, tab_agents, tab_eda, tab_xai, tab_mon = st.tabs(
    ["🌤 Forecast", "🚨 Alerts and agents", "📊 Past data", "🔍 Why this forecast", "🩺 System health"])

# ================================================================== FORECAST
with tab_fc:
    fut = pd.DataFrame()
    if not ledger.empty:
        led = ledger.sort_values("issued_at").drop_duplicates(["metric_name", "target_ts"], keep="last")
        fut = led[(led.target_ts > now) & (led.target_ts <= now + pd.Timedelta(hours=24))]
        fut = fut.pivot(index="target_ts", columns="metric_name", values="forecast_value").sort_index()
        for col in ("aqi", "precip_mm", "rain", "uv", "wind_speed", "humidity"):
            if col in fut:
                fut[col] = fut[col].clip(lower=0)
        if "rain" in fut:
            fut["rain"] = fut["rain"].clip(upper=1)

    st.subheader("Now")
    c = st.columns(6)
    cat = rules.aqi_category(last.aqi)
    card(c[0], "Air quality (AQI)", f"{last.aqi:.0f}", cat, AQI_STYLE[cat][0])
    card(c[1], "Temperature", f"{last.temp:.1f} °C", f"Feels like {rules.heat_index_c(last.temp, last.humidity):.0f} °C")
    card(c[2], "Rain", f"{last.precip_mm:.1f} mm/h", "No rain" if last.precip_mm < 0.1 else "Raining")
    card(c[3], "Humidity", f"{last.humidity:.0f} %")
    card(c[4], "UV index", f"{last.uv:.1f}", uv_word(last.uv))
    card(c[5], "Wind", f"{last.wind_speed:.1f} m/s", f"From {rules.compass(last.wind_dir)}")

    st.subheader("Next 24 hours")
    if fut.empty or not set(PANELS) <= set(fut.columns):
        st.info("No forecast for the next 24 hours yet. It appears after the next hourly run.")
    else:
        peak_t = fut.aqi.idxmax()
        peak_cat = rules.aqi_category(fut.aqi.max())
        st.info(f"**Advice:** {AQI_STYLE[peak_cat][1]}  \nHighest AQI expected around **{local(peak_t):%H:%M}** ({local(peak_t):%a}).")
        c = st.columns(6)
        card(c[0], "Highest AQI", f"{fut.aqi.max():.0f}", peak_cat, AQI_STYLE[peak_cat][0])
        card(c[1], "Temperature", f"{fut.temp.min():.0f} to {fut.temp.max():.0f} °C", "Lowest to highest")
        chance = f"{fut.rain.max() * 100:.0f} %" if "rain" in fut else "-"
        card(c[2], "Chance of rain", chance, f"Up to {fut.precip_mm.max():.1f} mm/h")
        card(c[3], "Humidity", f"{fut.humidity.min():.0f} to {fut.humidity.max():.0f} %", "Lowest to highest")
        card(c[4], "Highest UV", f"{fut.uv.max():.1f}", uv_word(fut.uv.max()))
        direction = ""
        if {"wind_dir_sin", "wind_dir_cos"} <= set(fut.columns):
            direction = f"Mostly from {wind_from(fut.wind_dir_sin.mean(), fut.wind_dir_cos.mean())}"
        card(c[5], "Strongest wind", f"{fut.wind_speed.max():.1f} m/s", direction)
        if len(fut) < 20:
            st.caption(f"Only {len(fut)} of 24 hours are available so far.")

        st.subheader("Hour by hour")
        st.caption("Grey line = what already happened. Blue line = forecast.")
        hist = feats.tail(24)
        grid = st.columns(2)
        for i, (m, (name, unit, _)) in enumerate(PANELS.items()):
            fig = go.Figure()
            fig.add_scatter(x=hist.index.map(local), y=hist[m], name="Past", line=dict(color="#a0aec0"))
            fig.add_scatter(x=fut.index.map(local), y=fut[m], name="Forecast", line=dict(color=BLUE, width=3))
            grid[i % 2].plotly_chart(chart(fig, 280, title=f"{name} ({unit})" if unit else name,
                                           hovermode="x unified", legend=dict(orientation="h", y=-0.2)), width="stretch")

        with st.expander("See the forecast as a table"):
            out = pd.DataFrame({"Time": [f"{local(t):%a %H:%M}" for t in fut.index]})
            for m, (name, unit, dec) in PANELS.items():
                out[f"{name} ({unit})" if unit else name] = fut[m].round(dec).values
            if "rain" in fut:
                out["Chance of rain (%)"] = (fut.rain * 100).round(0).values
            if {"wind_dir_sin", "wind_dir_cos"} <= set(fut.columns):
                out["Wind from"] = [wind_from(s, k) for s, k in zip(fut.wind_dir_sin, fut.wind_dir_cos)]
            st.dataframe(out, width="stretch", hide_index=True)

    with st.expander("What do the AQI colours mean?"):
        for (name, (color, advice)), rng in zip(AQI_STYLE.items(), ["0-50", "51-100", "101-150", "151-200", "201-300", "Above 300"]):
            st.markdown(f'<span style="color:{color}">⬤</span> **{rng} {name}:** {advice}', unsafe_allow_html=True)

    st.subheader("📰 Weather report")
    reports = table(C.FG_REPORTS)
    if reports.empty:
        st.info("No report yet.")
    else:
        r = reports.sort_values("generated_at").iloc[-1]
        text = str(r.report_text).split("\n", 1)
        body = f"<p>{text[1].strip()}</p>".replace("\n\n", "</p><p>") if len(text) > 1 else ""
        st.markdown(f'<div class="news"><h3>{text[0]}</h3>{body}</div>', unsafe_allow_html=True)
        writer = f"AI model ({r.llm_model})" if r.text_source == "llm" else "a fixed template (the AI model was not available)"
        st.caption(f"Written on {local(r.generated_at):%d %b at %H:%M} by {writer}.")

# ================================================================== AGENTS
with tab_agents:
    st.caption("Software agents check the forecast, warn about risks and write the report.")
    alerts, state = table(C.FG_ALERTS), table(C.FG_AGENT_STATE)
    st.subheader("Latest alerts")
    if alerts.empty:
        st.success("No alerts. Nothing dangerous is expected.")
    else:
        latest = alerts[alerts.issued_at == alerts.issued_at.max()]
        st.caption(f"Raised on {local(latest.issued_at.iloc[0]):%d %b at %H:%M}")
        for _, a in latest.sort_values("alert_level", key=lambda s: s.map(rules.RANK), ascending=False).iterrows():
            with st.expander(f"{LEVEL_ICON[a.alert_level]} {a.title} ({a.alert_level})", expanded=True):
                st.markdown(f"**Everyone:** {a.message_public}")
                st.markdown(f"**Sensitive people:** {a.message_sensitive}")
                st.markdown(f"**Outdoor workers:** {a.message_workers}")
                st.caption(f"Forecast value {a.value:.1f}, alert limit {a.threshold}")
        with st.expander("Alert history"):
            st.dataframe(alerts.sort_values("issued_at", ascending=False)[["issued_at", "title", "alert_level", "value"]].head(200),
                         width="stretch", hide_index=True)

    st.subheader("What the agents did")
    rows = []
    if not state.empty:
        for _, s in state.sort_values("saved_at", ascending=False).head(12).iterrows():
            for a in json.loads(s.state_json).get("activity", []):
                rows.append({"Time": local(s.saved_at).strftime("%d %b %H:%M"), "Agent": a["agent"], "Action": a["message"]})
    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("No agent runs yet.")

    st.subheader("AI model calls")
    calls, fails = table(C.FG_LLM_CALLS), table(C.FG_FAILURES)
    if calls.empty:
        st.info("No AI model calls yet.")
    else:
        good = calls[calls.call_status == "success"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Total calls", len(calls))
        c2.metric("Successful", f"{len(good) / len(calls):.0%}")
        c3.metric("Typical answer time", f"{good.latency_ms.median() / 1000:.1f} s" if len(good) else "-")
        with st.expander("Details of each call"):
            st.dataframe(calls.sort_values("logged_at", ascending=False)[["logged_at", "agent", "purpose", "model", "latency_ms", "call_status", "error_message"]].head(100),
                         width="stretch", hide_index=True)
    st.subheader("Failed calls")
    if fails.empty:
        st.success("No failures.")
    else:
        st.caption(f"{len(fails)} failures recorded. Each one shows how it was handled.")
        st.dataframe(fails.sort_values("logged_at", ascending=False)[["logged_at", "agent", "component", "model", "error_type", "error_message", "resolution"]].head(200),
                     width="stretch", hide_index=True)

# ================================================================== PAST DATA
with tab_eda:
    st.caption("Explore the history that the models learn from.")
    names = {m: f"{n} ({u})" if u else n for m, (n, u, _) in PANELS.items()}
    m = st.selectbox("Choose what to see", list(names), format_func=names.get)
    d = feats[[m]].dropna()
    daily = d.set_axis(d.index.map(local)).resample("D").mean()
    st.plotly_chart(chart(px.line(daily, y=m, title=f"{names[m]}: daily average"), showlegend=False,
                          xaxis_title=None, yaxis_title=None), width="stretch")
    c1, c2 = st.columns(2)
    hourly = d.groupby(d.index.map(local).hour)[m].mean()
    c1.plotly_chart(chart(px.bar(x=hourly.index, y=hourly.values, title="Average for each hour of the day"),
                          xaxis_title="Hour", yaxis_title=None), width="stretch")
    c2.plotly_chart(chart(px.histogram(d, x=m, nbins=50, title="How often each value happens"),
                          xaxis_title=None, yaxis_title="Hours"), width="stretch")
    with st.expander("More analysis"):
        ac = [d[m].autocorr(lag) for lag in range(1, 73)]
        st.plotly_chart(chart(px.bar(x=list(range(1, 73)), y=ac, labels={"x": "Hours apart", "y": "Similarity"},
                                     title="Similarity with earlier hours (a peak at 24 means a daily pattern)")), width="stretch")
        core = list(PANELS)
        st.plotly_chart(chart(px.imshow(feats[core].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                        title="Which values move together"), 420), width="stretch")
        if "n_imputed" in feats:
            st.plotly_chart(chart(px.bar(feats["n_imputed"].resample("D").sum(), title="Missing values filled in per day"),
                                  showlegend=False), width="stretch")
        st.dataframe(feats[core + ["wind_dir"]].describe().T.round(2), width="stretch")

# ================================================================== EXPLAINABILITY
with tab_xai:
    st.caption("Which information the model used most to make its forecast (SHAP and LIME).")
    ex = table(C.FG_EXPLAIN)
    if ex.empty:
        st.info("Explanations appear after the training workflow runs.")
    else:
        options = sorted(ex.metric_name.unique())
        metric = st.selectbox("Choose a forecast", options, format_func=lambda x: C.METRIC_LABELS.get(x, x))
        one = ex[ex.metric_name == metric]
        one = one[one.trained_at == one.trained_at.max()]
        a, b = st.columns(2)
        s = one[one.method == "shap"].sort_values("weight")
        a.plotly_chart(chart(px.bar(s, x="weight", y="feature_name", orientation="h", title="SHAP: what matters most overall"),
                             480, xaxis_title="Importance", yaxis_title=None), width="stretch")
        li = one[one.method == "lime"].sort_values("weight")
        b.plotly_chart(chart(px.bar(li, x="weight", y="feature_name", orientation="h", title="LIME: one example forecast"),
                             480, xaxis_title="Pushes down  |  pushes up", yaxis_title=None), width="stretch")
        st.caption("Longer bar = stronger effect. These explanations are made with the Random Forest model of each forecast.")

# ================================================================== SYSTEM HEALTH
with tab_mon:
    mm, dl = table(C.FG_MODEL_METRICS), table(C.FG_DRIFT)
    st.subheader("How good are the models?")
    if mm.empty:
        st.info("No training runs yet.")
    else:
        st.caption("We compare each model with a simple guess: 'the same as 24 hours ago'. A positive improvement means the model is better.")
        best = mm[mm.is_champion].sort_values("trained_at").drop_duplicates("metric_name", keep="last")
        view = pd.DataFrame({"Forecast": best.metric_name.map(lambda x: C.METRIC_LABELS.get(x, x)), "Model in use": best.model_name,
                             "Average error (RMSE)": best.rmse.round(2), "Improvement over simple guess (%)": (best.skill_vs_naive * 100).round(0),
                             "Last checked": [f"{local(t):%d %b %H:%M}" for t in best.trained_at]})
        st.dataframe(view, width="stretch", hide_index=True)
        with st.expander("All models from the latest training run"):
            run = mm[mm.trained_at == mm.trained_at.max()]
            st.dataframe(run[["metric_name", "model_name", "family", "rmse", "mae", "r2", "skill_vs_naive", "is_champion", "promoted"]].round(3),
                         width="stretch", hide_index=True)
    st.subheader("Has the data changed? (drift)")
    if dl.empty:
        st.info("No drift checks yet.")
    else:
        latest = dl[dl.logged_at == dl.logged_at.max()]
        changed = sorted(latest[latest.drifted].metric_name.unique())
        if changed:
            st.warning("Recent data or errors differ from what the model learned for: "
                       + ", ".join(C.METRIC_LABELS.get(x, x) for x in changed))
        else:
            st.success("No important change found in the latest check.")
        with st.expander("Drift scores and history"):
            st.plotly_chart(chart(px.bar(latest, x="metric_name", y="score", color="drift_type", barmode="group",
                                         title="Latest drift scores"), 340), width="stretch")
            st.dataframe(dl.sort_values("logged_at", ascending=False)[["logged_at", "metric_name", "drift_type", "score", "threshold", "drifted", "action_taken"]].head(200),
                         width="stretch", hide_index=True)
