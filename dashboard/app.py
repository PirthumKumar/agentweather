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
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;margin-bottom:18px}
.card{border-radius:16px;padding:14px 16px;color:#fff;box-shadow:0 2px 8px rgba(0,0,0,.12)}
.card .t{font-size:.9rem;opacity:.92}.card .v{font-size:1.7rem;font-weight:700;line-height:1.35;white-space:nowrap}
.card .s{font-size:.82rem;opacity:.95}
.news{border-left:5px solid #2b6cb0;padding:6px 18px;background:rgba(43,108,176,.08);border-radius:6px}
</style>""", unsafe_allow_html=True)

BLUE = "#2b6cb0"
LEVEL_ICON = {"advisory": "🟡", "warning": "🟠", "danger": "🔴"}
# AQI level -> (colour, dot, advice)
AQI_STYLE = {
    "Good": ("#2f855a", "🟢", "Air is clean. Enjoy outdoor activities."),
    "Moderate": ("#975a16", "🟡", "Air is acceptable. Very sensitive people should take care."),
    "Unhealthy for sensitive groups": ("#c05621", "🟠", "Children, older people and people with breathing problems should reduce outdoor activity."),
    "Unhealthy": ("#c53030", "🔴", "Everyone should reduce long outdoor activity. A mask helps."),
    "Very unhealthy": ("#6b46c1", "🟣", "Avoid outdoor activity."),
    "Hazardous": ("#742a2a", "🟤", "Stay indoors with windows closed."),
}
# column -> (name, unit, decimals)
PANELS = {"aqi": ("Air quality (AQI)", "", 0), "temp": ("Temperature", "°C", 1), "precip_mm": ("Rain amount", "mm/h", 1),
          "humidity": ("Humidity", "%", 0), "uv": ("UV index", "", 1), "wind_speed": ("Wind speed", "m/s", 1)}
PAGES = ["🏠 Home", "🕒 Next 24 hours", "📰 Weather report", "🚨 Alerts and agents",
         "📊 Past data", "🔍 Why this forecast", "🩺 System health"]


@st.cache_resource
def store():
    return get_store()


@st.cache_data(ttl=600, show_spinner="Loading data ...")
def table(name: str) -> pd.DataFrame:
    return store().read(name)


def local(ts):
    return pd.Timestamp(ts) + pd.Timedelta(hours=C.LOCAL_UTC_OFFSET_HOURS)


def when(ts):
    return f"{local(ts):%a %d %b, %H:%M}"


def card(title, value, note="", color=BLUE):
    return (f'<div class="card" style="background:{color}"><div class="t">{title}</div>'
            f'<div class="v">{value}</div><div class="s">{note or "&nbsp;"}</div></div>')


def show_cards(cards):
    st.markdown(f'<div class="grid">{"".join(cards)}</div>', unsafe_allow_html=True)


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
    page = st.radio("Menu", PAGES)
    st.divider()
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
now, last = feats.index.max(), feats.iloc[-1]

# next 24 hours: newest forecast for each hour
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
ready = not fut.empty and set(PANELS) <= set(fut.columns)

st.title(f"{page}")
st.caption(f"{C.CITY_NAME} · latest data: **{when(now)}**")
if (pd.Timestamp.now(tz="UTC").tz_localize(None) - now) / pd.Timedelta(hours=1) > 3:
    st.warning("⚠️ The data is more than 3 hours old. The hourly update has not run, so this forecast may be out of date.")
if page in PAGES[:2]:
    if ready:
        st.markdown(f"**Forecast from {when(fut.index[0])} to {when(fut.index[-1])}**")
    else:
        st.info("No forecast for the next 24 hours yet. It appears after the next hourly run.")

# ================================================================== HOME
if page == PAGES[0]:
    st.subheader("Right now")
    cat = rules.aqi_category(last.aqi)
    show_cards([
        card("Air quality (AQI)", f"{last.aqi:.0f}", cat, AQI_STYLE[cat][0]),
        card("Temperature", f"{last.temp:.1f} °C", f"Feels like {rules.heat_index_c(last.temp, last.humidity):.0f} °C"),
        card("Rain", f"{last.precip_mm:.1f} mm/h", "No rain" if last.precip_mm < 0.1 else "Raining"),
        card("Humidity", f"{last.humidity:.0f} %"),
        card("UV index", f"{last.uv:.1f}", uv_word(last.uv)),
        card("Wind", f"{last.wind_speed:.1f} m/s", f"From {rules.compass(last.wind_dir)}"),
    ])
    if ready:
        st.subheader("The next 24 hours in short")
        peak_cat = rules.aqi_category(fut.aqi.max())
        st.info(f"{AQI_STYLE[peak_cat][1]} **Advice:** {AQI_STYLE[peak_cat][2]}")
        chance = f"{fut.rain.max() * 100:.0f} %" if "rain" in fut else "-"
        show_cards([
            card("Highest AQI", f"{fut.aqi.max():.0f}", when(fut.aqi.idxmax()), AQI_STYLE[peak_cat][0]),
            card("Warmest", f"{fut.temp.max():.0f} °C", when(fut.temp.idxmax())),
            card("Coolest", f"{fut.temp.min():.0f} °C", when(fut.temp.idxmin())),
            card("Chance of rain", chance, f"Up to {fut.precip_mm.max():.1f} mm/h"),
            card("Highest UV", f"{fut.uv.max():.1f}", uv_word(fut.uv.max())),
            card("Strongest wind", f"{fut.wind_speed.max():.1f} m/s", when(fut.wind_speed.idxmax())),
        ])
        st.subheader("Every 3 hours")
        steps = []
        for t, row in fut.iloc[::3].iterrows():
            level = rules.aqi_category(row.aqi)
            rain = f" · rain {row.rain * 100:.0f}%" if "rain" in fut else ""
            steps.append(card(when(t), f"{row.temp:.0f} °C", f"AQI {row.aqi:.0f}{rain}", AQI_STYLE[level][0]))
        show_cards(steps)
        st.caption("Card colour shows the air quality: green is good, orange and red are unhealthy.")

# ================================================================== NEXT 24 HOURS
if page == PAGES[1] and ready:
    choices = {**PANELS, "rain": ("Chance of rain", "0 to 1", 2)} if "rain" in fut else PANELS
    pick = st.radio("Show chart for", list(choices), format_func=lambda k: choices[k][0], horizontal=True)
    name, unit, dec = choices[pick]
    hist = feats.tail(24)
    fig = go.Figure()
    fig.add_scatter(x=hist.index.map(local), y=hist[pick], name="Already happened", line=dict(color="#a0aec0"))
    fig.add_scatter(x=fut.index.map(local), y=fut[pick], name="Forecast", mode="lines+markers", line=dict(color=BLUE, width=3))
    fig.update_xaxes(tickformat="%H:%M<br>%d %b", nticks=9)
    if pick == "precip_mm":
        fig.update_yaxes(range=[0, max(1.0, float(fut[pick].max()) * 1.2)])
    st.plotly_chart(chart(fig, 420, title=f"{name} ({unit})" if unit else name, hovermode="x unified",
                          legend=dict(orientation="h", y=-0.25)), width="stretch")

    st.subheader("Hour by hour")
    out = pd.DataFrame({"Date": [f"{local(t):%a %d %b}" for t in fut.index],
                        "Time": [f"{local(t):%H:%M}" for t in fut.index],
                        "Air quality": [f"{AQI_STYLE[rules.aqi_category(v)][1]} {v:.0f}" for v in fut.aqi]})
    out["Temperature (°C)"] = fut.temp.round(1).values
    if "rain" in fut:
        out["Chance of rain (%)"] = (fut.rain * 100).round(0).values
    out["Rain (mm/h)"] = fut.precip_mm.round(1).values
    out["Humidity (%)"] = fut.humidity.round(0).values
    out["UV"] = fut.uv.round(1).values
    out["Wind (m/s)"] = fut.wind_speed.round(1).values
    if {"wind_dir_sin", "wind_dir_cos"} <= set(fut.columns):
        out["Wind from"] = [wind_from(s, k) for s, k in zip(fut.wind_dir_sin, fut.wind_dir_cos)]
    st.dataframe(out, width="stretch", hide_index=True, height=880)
    with st.expander("What do the AQI colours mean?"):
        for (level, (_, dot, advice)), rng in zip(AQI_STYLE.items(), ["0-50", "51-100", "101-150", "151-200", "201-300", "Above 300"]):
            st.markdown(f"{dot} **{rng} {level}:** {advice}")

# ================================================================== REPORT
if page == PAGES[2]:
    reports = table(C.FG_REPORTS)
    if reports.empty:
        st.info("No report yet.")
    else:
        r = reports.sort_values("generated_at").iloc[-1]
        text = str(r.report_text).split("\n", 1)
        body = f"<p>{text[1].strip()}</p>".replace("\n\n", "</p><p>") if len(text) > 1 else ""
        st.markdown(f'<div class="news"><h3>{text[0]}</h3>{body}</div>', unsafe_allow_html=True)
        writer = f"AI model ({r.llm_model})" if r.text_source == "llm" else "a fixed template (the AI model was not available)"
        st.caption(f"Written on {when(r.generated_at)} by {writer}.")

# ================================================================== AGENTS
if page == PAGES[3]:
    st.caption("Software agents check the forecast, warn about risks and write the report.")
    alerts, state = table(C.FG_ALERTS), table(C.FG_AGENT_STATE)
    st.subheader("Latest alerts")
    active = {}
    if not state.empty:
        active = json.loads(state.sort_values("saved_at").iloc[-1].state_json).get("active_alerts") or {}
    if not active:
        st.success("No alerts right now. Nothing dangerous is expected.")
    for rule_id, info in sorted(active.items(), key=lambda x: rules.RANK[x[1]["alert_level"]], reverse=True):
        level, text = info["alert_level"], info["messages"]
        with st.expander(f"{LEVEL_ICON[level]} {rules.RULES[rule_id][3]} ({level})", expanded=True):
            if info.get("peak_ts"):
                st.caption(f"Strongest around {when(info['peak_ts'])}")
            st.markdown(f"**Everyone:** {text['public']}")
            st.markdown(f"**Sensitive people:** {text['sensitive']}")
            st.markdown(f"**Outdoor workers:** {text['workers']}")
    if not alerts.empty:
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
if page == PAGES[4]:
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
        rainy = (feats.precip_mm >= 0.1).groupby(feats.index.map(local).month).mean() * 100
        st.plotly_chart(chart(px.bar(x=rainy.index, y=rainy.values, title="Share of hours with rain, by month (%)"),
                              xaxis_title="Month", yaxis_title=None), width="stretch")
        sector = feats.wind_dir.dropna().map(rules.compass).value_counts()
        order = [rules.compass(d * 22.5) for d in range(16)]
        st.plotly_chart(chart(px.bar_polar(r=sector.reindex(order, fill_value=0).values, theta=order,
                                           title="Where the wind comes from (hours)"), 420), width="stretch")

# ================================================================== EXPLAINABILITY
if page == PAGES[5]:
    st.caption("Which information the model used most to make its forecast (SHAP and LIME).")
    ex = table(C.FG_EXPLAIN)
    if ex.empty:
        st.info("Explanations appear after the training workflow runs.")
    else:
        options = sorted(ex.metric_name.unique())
        metric = st.selectbox("Choose a forecast", options, format_func=lambda x: C.METRIC_LABELS.get(x, x))
        one = ex[ex.metric_name == metric]
        one = one[one.trained_at == one.trained_at.max()]
        perm = one[one.method == "permutation"].sort_values("weight")
        if len(perm):
            st.plotly_chart(chart(px.bar(perm, x="weight", y="feature_name", orientation="h",
                                         title=f"Model in use ({perm.model_name.iloc[0]}): what it relies on"),
                                  420, xaxis_title="Error added when this input is shuffled", yaxis_title=None), width="stretch")
        trees = one[one.method == "shap"]
        if "model_name" in trees and len(trees):
            st.caption(f"SHAP and LIME below explain the {trees.model_name.iloc[0]} model of this forecast.")
        a, b = st.columns(2)
        s = one[one.method == "shap"].sort_values("weight")
        a.plotly_chart(chart(px.bar(s, x="weight", y="feature_name", orientation="h", title="SHAP: what matters most overall"),
                             480, xaxis_title="Importance", yaxis_title=None), width="stretch")
        li = one[one.method == "lime"].sort_values("weight")
        b.plotly_chart(chart(px.bar(li, x="weight", y="feature_name", orientation="h", title="LIME: one example forecast"),
                             480, xaxis_title="Pushes down  |  pushes up", yaxis_title=None), width="stretch")
        st.caption("Longer bar = stronger effect.")

# ================================================================== SYSTEM HEALTH
if page == PAGES[6]:
    mm, dl = table(C.FG_MODEL_METRICS), table(C.FG_DRIFT)
    st.subheader("How good are the models?")
    if mm.empty:
        st.info("No training runs yet.")
    else:
        st.caption("We compare each model with a simple guess: 'the same as 24 hours ago'. A positive improvement means the model is better.")
        st.caption("Rain is hard to predict here because it is very rare, so treat the rain forecast with care.")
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
