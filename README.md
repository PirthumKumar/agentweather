# AgentWeather: 24-hour weather and air quality forecasting for Karachi

**Project report** | 10Pearls SHINE internship, Cohort 10, Data Science | Pirthum Kumar | 27 December 2026

- **Live dashboard:** https://agentweather-7kwwx4degctw3yj2fuundl.streamlit.app/
- **Code:** https://github.com/PirthumKumar/agentweather

## Contents

1. Summary
2. Architecture
3. Data sources
4. Data pipeline and storage
5. Missing values (imputation)
6. Features and exploratory analysis
7. Models and results
8. The four agents
9. Automation and dashboard
10. Agent performance: alerts, drift, LLM failures
11. Why I moved from Hopsworks to MongoDB
12. Issues and fixes
13. Limitations and future work
14. How to run

## 1. Summary

AgentWeather forecasts the weather and air quality of Karachi **24 hours ahead**. It collects data every hour, trains and compares several models, and uses four software agents to make the forecast, raise alerts, write a news-style report and watch for drift.

| Requirement | How it is met |
|---|---|
| Data from OpenWeather and AQICN | Both, plus Open-Meteo for history |
| Feature pipeline, run hourly | GitHub Actions |
| Historical backfill | 2 years, 17,602 hourly rows |
| Models: statistical, classical ML, deep learning | SARIMAX, Ridge, Random Forest, LSTM |
| Baseline and metrics | Naive 24-hour baseline; RMSE, MAE, R² |
| Feature store and model registry | MongoDB Atlas (instead of Hopsworks, see section 11) |
| Agents | Forecast, Alert, Report and Drift agents in one LangGraph graph |
| LLM | Groq API, with fallback texts |
| Explainability | SHAP, LIME and permutation importance |
| Dashboard | Streamlit, 7 pages |

## 2. Architecture

~~~mermaid
flowchart LR
  A[Open-Meteo, OpenWeather, AQICN] --> B[Hourly feature pipeline]
  B --> C[(MongoDB Atlas)]
  C --> D[Daily training]
  D --> E[(Model registry)]
  C --> F[Forecast agent]
  E --> F
  F --> G[Alert agent]
  G -->|new alert or daily| H[Report agent]
  G -->|otherwise| I[Drift agent]
  H --> I
  I -->|drift| D
  C --> J[Streamlit dashboard]
~~~

| Folder | Content |
|---|---|
| agentweather/sources | API clients |
| agentweather/features | Data fusion, imputation, features |
| agentweather/pipelines | Hourly pipeline, backfill, training, agent run |
| agentweather/models, training | Models, training, explainability |
| agentweather/agents | The four agents, alert rules, LLM client, logs |
| dashboard | Streamlit app |
| notebooks | EDA notebook |
| tests | Automatic tests |
| .github/workflows | Scheduled and manual jobs |

## 3. Data sources

| Source | What it gives | History | Use |
|---|---|---|---|
| Open-Meteo | Temperature, humidity, rain, wind, UV, US AQI, PM2.5 | Yes | Main model input, for training and live |
| OpenWeather | Current weather and air pollution | Air pollution only | Backup and cross-check |
| AQICN, station A401143 (University of Karachi) | Current AQI, PM2.5, PM10 | No | Backup and cross-check |

**How the sources are combined.** Open-Meteo is used first. OpenWeather and AQICN fill a value only when Open-Meteo has none. The reason: the models are trained on 2 years of Open-Meteo data, so live data should come from the same provider. Every raw value is also kept unchanged in the raw_observations table.

**AQI definition.** The AQI target uses only Open-Meteo and AQICN, which both use the US AQI scale. The AQI derived from OpenWeather is left out: on 72 common hours its PM2.5 did not agree with Open-Meteo (correlation 0.06, median ratio 0.42).

## 4. Data pipeline and storage

**Hourly pipeline:** read stored history, fetch new data, combine sources, fill gaps, build features, then save. Each run asks Open-Meteo for the last 2 days (more if the gap is larger), so missed hours are repaired by the next run.

**Backfill:** the same code is run over the past 730 days, in pieces of 31 days. The target is the value 24 hours later.

**Storage:** MongoDB Atlas (free M0 tier). Tables: raw_observations, weather_features, forecast_ledger, model_metrics, alerts_log, weather_reports, agent_call_log, failure_log, drift_log and others. Models are saved in GridFS, and the last 3 versions are kept.

**No duplicates:** every table uses its key (for example the hour) as the MongoDB ID. Running the backfill again updates the same rows. It does not add copies.

## 5. Missing values (imputation)

1. Put the data on a strict hourly grid, so missing hours become empty rows.
2. **Gaps up to 6 hours:** time-based linear interpolation.
3. **Longer gaps:** the average of the same hour of the day, using **past data only** (no leakage from the future).
4. Anything left: forward or backward fill.

Wind direction is filled as sine and cosine, so the middle of 350° and 10° is 0°, not 180°. Rows built from filled values are **not used for training**. In the current feature table, 0 hours are marked as filled.

## 6. Features and exploratory analysis

**Features:** current values, rain flag, wind sine and cosine, hour, day, month, weekend, lags (3 and 24 hours), changes (1 and 3 hours), rolling averages (6 and 24 hours) and 24-hour standard deviation.

Main findings from notebooks/01_eda.ipynb (17,602 rows, 24 December 2024 to 27 December 2026):

| Finding | Effect on the design |
|---|---|
| AQI: median 84, range 41 to 177 | Air quality is the main risk, so it has alerts |
| Temperature repeats daily (correlation at 24 h: 0.97, UV: 0.98) | A naive baseline is strong for these, so every model is compared with it |
| AQI repeats less (0.73 at 24 h) | More room for models to help |
| Rain in only 7.1% of hours | Rain chance and rain amount are modelled separately, and rain is hard to predict |
| Wind direction is circular | Modelled as sine and cosine |
| Raw OpenWeather and AQICN weather history is very small (14 hours) | These sources cannot be fully compared yet |

## 7. Models and results

### Model choices

| Model | Family | Why |
|---|---|---|
| Naive 24h: same value as 24 hours before the forecast time | Baseline | The minimum a useful model must beat |
| SARIMAX (order 1,0,1 with daily Fourier terms) | Statistical | Daily cycle without a very slow seasonal model |
| Ridge regression | Classical ML | Fast, stable and easy to explain |
| Random Forest (150 trees) | Classical ML | Learns non-linear effects |
| LSTM (PyTorch, last 24 hours as input) | Deep learning | Learns patterns over time |

### How models are compared

- One separate model for each of 9 targets (AQI, temperature, rain amount, rain chance, humidity, UV, wind speed, wind direction sine and cosine).
- Time-based split: the last 30 days are for validation. A gap before them stops future values leaking into training.
- **Champion rule:** a new model replaces the saved one only if it has a lower RMSE on the same validation days.

### Results (validation, training run of 27 December, Karachi time)

| Target | Champion | RMSE | MAE | R² | Naive RMSE | Better than naive |
|---|---|---|---|---|---|---|
| AQI | Ridge | 19.96 | 15.30 | 0.43 | 25.24 | 21% |
| Temperature (°C) | LSTM | 1.47 | 1.12 | 0.87 | 1.53 | 4% |
| Humidity (%) | LSTM | 15.60 | 12.11 | 0.50 | 17.70 | 12% |
| Rain amount (mm/h) | LSTM | 0.016 | 0.004 | -0.10 | 0.022 | 26% |
| Rain chance | LSTM | 0.112 | 0.019 | -0.01 | 0.158 | 29% |
| UV index | Random Forest | 0.19 | 0.07 | 0.99 | 0.21 | 8% |
| Wind speed (m/s) | LSTM | 0.77 | 0.61 | 0.10 | 0.91 | 16% |
| Wind direction, sine | LSTM | 0.63 | 0.53 | 0.21 | 0.81 | 22% |
| Wind direction, cosine | LSTM | 0.43 | 0.31 | 0.48 | 0.53 | 19% |

All models for AQI and temperature:

| Model | AQI RMSE | AQI R² | Temperature RMSE | Temperature R² |
|---|---|---|---|---|
| Ridge | 19.96 | 0.43 | 1.51 | 0.86 |
| Random Forest | 20.86 | 0.38 | 1.53 | 0.86 |
| LSTM | 21.98 | 0.31 | 1.47 | 0.87 |
| SARIMAX | 22.75 | 0.26 | 4.95 | -0.46 |
| Naive 24h | 25.24 | 0.09 | 1.53 | 0.86 |

Every model for every target is listed in docs/agent_performance.md. A champion can be slightly behind another model in one table (for example humidity), because the table shows the newly fitted models, while the champion rule compares them with the saved champion.

**Honest reading:** AQI and wind gain the most from modelling. Temperature and UV gain little, because yesterday is already a good guess. Rain scores are weak: R² is below zero, so a lower RMSE than naive does not mean rain can be predicted well.

### Explainability

- **Permutation importance** for the model actually in use, for all targets.
- **SHAP and LIME** for the champion when it is a tabular model, otherwise for the Random Forest.
- Shown on the dashboard page "Why this forecast".

## 8. The four agents

All four run in one LangGraph graph with a shared state. If one agent fails, the others still run and the failure is logged.

| Agent | Job |
|---|---|
| Forecast | Loads champion models, forecasts 24 hours ahead, saves every forecast in the ledger |
| Alert | Fixed rules decide **whether** to alert. The LLM only writes the text for the public, sensitive groups and outdoor workers |
| Weather report | Runs daily at 06:00 Karachi time and after a new alert |
| Drift | Checks data drift and model drift, alerts the team, starts extra training |

### Alert rules

| Alert | Advisory | Warning | Danger |
|---|---|---|---|
| Air quality (AQI) | 101 | 151 | 201 |
| Heat, feels like (°C) | 35 | 41 | 54 |
| Cold (°C, at or below) | 5 | 0 | -10 |
| Rain (mm/h) | 2.5 | 7.6 | 20 |
| Rain chance | 60% | | |
| Humidity, high | 90% | | |
| Humidity, low (at or below) | 20% | 10% | |
| UV index | 6 | 8 | 11 |
| Wind (m/s) | 10.8 | 17.2 | 24.5 |

**LLM safety:** the LLM is never needed for an alert to appear. If it fails, a fixed text is used. A model that returns "not found" makes the code ask Groq for another available model.

## 9. Automation and dashboard

| Workflow | When | What it does |
|---|---|---|
| hourly-ingestion-and-agents | Every hour | Feature pipeline, then the agents |
| training | Daily at 01:30 Karachi time, and on drift | Trains, compares, promotes |
| tests | Every push | Runs the automatic tests (46 test functions) |
| backfill, eda, agent report, mongodb check | Manual | Maintenance and reports |

GitHub's own schedule often ran late or skipped hours. I added a free external timer (cron-job.org) that starts the hourly workflow at minute 17. Its GitHub token expires on **25 March 2027** and must then be renewed. Secrets are stored in GitHub and Streamlit secrets, not in the code.

**Dashboard pages:** Home, Next 24 hours, Weather report, Alerts and agents, Past data, Why this forecast, System health.

## 10. Agent performance

Numbers below were computed from the system's own logs on 27 December 2026 (full tables: docs/agent_performance.md). The logs cover only a few days, so these are **early results**. To refresh them, run the "agent report (manual)" workflow.

### 10.1 Live forecast accuracy

62 live forecasts per target whose hour has already passed:

| Target | Model RMSE | Naive RMSE | Result |
|---|---|---|---|
| AQI | 6.12 | 7.25 | Better |
| UV | 0.16 | 0.17 | Slightly better |
| Wind speed | 1.03 | 1.14 | Better |
| Temperature | 2.61 | 1.91 | Worse |
| Humidity | 13.43 | 7.58 | Worse |
| Wind direction (sine / cosine) | 0.83 / 0.35 | 0.54 / 0.23 | Worse |

There was no rain in these hours, so rain cannot be judged. Live results for temperature, humidity and wind direction are weaker than the validation results. This needs watching with more data.

### 10.2 Alert quality

| Rule | Hours warned | Hours it happened | Correct | Precision | Recall |
|---|---|---|---|---|---|
| Air quality | 3 | 0 | 0 | 0% | cannot be measured |
| Very dry air | 0 | 7 | 0 | cannot be measured | 0% |

- **False alarms:** all 3 air quality warnings that could be checked were false (actual AQI stayed below 101).
- **Missed hazard:** 7 hours of very dry air were not warned, which matches the weak live humidity forecast.
- The sample is very small, so it shows where to look, not a final score.
- Texts for new alerts: 1 written by the LLM, 1 by the fixed template.
- Reports: 4 written (3 by the LLM, 1 by the template).

### 10.3 Drift detection

- **Data drift:** compares the last 7 days with training data of the same season, using PSI. The limit is the value that 95% of normal weeks stay below, and at least 0.25.
- **Model drift:** recent forecast error divided by validation error. Limit 1.5.
- **Action:** logs the event, opens a GitHub issue "Drift alert: AgentWeather" (at most one comment a day), and can start training (at most once in 24 hours).

| Variable | Data drift flagged | Model drift flagged |
|---|---|---|
| AQI | 49 of 66 checks | 0 of 62 |
| Temperature | 49 of 66 | 23 of 62 |
| Humidity | 49 of 66 | 0 of 62 |
| UV | 49 of 66 | 0 of 62 |
| Wind speed | 49 of 66 | 19 of 62 |
| Rain amount | 0 of 66 | 0 of 62 |

**What I learned:** most data drift flags were false. The first version compared one week with a whole period using a fixed limit of 0.25, so it flagged almost every run. After the change to a same-season limit on 27 December, a checked run showed 1 drift event instead of 6 or 7. The table above includes the old runs. The first alerts were only written to the log, because no alert channel was set; GitHub issues are now used.

### 10.4 LLM call failures

| Result | Count |
|---|---|
| Total calls | 10 |
| Successful | 6 |
| Failed (HTTP 404, model not found) | 4 |

- **Cause:** Groq retired two Llama models (llama-3.1-8b-instant and llama-3.3-70b-versatile).
- **Fix:** the default is now openai/gpt-oss-20b, with openai/gpt-oss-120b as fallback.
- **Effect:** every failure was logged and handled by the next model or a template.
- **Speed:** median 365 ms, 95th percentile 440 ms.
- **Note:** during the fallback search one alert text was written by allam-2-7b, a model I did not choose. Limiting the search to a fixed list is a possible improvement.

## 11. Why I moved from Hopsworks to MongoDB

The project first used **Hopsworks**, as my supervisor recommended. Hopsworks then emailed that the free monthly budget of 10 US dollars was used up and compute was **frozen** until the next cycle or a paid upgrade. After that, training failed again and again.

My supervisor agreed that I could switch to a good alternative, and I chose **MongoDB Atlas**:

| Need | Hopsworks | Replacement |
|---|---|---|
| Feature store | Feature groups | MongoDB collections with a unique key |
| Model registry | Model registry | GridFS plus a model_registry collection |
| Cost | Monthly compute budget | Free M0 tier, 512 MB |

MongoDB is a database, not a full feature store: it has no built-in feature views or point-in-time joins. This project does not need them, because every row already holds its features and target. The Hopsworks code is still in the project as an optional backend.

## 12. Issues and fixes

| Issue | Cause | Fix |
|---|---|---|
| Training failed repeatedly | Hopsworks frozen | Moved to MongoDB Atlas |
| Hours missing | GitHub schedule delayed or skipped runs | External hourly timer, and each run repairs gaps |
| AQICN gave no data | Old station stopped reporting, invalid token | New token, station A401143 |
| OpenWeather failed | Key problem | New API key |
| LLM calls returned 404 | Models retired | New models and automatic fallback |
| Older OpenWeather and AQICN values disappeared | Each run overwrote the same hour | Stored values are kept when new ones are empty, with tests |
| OpenWeather air history timed out | Slow API, cause not known | Smaller pieces and a manual restore option; only 72 hours restored so far |
| Drift flagged almost every run | Fixed limit too strict | Same-season learned limit |
| Old alerts stayed on the dashboard | All alerts were listed | Only active alerts are shown |
| Explanations did not match the model in use | Only Random Forest was explained | Permutation importance for every champion |
| Daily reports had the wrong trigger label | Label set in the routing step was not kept | Label is now set in the report step |

## 13. Limitations and future work

- Rain forecasts are weak, because rain is rare. A rain classifier with class weights could help.
- Models depend mostly on Open-Meteo, which is model-based data, not station measurements. So accuracy is measured against it.
- OpenWeather and AQICN history is still too small to compare the sources.
- Agent performance covers only a few days. It should be measured again after some weeks.
- Humidity and wind direction need better live accuracy.

## 14. How to run

~~~bash
pip install -r requirements-pipeline.txt
cp .env_example .env          # then add your own keys
python -m agentweather.pipelines.backfill --days 730
python -m agentweather.pipelines.training_pipeline
python -m agentweather.pipelines.feature_pipeline
python -m agentweather.pipelines.agent_run
streamlit run dashboard/app.py
pytest -q
~~~

Secrets needed: MONGODB_URI, OPENWEATHER_API_KEY, AQICN_TOKEN, GROQ_API_KEY. Never commit the .env file.

**Extra work beyond the requirements:** Open-Meteo as a third source, external hourly timer, automatic tests, data quality and source comparison checks, System health page, permutation importance, automatic LLM model search, air history restore, and the agent performance report script.
