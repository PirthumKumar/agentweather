## AgentWeather: weather and air quality forecast for Karachi

Dashboard: https://agentweather-7kwwx4degctw3yj2fuundl.streamlit.app/

This README is a short overview of my project. The full details are in my project report.

### What the project does

My project predicts the weather and air quality of Karachi 24 hours ahead. It collects new data every hour, trains a few models every day and keeps the best one. Four agents then make the forecast, give warnings, write a short weather report and watch for drift. The warnings and the report cover all of the next 24 hours. The results are shown on a Streamlit dashboard.

![Dashboard home page](docs/dashboard-1-home.jpg)

### Architecture

~~~mermaid
flowchart TD
  API["Weather and pollution APIs<br/>OpenWeather, AQICN, Open-Meteo"] -->|raw data| FG["1. Feature generation<br/>hourly pipeline"]
  FG -->|features| DB[("Feature store and model registry<br/>MongoDB Atlas")]
  DB -->|features, targets| TR["2. Model training<br/>daily"]
  TR -->|models| DB
  subgraph AG["3. Agentic reasoning layer"]
    FA["Forecast Agent"] -->|forecast| AA["Alert Agent"]
    AA -->|forecast, alerts| RA["Weather Report Agent"]
    DA["Drift Agent"]
  end
  DB -->|features, models| FA
  FA -->|forecasts| DB
  AA -->|alerts| DB
  RA -->|report| DB
  DB -->|features, forecast errors| DA
  DA -.->|retrain trigger| TR
  DB -->|forecasts, alerts, report| WEB["4. Web app<br/>Streamlit dashboard"]
~~~

Solid arrows show data and the dotted arrow is the retrain trigger. The dashboard reads the saved results from MongoDB, not directly from the agents. The report agent runs once a day or when there is a new alert.

### Main parts

- Data: Open-Meteo, OpenWeather and AQICN
- Storage: MongoDB Atlas, used as both the feature store and the model registry
- Models: SARIMAX, Ridge, Random Forest and LSTM, compared with a simple 24-hour baseline
- Explanations: SHAP, LIME and permutation importance
- Agents: forecast, alert, weather report and drift, built with LangGraph
- Automation: GitHub Actions, with cron-job.org for the hourly run
- Dashboard: Streamlit

I first used Hopsworks. Its free monthly budget ran out and compute was frozen, so I moved to MongoDB Atlas.

### Where things are

- agentweather: the code (data sources, features, models, agents, pipelines)
- dashboard/app.py: the dashboard
- notebooks/01_eda.ipynb: data analysis
- docs/agent_performance.md: agent results
- tests: automatic tests
- .github/workflows: scheduled jobs

### How to run it

~~~bash
pip install -r requirements-pipeline.txt
cp .env_example .env
python -m agentweather.pipelines.backfill --days 730
python -m agentweather.pipelines.training_pipeline
python -m agentweather.pipelines.feature_pipeline
python -m agentweather.pipelines.agent_run
streamlit run dashboard/app.py
pytest -q
~~~

Put your own keys in the .env file first: MONGODB_URI, OPENWEATHER_API_KEY, AQICN_TOKEN and GROQ_API_KEY. Do not commit this file.
