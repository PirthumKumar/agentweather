## AgentWeather: weather and air quality forecast for Karachi

Dashboard: https://agentweather-7kwwx4degctw3yj2fuundl.streamlit.app/

GitHub repo: https://github.com/PirthumKumar/agentweather

### What the project does

My project predicts the weather and air quality of Karachi 24 hours ahead. It collects new data every hour, trains a few different models and keeps the best one. After that, four agents work on the forecast: one makes it, one gives warnings, one writes a short weather report and one checks if the data or the model has changed too much.

The flow is simple:

1. Get data from the APIs
2. Clean it, make features and save them in MongoDB
3. Train the models once a day
4. Run the agents every hour
5. Show everything on a Streamlit dashboard

The code is in the agentweather folder, the dashboard is in dashboard/app.py, my data analysis is in notebooks/01_eda.ipynb and the scheduled jobs are in .github/workflows.

### How the system fits together

```mermaid
flowchart LR
    A[Open-Meteo, OpenWeather, AQICN] --> B[Hourly pipeline: clean and build features]
    B --> C[(MongoDB Atlas)]
    C --> D[Daily training: keep the best model]
    D --> C
    C --> E[Four agents: forecast, alert, report, drift]
    E --> C
    C --> F[Streamlit dashboard]
```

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

### What I used

- Python for all the code
- pandas and NumPy to work with the data
- scikit-learn for Ridge and Random Forest, statsmodels for SARIMAX and PyTorch for the LSTM
- SHAP and LIME to explain the predictions
- MongoDB Atlas to store the data and the models
- LangGraph to connect the four agents
- Groq for the AI model that writes the messages
- GitHub Actions and cron-job.org to run things automatically
- Streamlit and Plotly for the dashboard
- Git and GitHub for the code, and pytest for testing

### Data sources

I use three sources.

Open-Meteo is my main source, because it is free and also gives old data. I needed 2 years of history for training, and the free plans of the other two could not give me that.

OpenWeather gives the current weather and air pollution. AQICN gives the current air quality from the University of Karachi station (A401143). I use these two as a backup when Open-Meteo has no value, and I save all their raw values so I can compare them later.

For air quality I only use Open-Meteo and AQICN, because both use the US AQI scale. I left out the AQI from OpenWeather. When I compared 72 hours of its PM2.5 with Open-Meteo, they did not match (correlation only 0.06).

### Pipeline and storage

Every hour the pipeline reads the old data, fetches new data, fills the gaps, builds the features and saves them. It always asks for the last 2 days, so if one run is missed, the next run repairs it.

For the history I ran a backfill for 730 days, which gave me 17,602 hourly rows. Everything is stored in MongoDB Atlas (free tier). Each row has its own ID, so running the backfill again updates the rows and does not make copies.

### Missing values

First I make sure there is one row for every hour. Small gaps (up to 6 hours) are filled by linear interpolation. For longer gaps I use the average of the same hour of the day, only from the past, so no future data goes into training. If something is still empty, I take the nearest value.

Wind direction is filled using sine and cosine, because 350 and 10 degrees are close to each other and a normal average would give the opposite direction. Rows with filled values are not used for training.

### Exploratory data analysis (EDA)

EDA means studying the data before building models, to see what it looks like and what can be predicted. My full analysis is in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb). The numbers and charts below are from the run on 27 December: 17,602 hourly rows from 24 December 2024 to 27 December 2026.

**Data quality.** Open-Meteo has a value for almost every hour. OpenWeather and AQICN weather values were saved for only 14 hours, and OpenWeather air pollution for 72 hours. In those 72 hours the PM2.5 of OpenWeather did not agree with Open-Meteo (correlation 0.06), so I do not mix them. No hour in this history needed filling.

| Value | Average | Middle | Lowest | Highest |
|---|---|---|---|---|
| AQI | 89.3 | 84 | 41 | 177 |
| Temperature (°C) | 26.6 | 27.5 | 8.4 | 41.2 |
| Humidity (%) | 64.5 | 69 | 5 | 100 |
| Rain (mm/h) | 0.03 | 0 | 0 | 16.5 |
| UV index | 1.6 | 0 | 0 | 11.8 |
| Wind speed (m/s) | 3.0 | 2.9 | 0.05 | 7.4 |

#### How the values are spread

![Histograms of the six values](docs/eda-1-distributions.jpg)

Each chart shows how often each value happens. AQI is mostly between 60 and 100, with a long tail of bad hours. High humidity is common. Rain and UV are zero most of the time (UV is zero at night).

#### Rain

![Rain by hour and rain amount](docs/eda-2-rain.jpg)

Only 7% of hours have rain, and most of that rain is light. It is most likely around 06:00 UTC, which is 11:00 in Karachi. This is why I predict the chance of rain and the amount separately.

#### Daily pattern

![Average value for each hour of the day](docs/eda-3-hour-of-day.jpg)

The line is the average for each hour and the vertical bars show how much it varies. The hours are in UTC, so add 5 for Karachi. Temperature is highest and humidity lowest in the early afternoon, UV peaks around noon and wind in the afternoon. AQI is almost flat, with a small rise in the evening.

#### Trend and daily season (STL)

STL splits a series into a long-term trend, a repeating daily pattern (season) and what is left over.

![STL decomposition of temperature](docs/eda-4-stl-temperature.jpg)

For temperature the daily pattern is very strong (score 0.94 out of 1), and the trend shows summer and winter.

![STL decomposition of AQI](docs/eda-5-stl-aqi.jpg)

For AQI the daily pattern is weak (0.10). This makes air quality harder to guess from the clock alone.

#### Similarity with earlier hours

| Value | 1 hour before | 24 hours before | 1 week before |
|---|---|---|---|
| AQI | 0.99 | 0.73 | 0.30 |
| Temperature | 0.98 | 0.97 | 0.90 |
| Humidity | 0.98 | 0.84 | 0.61 |
| Rain | 0.46 | 0.06 | 0.01 |
| UV | 0.93 | 0.98 | 0.96 |
| Wind speed | 0.94 | 0.69 | 0.44 |

A number near 1 means the value is very similar to that earlier time. This is why "same as 24 hours ago" is my baseline. I also ran the ADF stationarity test: every value passed except temperature (p = 0.084).

#### Which values move together

![Correlation between the values](docs/eda-6-correlation.jpg)

Red means two values rise together and blue means one rises while the other falls. AQI is lower when wind, temperature or humidity is higher. None of these links is very strong (the largest is 0.49).

#### Wind direction

![Wind direction frequency](docs/eda-7-wind-direction.jpg)

The wind mostly comes from the west and south-west. Because 359° and 1° are almost the same direction, the models use the sine and cosine of the angle.

### Features and what I found in the data

My features are the current values, hour, day and month, values from 3 and 24 hours ago, how fast the value is changing, and rolling averages.

From the analysis I learned these things:

- Temperature and UV repeat almost the same every day, so just copying yesterday is already a good guess.
- Air quality changes more, so there models can really help. The middle value of AQI is 84 and it goes up to 177.
- It rains in only 7% of the hours. This is why rain is very hard to predict.
- Only a few hours of weather data from OpenWeather and AQICN are saved so far, so I could not compare them properly.

### Models

I compared four models with a simple baseline. The baseline just says that tomorrow at this time will be the same as today.

- SARIMAX, a statistical model
- Ridge regression
- Random Forest
- LSTM, a deep learning model made with PyTorch

There is a separate model for each target. The last 30 days are used for testing, with a small gap before them so the model cannot see the future. A new model replaces the old one only if its error (RMSE) is lower.

These are the best models from my training on 27 December:

| Target | Best model | RMSE | MAE | R² | Baseline RMSE |
|---|---|---|---|---|---|
| AQI | Ridge | 19.96 | 15.30 | 0.43 | 25.24 |
| Temperature | LSTM | 1.47 | 1.12 | 0.87 | 1.53 |
| Humidity | LSTM | 15.60 | 12.11 | 0.50 | 17.70 |
| Rain amount | LSTM | 0.016 | 0.004 | -0.10 | 0.022 |
| Rain chance | LSTM | 0.112 | 0.019 | -0.01 | 0.158 |
| UV | Random Forest | 0.19 | 0.07 | 0.99 | 0.21 |
| Wind speed | LSTM | 0.77 | 0.61 | 0.10 | 0.91 |
| Wind direction (sine) | LSTM | 0.63 | 0.53 | 0.21 | 0.81 |
| Wind direction (cosine) | LSTM | 0.43 | 0.31 | 0.48 | 0.53 |

The biggest improvement is in air quality and wind. Temperature is only a little better than the baseline. Rain is still weak: the error looks small only because most hours have no rain, and R² is below zero. The results of all models are in docs/agent_performance.md.

To explain the predictions I used permutation importance, SHAP and LIME. You can see them on the dashboard page called Why this forecast.

### The agents

I built the four agents with LangGraph. If one of them fails, the others still run.

- Forecast agent: loads the best models and predicts the next 24 hours.
- Alert agent: checks fixed rules, for example AQI above 100, feels like temperature of 35 or more, or UV of 6 or more. The rules decide if there is an alert. The AI model (from Groq) only writes the message for the public, sensitive people and outdoor workers. If the AI fails, a ready text is used.
- Report agent: writes a short weather report every morning at 6 and also when there is a new alert.
- Drift agent: checks if new data looks different from the training data, or if the errors are growing. If yes, it opens a GitHub issue and can start a new training, but not more than once a day.

### Automation and dashboard

GitHub Actions runs the pipeline every hour, the training every night and the tests on every push.

I had one problem here: GitHub often started the hourly job late or skipped it. So I added a free timer from cron-job.org which starts it at minute 17 of every hour. The GitHub token used by this timer expires on 25 March 2027. All API keys are kept in GitHub and Streamlit secrets.

The dashboard has 7 pages: Home, Next 24 hours, Weather report, Alerts and agents, Past data, Why this forecast and System health.

### The dashboard, page by page

The menu on the left opens the pages. All times are Karachi time. The **Refresh data** button reloads the data, and a warning appears if the data is more than 3 hours old. The screenshots were taken on 27 December, so the live values will be different.

#### 1. Home

![1. Home page](docs/dashboard-1-home.jpg)

- **Right now:** latest AQI, temperature (with "feels like"), rain, humidity, UV and wind.
- **The next 24 hours in short:** health advice for the worst AQI, then the highest AQI, warmest and coolest time, chance of rain, highest UV and strongest wind.
- **Every 3 hours** (lower on the page): one card for every third hour. The card colour shows the air quality.

#### 2. Next 24 hours

![2. Next 24 hours page](docs/dashboard-2-next-24-hours.jpg)

A chart for the value you choose. The grey line is what already happened and the blue line is the forecast. Below it is an hour-by-hour table and a box that explains the AQI colours (0-50 good, 51-100 moderate, 101-150 unhealthy for sensitive groups, 151-200 unhealthy, 201-300 very unhealthy, above 300 hazardous).

#### 3. Weather report

![3. Weather report page](docs/dashboard-3-weather-report.jpg)

The newest short report written by the report agent. It describes the forecast about 24 hours ahead. Under it you can see when it was written and whether the AI model or the ready text wrote it.

#### 4. Alerts and agents

![4. Alerts and agents page](docs/dashboard-4-alerts-agents.jpg)

- **Latest alerts:** only active alerts, with a message for everyone, for sensitive people and for outdoor workers. **Alert history** keeps the old ones.
- **What the agents did:** a log of each agent's recent actions.
- **AI model calls** and **Failed calls:** number of calls, success rate, answer time, and how each failure was handled.

#### 5. Past data

![5. Past data page](docs/dashboard-5-past-data.jpg)

Choose a value to see its daily average over two years, its average for each hour of the day and how often each value happens. **More analysis** adds similarity with earlier hours, correlation, filled values, summary numbers, rain by month and a wind direction chart.

#### 6. Why this forecast

![6. Why this forecast page](docs/dashboard-6-why-this-forecast.jpg)

- **Model in use:** permutation importance. It mixes up one input at a time and measures how much the error grows. A longer bar means the model needs that input more.
- **SHAP:** which inputs matter most over many forecasts.
- **LIME:** what pushed one example forecast up or down.

SHAP and LIME explain the model in use when it is Ridge or Random Forest. Otherwise they explain the Random Forest.

#### 7. System health

![7. System health page](docs/dashboard-7-system-health.jpg)

- **How good are the models?** the model in use for each value, its error (RMSE, lower is better) and how much better it is than the simple guess.
- **Has the data changed?** a warning when new data or errors are different from what the model learned (drift), with scores and history.

### How well the agents worked

I took these numbers from my own logs on 27 December. The system has only been running for a few days, so they are early results.

Live forecasts (62 hours): my models were better than the baseline for air quality (6.12 against 7.25), UV (0.16 against 0.17) and wind speed (1.03 against 1.14). They were worse for temperature (2.61 against 1.91), humidity (13.43 against 7.58) and wind direction. It did not rain in these hours, so I could not check rain.

Alert quality: this is not good yet. The 3 air quality warnings that I could check were all false, because the real AQI stayed below 101. There were also 7 hours of very dry air which got no warning. It is a very small sample, but it shows that humidity needs work. Of the two new alert messages, one was written by the AI and one by the ready text.

Drift detection: at first it flagged drift in almost every run (49 of 66 checks for temperature), which was mostly false. I was comparing one week with a long period using a fixed limit. I changed it to compare with the same season, and after that a run showed only 1 drift event instead of 6 or 7. Model drift was found for temperature (23 of 62 checks) and wind speed (19 of 62).

AI call failures: there were 10 calls, 6 worked and 4 failed with error 404. The reason was that Groq had removed the two Llama models I was using. I changed to openai/gpt-oss-20b with openai/gpt-oss-120b as a backup. All failures were saved in the log and the system kept working. A normal call takes less than half a second. One time the automatic search picked another model (allam-2-7b), so I should limit that list later.

### Why I changed from Hopsworks to MongoDB

At the start my project used Hopsworks, because my supervisor suggested it. Hopsworks was used for two things: the feature store (my data) and the model registry (my trained models).

The problem started with the free plan. It has a monthly budget of 10 dollars. I got an email from Hopsworks saying that the budget was used up and compute was frozen until the next cycle, unless I paid for an upgrade. After this my training failed again and again. An hourly project like mine cannot stop and wait for next month, because every missed day means old models and missing data.

I talked about this and my supervisor agreed that I can use another good option. I moved to MongoDB Atlas for these reasons:

- The free tier has no monthly compute budget that can freeze my project. The limit is 512 MB of storage.
- It can keep both my data and my model files, so I do not need a second service.
- It is easy to connect from GitHub Actions and Streamlit with one connection string.

What I changed during the move:

1. I created a free cluster and a database called agentweather.
2. I added new code for MongoDB in storage.py and registry.py. The rest of the project did not need big changes, because it already reads and writes through these two files.
3. Each table that was a Hopsworks feature group is now a MongoDB collection. Every row has a unique key, so the same hour is never saved twice.
4. The models are saved in GridFS. Only the last 3 versions of each are kept, to save space.
5. I added the connection string as a secret (MONGODB_URI) in GitHub and Streamlit.
6. I ran the backfill again to load the 2 years of history, then trained the models and ran the data analysis again on the new data.

MongoDB is a normal database and not a real feature store. It does not give feature views or point-in-time joins. My project does not need them, because each row already has its features and its target together. The Hopsworks code is still in the project as an option.

### Problems I faced and how I solved them

Hours were missing from my data. GitHub's schedule is not exact, and it often started my hourly job late or skipped it. I connected a free timer from cron-job.org which starts the job every hour. My first test of the timer gave 401 Unauthorized, because the authorization with my GitHub token was not set correctly. After fixing that it worked. I also made every run look back 2 days, so a missed hour gets filled later.

AQICN stopped giving data. The station I was using had stopped reporting and my token was not valid. I made a new token and changed to the University of Karachi station.

OpenWeather did not work because of a key problem. I replaced the API key.

The AI messages failed with error 404. Groq had removed the two Llama models I was using. I changed to newer models and added a backup, so if one model is removed the code tries another.

Some data was being deleted without any error. OpenWeather and AQICN only give the current hour. When a later run saved the same hour again, their old values were replaced with empty ones. I changed the code to keep the saved values and added tests. The values that were already lost could not all be brought back.

The OpenWeather air history kept timing out. I tried smaller parts and longer waiting time, and added a button to restore only this data. I got 72 hours back. I still do not know why the older dates fail.

The drift agent gave too many alerts. It compared one week with a long period using one fixed limit, so almost every run looked like drift. Now it compares with the same season and learns a limit from normal weeks.

The drift agent only wrote its alert in a log, so nobody would see it. Now it opens a GitHub issue.

The dashboard was hard to understand and showed old alerts. I made new pages with a menu, added the forecast for the next 24 hours with dates, and now only active alerts are shown.

Only the Random Forest was explained, even when another model was making the forecast. Now the model in use is explained too.

Daily reports were saved with the wrong label. I corrected it.

### What I want to improve

Rain prediction needs the most work, maybe with a separate classifier. Humidity and wind direction should be better on live data. Open-Meteo values come from a weather model and not from a real station, so I would like to use more station data. I also want to check the agent results again after a few weeks.

### Project structure

| Folder or file | What is inside |
|---|---|
| agentweather/sources | Code that calls the weather and air-quality APIs |
| agentweather/features | Cleaning, combining sources and building features |
| agentweather/models, agentweather/training | The four models, training and explanations |
| agentweather/agents | The four agents and the alert rules |
| agentweather/pipelines | Backfill, hourly, training and agent runs |
| dashboard/app.py | The Streamlit dashboard |
| notebooks/01_eda.ipynb | Data analysis |
| scripts | Setup checks and the agent performance report |
| tests | pytest tests |
| .github/workflows | Scheduled and manual jobs |
| docs | Agent results and screenshots |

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
