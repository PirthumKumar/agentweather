### AgentWeather: weather and air quality forecast for Karachi

This is my project for the 10Pearls SHINE internship (Cohort 10, Data Science).
Pirthum Kumar, December 2026

Dashboard: https://agentweather-7kwwx4degctw3yj2fuundl.streamlit.app/

### What the project does

My project predicts the weather and air quality of Karachi 24 hours ahead. It collects new data every hour, trains a few different models and keeps the best one. After that, four agents work on the forecast: one makes it, one gives warnings, one writes a short weather report and one checks if the data or the model has changed too much.

The flow is simple:

1. Get data from the APIs
2. Clean it, make features and save them in MongoDB
3. Train the models once a day
4. Run the agents every hour
5. Show everything on a Streamlit dashboard

The code is in the agentweather folder, the dashboard is in dashboard/app.py, my data analysis is in notebooks/01_eda.ipynb and the scheduled jobs are in .github/workflows.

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

### How well the agents worked

I took these numbers from my own logs on 27 December. The system has only been running for a few days, so they are early results.

Live forecasts (62 hours): my models were better than the baseline for air quality (6.12 against 7.25), UV (0.16 against 0.17) and wind speed (1.03 against 1.14). They were worse for temperature (2.61 against 1.91), humidity (13.43 against 7.58) and wind direction. It did not rain in these hours, so I could not check rain.

Alert quality: this is not good yet. The 3 air quality warnings that I could check were all false, because the real AQI stayed below 101. There were also 7 hours of very dry air which got no warning. It is a very small sample, but it shows that humidity needs work. Of the two new alert messages, one was written by the AI and one by the ready text.

Drift detection: at first it flagged drift in almost every run (49 of 66 checks for temperature), which was mostly false. I was comparing one week with a long period using a fixed limit. I changed it to compare with the same season, and after that a run showed only 1 drift event instead of 6 or 7. Model drift was found for temperature (23 of 62 checks) and wind speed (19 of 62).

AI call failures: there were 10 calls, 6 worked and 4 failed with error 404. The reason was that Groq had removed the two Llama models I was using. I changed to openai/gpt-oss-20b with openai/gpt-oss-120b as a backup. All failures were saved in the log and the system kept working. A normal call takes less than half a second. One time the automatic search picked another model (allam-2-7b), so I should limit that list later.

### Why I left Hopsworks

At the start I used Hopsworks, because my supervisor suggested it. Then I got an email that my free monthly budget of 10 dollars was finished and compute was frozen. After that my training failed again and again.

My supervisor agreed that I can use another good option, so I moved to MongoDB Atlas. The features are now saved in MongoDB collections and the models in GridFS. It is free up to 512 MB. It does not have all the feature store tools of Hopsworks, but my project does not need them. The old Hopsworks code is still there as an option.

### Other problems I faced

- AQICN stopped giving data because the old station was not working and my token was wrong. I made a new token and changed the station.
- The OpenWeather key was not working, so I replaced it.
- Every hourly run was deleting the older OpenWeather and AQICN values. I fixed it so the saved values are kept, and added tests for it.
- The OpenWeather air history often timed out. I still do not know why. I could restore only 72 hours.
- Old alerts stayed on the dashboard. Now only active alerts are shown.
- Only the Random Forest was explained, even when another model was in use. Now the model in use is explained too.
- Daily reports were saved with the wrong label, which I corrected.

### What I want to improve

Rain prediction needs the most work, maybe with a separate classifier. Humidity and wind direction should be better on live data. Open-Meteo values come from a weather model and not from a real station, so I would like to use more station data. I also want to check the agent results again after a few weeks.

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
