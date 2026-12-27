# Agent performance (generated from the logs)

Created 2026-12-27 10:14 UTC by scripts/agent_report.py.

## Data

| feature rows | from | to | hours with imputed values |
|---|---|---|---|
| 17602 | 2024-12-24 00:00:00 | 2026-12-27 09:00:00 | 0 |

## Raw source coverage (hours with a value)

| column | hours |
|---|---|
| ow_temp | 14 |
| ow_humidity | 14 |
| ow_wind_speed | 14 |
| ow_wind_dir | 14 |
| ow_precip | 14 |
| ow_pm25 | 72 |
| ow_pm10 | 72 |
| ow_aqi | 72 |
| aq_aqi | 14 |
| aq_pm25 | 14 |
| aq_pm10 | 14 |
| om_temp | 17600 |
| om_humidity | 17600 |
| om_precip | 17600 |
| om_wind_speed | 17600 |
| om_wind_dir | 17600 |
| om_aqi | 17602 |
| om_pm25 | 17602 |
| om_uv | 17602 |

## Validation results of every model (latest training run)

| metric_name | model_name | rmse | mae | r2 | skill_vs_naive | is_champion |
|---|---|---|---|---|---|---|
| aqi | ridge | 19.959 | 15.301 | 0.429 | 0.209 | True |
| aqi | random_forest | 20.864 | 16.194 | 0.376 | 0.173 | False |
| aqi | lstm | 21.981 | 17.024 | 0.308 | 0.129 | False |
| aqi | sarimax | 22.754 | 17.078 | 0.258 | 0.099 | False |
| aqi | naive_24h | 25.243 | 18.483 | 0.087 | 0.000 | False |
| humidity | random_forest | 15.571 | 12.080 | 0.506 | 0.120 | False |
| humidity | lstm | 15.604 | 12.113 | 0.504 | 0.118 | True |
| humidity | ridge | 15.932 | 12.321 | 0.483 | 0.100 | False |
| humidity | sarimax | 17.453 | 14.483 | 0.379 | 0.014 | False |
| humidity | naive_24h | 17.699 | 11.767 | 0.362 | 0.000 | False |
| precip_mm | sarimax | 0.016 | 0.004 | -0.080 | 0.269 | False |
| precip_mm | lstm | 0.016 | 0.004 | -0.096 | 0.264 | True |
| precip_mm | naive_24h | 0.022 | 0.003 | -1.022 | 0.000 | False |
| precip_mm | ridge | 0.031 | 0.016 | -2.987 | -0.404 | False |
| precip_mm | random_forest | 0.034 | 0.011 | -3.594 | -0.507 | False |
| rain | lstm | 0.112 | 0.019 | -0.013 | 0.293 | True |
| rain | sarimax | 0.112 | 0.025 | -0.022 | 0.289 | False |
| rain | ridge | 0.116 | 0.024 | -0.092 | 0.266 | False |
| rain | random_forest | 0.117 | 0.028 | -0.105 | 0.261 | False |
| rain | naive_24h | 0.158 | 0.025 | -1.025 | 0.000 | False |
| temp | lstm | 1.474 | 1.117 | 0.870 | 0.039 | True |
| temp | ridge | 1.513 | 1.124 | 0.863 | 0.014 | False |
| temp | random_forest | 1.530 | 1.126 | 0.860 | 0.003 | False |
| temp | naive_24h | 1.534 | 1.140 | 0.859 | 0.000 | False |
| temp | sarimax | 4.946 | 4.389 | -0.463 | -2.224 | False |
| uv | random_forest | 0.190 | 0.071 | 0.986 | 0.082 | True |
| uv | lstm | 0.207 | 0.106 | 0.984 | 0.000 | False |
| uv | naive_24h | 0.207 | 0.079 | 0.984 | 0.000 | False |
| uv | ridge | 0.210 | 0.108 | 0.983 | -0.019 | False |
| uv | sarimax | 0.771 | 0.574 | 0.776 | -2.733 | False |
| wind_dir_cos | random_forest | 0.420 | 0.314 | 0.489 | 0.203 | False |
| wind_dir_cos | lstm | 0.426 | 0.310 | 0.475 | 0.193 | True |
| wind_dir_cos | ridge | 0.437 | 0.327 | 0.449 | 0.173 | False |
| wind_dir_cos | sarimax | 0.502 | 0.416 | 0.271 | 0.049 | False |
| wind_dir_cos | naive_24h | 0.528 | 0.365 | 0.194 | 0.000 | False |
| wind_dir_sin | lstm | 0.628 | 0.534 | 0.205 | 0.223 | True |
| wind_dir_sin | random_forest | 0.646 | 0.529 | 0.160 | 0.201 | False |
| wind_dir_sin | ridge | 0.671 | 0.540 | 0.094 | 0.171 | False |
| wind_dir_sin | sarimax | 0.768 | 0.628 | -0.187 | 0.051 | False |
| wind_dir_sin | naive_24h | 0.809 | 0.571 | -0.317 | 0.000 | False |
| wind_speed | ridge | 0.759 | 0.588 | 0.114 | 0.166 | False |
| wind_speed | random_forest | 0.764 | 0.583 | 0.101 | 0.160 | False |
| wind_speed | lstm | 0.765 | 0.607 | 0.101 | 0.160 | True |
| wind_speed | sarimax | 0.867 | 0.685 | -0.156 | 0.048 | False |
| wind_speed | naive_24h | 0.910 | 0.715 | -0.274 | 0.000 | False |

## Training runs

| runs | first | last |
|---|---|---|
| 7 | 2026-12-24 19:27:42.269000 | 2026-12-26 23:53:34.964000 |

## Live forecast accuracy

| metric | forecasts | MAE | RMSE | naive RMSE |
|---|---|---|---|---|
| aqi | 62 | 5.084 | 6.121 | 7.246 |
| humidity | 62 | 11.765 | 13.427 | 7.581 |
| precip_mm | 62 | 0.003 | 0.005 | 0.000 |
| rain | 62 | 0.018 | 0.027 | 0.000 |
| temp | 62 | 2.156 | 2.608 | 1.914 |
| uv | 62 | 0.077 | 0.156 | 0.168 |
| wind_dir_cos | 62 | 0.261 | 0.349 | 0.227 |
| wind_dir_sin | 62 | 0.772 | 0.833 | 0.537 |
| wind_speed | 62 | 0.840 | 1.027 | 1.140 |

## Alert quality (compared with what happened)

| rule | hours warned | hours it happened | correct | precision | recall |
|---|---|---|---|---|---|
| aqi | 3 | 0 | 0 | 0.000 | - |
| dry | 0 | 7 | 0 | - | 0.000 |

## Alerts written

| rule_id | alert_level | text_source | count |
|---|---|---|---|
| aqi | advisory | llm | 1 |
| aqi | advisory | template | 1 |

## Weather reports

| trigger | text_source | llm_model | count |
|---|---|---|---|
| daily | llm | openai/gpt-oss-20b | 1 |
| new_alert | llm | openai/gpt-oss-20b | 2 |
| new_alert | template |  | 1 |

## Drift checks

| metric_name | drift_type | drifted | count |
|---|---|---|---|
| aqi | data | False | 17 |
| aqi | data | True | 49 |
| aqi | model | False | 62 |
| humidity | data | False | 17 |
| humidity | data | True | 49 |
| humidity | model | False | 62 |
| precip_mm | data | False | 66 |
| precip_mm | model | False | 62 |
| rain | model | False | 62 |
| temp | data | False | 17 |
| temp | data | True | 49 |
| temp | model | False | 39 |
| temp | model | True | 23 |
| uv | data | False | 17 |
| uv | data | True | 49 |
| uv | model | False | 62 |
| wind_dir_cos | model | False | 62 |
| wind_dir_sin | model | False | 62 |
| wind_speed | data | False | 17 |
| wind_speed | data | True | 49 |
| wind_speed | model | False | 43 |
| wind_speed | model | True | 19 |

## Drift actions

| action_taken | count |
|---|---|
| alerted_team(github_issue_already_open);retrain_skipped_cooldown | 16 |
| alerted_team(github_issue_opened);retrain_skipped_cooldown | 1 |
| alerted_team(logged_only);retrain_skipped_cooldown | 259 |
| alerted_team(logged_only);retrain_triggered | 11 |

## LLM calls

| purpose | model | call_status | http_status | count |
|---|---|---|---|---|
| health_check | openai/gpt-oss-20b | success | 200 | 1 |
| write_alert_texts | allam-2-7b | success | 200 | 1 |
| write_alert_texts | llama-3.1-8b-instant | http_error | 404 | 1 |
| write_alert_texts | llama-3.3-70b-versatile | http_error | 404 | 1 |
| write_alert_texts | openai/gpt-oss-20b | success | 200 | 1 |
| write_weather_report | llama-3.1-8b-instant | http_error | 404 | 1 |
| write_weather_report | llama-3.3-70b-versatile | http_error | 404 | 1 |
| write_weather_report | openai/gpt-oss-20b | success | 200 | 3 |

## LLM latency (successful calls)

| calls | successful | median ms | 95th percentile ms |
|---|---|---|---|
| 10 | 6 | 364.500 | 439.500 |

## Failures

| agent | component | error_type | model | resolution | count |
|---|---|---|---|---|---|
| alert_agent | llm | http_error | llama-3.1-8b-instant | retry | 1 |
| alert_agent | llm | http_error | llama-3.3-70b-versatile | retry | 1 |
| report_agent | llm | http_error | llama-3.1-8b-instant | retry | 1 |
| report_agent | llm | http_error | llama-3.3-70b-versatile | retry | 1 |
