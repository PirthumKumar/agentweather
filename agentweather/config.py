"""Central configuration. Every value can be overridden with an environment variable
(or a local .env file, loaded automatically if python-dotenv is installed)."""
from __future__ import annotations
 
import os
from pathlib import Path
 
try:  # optional, only for local development
    from dotenv import load_dotenv
 
    load_dotenv(override=True)   # .env wins over stale values left in your terminal
except Exception:  # pragma: no cover
    pass
 
ROOT = Path(__file__).resolve().parents[1]
 
 
def _f(name: str, default: float) -> float:
    return float(os.getenv(name) or default)
 
 
def _i(name: str, default: int) -> int:
    return int(os.getenv(name) or default)
 
 
# ----------------------------------------------------------------------------- location
CITY_NAME = os.getenv("CITY_NAME", "Karachi")
LAT = _f("CITY_LAT", 24.8608)
LON = _f("CITY_LON", 67.0104)
 
# ----------------------------------------------------------------------------- secrets
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")
AQICN_TOKEN = os.getenv("AQICN_TOKEN", "")
AQICN_STATION = os.getenv("AQICN_STATION", "")   # e.g. "@11790" (Karachi US Consulate); empty = nearest to lat/lon
AQICN_MAX_KM = _f("AQICN_MAX_KM", 50)            # ignore a station farther than this from the city
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
# Groq retired the llama-3.1-8b / 3.3-70b models on 16 Aug 2026 (llm.py also auto-discovers a working model)
GROQ_MODEL = os.getenv("GROQ_MODEL") or "openai/gpt-oss-20b"
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL") or "openai/gpt-oss-120b"
MONGODB_URI = os.getenv("MONGODB_URI", "").strip()
MONGODB_DB = os.getenv("MONGODB_DB") or "agentweather"
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY", "")
HOPSWORKS_PROJECT = os.getenv("HOPSWORKS_PROJECT", "")
HOPSWORKS_HOST = os.getenv("HOPSWORKS_HOST", "")   # only if your project is NOT on the default cloud host
ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")  # Discord / Slack incoming webhook
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
GITHUB_REPOSITORY = os.getenv("GITHUB_REPOSITORY", "")  # "user/repo" (set automatically in Actions)
TRAIN_WORKFLOW_FILE = os.getenv("TRAIN_WORKFLOW_FILE", "training.yml")
 
# ----------------------------------------------------------------------------- storage
# "auto": MongoDB Atlas if MONGODB_URI is set, else Hopsworks if HOPSWORKS_API_KEY is set, else a local folder.
STORAGE_BACKEND = os.getenv("STORAGE_BACKEND", "auto")
LOCAL_STORE = Path(os.getenv("LOCAL_STORE", ROOT / "data" / "local_store"))
LOCAL_REGISTRY = Path(os.getenv("LOCAL_REGISTRY", ROOT / "data" / "local_registry"))
MODEL_CACHE = Path(os.getenv("MODEL_CACHE", ROOT / "data" / "model_cache"))
 
# ----------------------------------------------------------------------------- feature groups
FG_RAW = "raw_observations"
FG_FEATURES = "weather_features"
FG_LEDGER = "forecast_ledger"
FG_AGENT_STATE = "agent_state"
FG_ALERTS = "alerts_log"
FG_REPORTS = "weather_reports"
FG_LLM_CALLS = "agent_call_log"
FG_FAILURES = "failure_log"
FG_DRIFT = "drift_log"
FG_MODEL_METRICS = "model_metrics"
FG_DRIFT_REF = "drift_reference"
FG_EXPLAIN = "explainability"
FG_VERSION = _i("FG_VERSION", 1)
STORE_RAW = (os.getenv("STORE_RAW") or "1") != "0"   # set STORE_RAW=0 to skip the hourly raw-table insert
FG_TIME_TRAVEL = (os.getenv("FG_TIME_TRAVEL") or "HUDI").upper()
 
# ----------------------------------------------------------------------------- modelling
HORIZON = 24                    # hours ahead
VAL_DAYS = _i("VAL_DAYS", 30)       # time-based validation window (most recent days)
EVAL_STRIDE = _i("EVAL_STRIDE", 3)  # evaluate every n-th validation origin (speed)
SEQ_LEN = 24                    # LSTM input window (hours)
MIN_TRAIN_ROWS = 24 * 21        # refuse to train on < 3 weeks of data
LSTM_MAX_ROWS = 24 * 365        # LSTM uses at most the newest year of training rows (keeps CI training fast)
SEED = 42

# ----------------------------------------------------------------------------- data quality
# AQI is reported on different scales by different providers, so the target must come from ONE
# definition. om_aqi (Open-Meteo, dominant-pollutant US AQI) and aq_aqi (AQICN station, US AQI)
# are compatible. ow_aqi is derived from OpenWeather's PM2.5, whose readings disagree with
# Open-Meteo by ~5x (validation.source_agreement flags it), so it is excluded from the target.
AQI_FUSION_COLS = [c.strip() for c in (os.getenv("AQI_FUSION_COLS") or "om_aqi,aq_aqi").split(",") if c.strip()]
# Gap between train and validation. Must exceed HORIZON so no training row's 24h-ahead target
# falls inside the validation window (that overlap silently inflates validation scores).
PURGE_HOURS = _i("PURGE_HOURS", HORIZON + 1)
# Exclude imputed hours (and the 24h around them) from training: their features/targets are fabricated.
DROP_IMPUTED = (os.getenv("DROP_IMPUTED") or "1") != "0"
 
# ----------------------------------------------------------------------------- drift
PSI_THRESHOLD = _f("PSI_THRESHOLD", 0.25)          # >0.25 = significant shift
MODEL_DRIFT_RATIO = _f("MODEL_DRIFT_RATIO", 1.5)   # recent RMSE / validation RMSE
DRIFT_MIN_SAMPLES = _i("DRIFT_MIN_SAMPLES", 12)
DRIFT_LIVE_HOURS = 168          # window of live features used for data drift
DRIFT_ERROR_HOURS = 72          # window of matured forecasts used for model drift
RETRAIN_COOLDOWN_HOURS = _i("RETRAIN_COOLDOWN_HOURS", 12)
DRIFT_MAX_AGE_HOURS = _i("DRIFT_MAX_AGE_HOURS", 3)   # older live features = stale, never flagged as drift

# ----------------------------------------------------------------------------- ingestion
# How many days of hourly history Open-Meteo is asked for on EVERY hourly run. The hourly
# cron skips runs (5-20 in practice), so the pipeline must back-fill every gap instead of
# inserting a single row: one missed run otherwise leaves a permanent hole in the data.
INGEST_LOOKBACK_DAYS = _i("INGEST_LOOKBACK_DAYS", 2)
 
# ----------------------------------------------------------------------------- reports
REPORT_HOUR_UTC = _i("REPORT_HOUR_UTC", 1)      # 01:00 UTC = 06:00 in Karachi
LOCAL_UTC_OFFSET_HOURS = _i("LOCAL_UTC_OFFSET_HOURS", 5)   # Karachi = UTC+5 (no daylight saving)
 
# Metrics predicted (base column names in the feature table)
METRICS = ["aqi", "temp", "precip_mm", "rain", "humidity", "uv", "wind_speed", "wind_dir_sin", "wind_dir_cos"]
METRIC_LABELS = {
    "aqi": "Air Quality Index (US AQI)",
    "temp": "Temperature (°C)",
    "precip_mm": "Precipitation (mm/h)",
    "rain": "Rain probability",
    "humidity": "Relative humidity (%)",
    "uv": "UV index",
    "wind_speed": "Wind speed (m/s)",
    "wind_dir_sin": "Wind direction (sin)",
    "wind_dir_cos": "Wind direction (cos)",
}
