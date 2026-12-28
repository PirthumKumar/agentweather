import numpy as np
import pandas as pd
 
from agentweather import config as C
from agentweather.features.engineering import (BASE_COLS, FEATURE_COLS, TARGET_COLS, build_feature_table,
                                               impute, training_frame)
from agentweather.features.fusion import fuse
from agentweather.pipelines.feature_pipeline import keep_imputed_marks
from agentweather.sources.aqi import pm25_to_aqi
from agentweather.synthetic import make_raw
 
 
def _base(days=30):
    return fuse(make_raw(days, end="2026-10-01 00:00"))[["ts"] + BASE_COLS]
 
 
def test_fusion_is_mean_and_survives_missing_source():
    raw = pd.DataFrame({"ts": pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:00"]),
                        "ow_temp": [30.0, np.nan], "om_temp": [32.0, 28.0]})
    f = fuse(raw, mode="mean")
    assert f.loc[0, "temp"] == 31.0           # mean of two sources
    assert f.loc[1, "temp"] == 28.0           # one source down -> the other one is used
 
 
def test_priority_uses_open_meteo_and_falls_back():
    raw = pd.DataFrame({"ts": pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:00"]),
                        "ow_temp": [30.0, 30.0], "om_temp": [32.0, np.nan]})
    f = fuse(raw, mode="priority")
    assert f.loc[0, "temp"] == 32.0      # Open-Meteo wins
    assert f.loc[1, "temp"] == 30.0      # Open-Meteo missing -> fallback to OpenWeather
 
 
def test_wind_direction_circular_mean():
    raw = pd.DataFrame({"ts": pd.to_datetime(["2026-01-01"]), "ow_wind_dir": [350.0], "om_wind_dir": [10.0]})
    d = fuse(raw, mode="mean").loc[0, "wind_dir"]
    assert min(d, 360 - d) < 1.0              # ~0/360, NOT 180
 
 
def test_impute_gives_complete_hourly_grid():
    b = _base()
    n = len(b)
    out = impute(b)
    assert out.ts.diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert len(out) >= n                      # missing hours re-inserted
    assert not out[BASE_COLS].isna().any().any()
    assert out.n_imputed.sum() > 0
 
 
def test_targets_are_shifted_24h_and_newest_24_have_none():
    t = build_feature_table(_base())
    assert t[TARGET_COLS].tail(C.HORIZON).isna().all().all()
    assert t[TARGET_COLS].iloc[:-C.HORIZON].notna().all().all()
    assert np.allclose(t["target_temp"].iloc[:-24].values, t["temp"].iloc[24:].values)
 
 
def test_no_future_leakage_in_features():
    b = _base()
    t1 = build_feature_table(b)
    b2 = b.copy()
    b2.loc[b2.index[-30:], "temp"] += 50      # change the future
    t2 = build_feature_table(b2)
    cut = len(t1) - 60
    pd.testing.assert_frame_equal(t1.loc[:cut, FEATURE_COLS], t2.loc[:cut, FEATURE_COLS])
 
 
def test_training_frame_complete():
    # gaps=False: the imputed-hour exclusion is exercised separately in test_quality, and the
    # synthetic gaps would otherwise remove most of a 30-day sample.
    b = fuse(make_raw(30, end="2026-10-01 00:00", gaps=False))[["ts"] + BASE_COLS]
    tf = training_frame(build_feature_table(b))
    assert not tf[FEATURE_COLS + TARGET_COLS].isna().any().any() and len(tf) > 400
 
 
def test_pm25_to_aqi_breakpoints():
    assert pm25_to_aqi(0) == 0 and pm25_to_aqi(9.0) == 50 and 100 < pm25_to_aqi(40) < 150


def test_long_gap_is_not_partly_interpolated():
    ts = pd.date_range("2026-01-01", periods=240, freq="h")
    base = pd.DataFrame({"ts": ts, "aqi": 80.0, "temp": np.arange(240.0), "precip_mm": 0.0, "humidity": 50.0,
                         "uv": 1.0, "wind_speed": 3.0, "wind_dir": 200.0})
    base.loc[30:35, "temp"] = np.nan       # 6 h  -> interpolated
    base.loc[100:111, "temp"] = np.nan     # 12 h -> same hour of earlier days, from its first hour on
    out = impute(base)
    assert np.allclose(out.temp.iloc[30:36], np.arange(30.0, 36.0))
    assert out.temp.iloc[100] < 90         # linear filling would give 100


def test_hourly_run_keeps_the_imputed_mark():
    ts = pd.date_range("2026-01-01", periods=240, freq="h")
    base = pd.DataFrame({"ts": ts, "aqi": 80.0, "temp": 25.0, "precip_mm": 0.0, "humidity": 50.0,
                         "uv": 1.0, "wind_speed": 3.0, "wind_dir": 200.0})
    gap = base.iloc[:200].copy()
    gap.loc[180:182, BASE_COLS] = np.nan
    stored = build_feature_table(gap)
    new = base.iloc[200:]
    later = build_feature_table(pd.concat([stored[["ts"] + BASE_COLS], new], ignore_index=True))
    later = keep_imputed_marks(later, stored, new["ts"])
    assert (later.n_imputed.iloc[180:183] > 0).all() and (later.n_imputed.iloc[200:] == 0).all()
