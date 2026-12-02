import numpy as np
import pandas as pd
import pytest

from agentweather import config as C
from agentweather.features.engineering import build_feature_table, contaminated_mask, time_split, training_frame
from agentweather.features.fusion import fuse
from agentweather.quality import assert_ready, check_feature_table, source_agreement
from agentweather.synthetic import make_raw


def _base(days=90):
    return fuse(make_raw(days, end="2026-10-01 00:00"))[["ts"] + ["aqi", "temp", "precip_mm", "humidity", "uv", "wind_speed", "wind_dir"]]


def test_contaminated_mask_covers_lag_and_target_windows():
    d = pd.DataFrame({"ts": pd.date_range("2026-01-01", periods=100, freq="h"), "n_imputed": 0})
    d.loc[50, "n_imputed"] = 2
    bad = contaminated_mask(d, horizon=24)
    assert bad.iloc[50]                      # the imputed hour itself
    assert bad.iloc[60]                      # 10h later: roll/lag window still reaches it
    assert bad.iloc[74]                      # last row whose lag_24 window reaches back to 50
    assert not bad.iloc[75]                  # lag_24 now reads hour 51
    assert bad.iloc[26]                      # target at 26 == value at 50
    assert not bad.iloc[25]                  # target at 25 == value at 49
    assert not bad.iloc[10]


def test_training_frame_drops_imputed_rows():
    feats = build_feature_table(_base())
    tf = training_frame(feats)
    assert not tf["n_imputed"].gt(0).any()
    assert len(tf) < len(feats)


def test_training_frame_has_no_nan():
    tf = training_frame(build_feature_table(_base()))
    assert not tf.isna().any().any()


def test_time_split_purges_horizon_between_train_and_val():
    feats = training_frame(build_feature_table(_base(days=120)))
    train, val = time_split(feats, val_days=20, purge_hours=25)
    assert train["ts"].max() < val["ts"].min()
    gap = val["ts"].min() - train["ts"].max()
    assert gap > pd.Timedelta(hours=C.HORIZON)


def test_time_split_targets_never_enter_validation():
    feats = training_frame(build_feature_table(_base(days=120)))
    train, val = time_split(feats, val_days=20)
    # every training target must land strictly before the validation window starts
    last_target = train["ts"].max() + pd.Timedelta(hours=C.HORIZON)
    assert last_target <= val["ts"].min()


def test_check_feature_table_passes_on_clean_data():
    feats = build_feature_table(_base())
    report = check_feature_table(feats)
    failed = report[~report["ok"]]
    assert failed.empty, failed.to_string()


def test_assert_ready_raises_on_empty_table():
    with pytest.raises(ValueError):
        assert_ready(pd.DataFrame())


def test_source_agreement_flags_a_scale_mismatch():
    ts = pd.date_range("2026-01-01", periods=48, freq="h")
    raw = pd.DataFrame({"ts": ts, "om_pm25": np.full(48, 20.0), "ow_pm25": np.full(48, 100.0)})
    rep = source_agreement(raw, pairs=[("ow_pm25", "om_pm25")])
    row = rep.iloc[0]
    assert row["flag"] is True or bool(row["flag"])
    assert row["median_ratio"] == pytest.approx(5.0, rel=0.01)


def test_source_agreement_accepts_matching_providers():
    ts = pd.date_range("2026-01-01", periods=48, freq="h")
    raw = pd.DataFrame({"ts": ts, "om_temp": np.full(48, 30.0), "ow_temp": np.full(48, 30.2)})
    rep = source_agreement(raw, pairs=[("ow_temp", "om_temp")])
    assert not bool(rep.iloc[0]["flag"])


def test_aqi_target_ignores_openweather_scale():
    raw = pd.DataFrame({"ts": pd.to_datetime(["2026-01-01 00:00"]),
                        "ow_aqi": [200.0], "om_aqi": [np.nan], "aq_aqi": [np.nan]})
    assert pd.isna(fuse(raw, mode="mean").loc[0, "aqi"])


def test_aqi_target_uses_open_meteo():
    raw = pd.DataFrame({"ts": pd.to_datetime(["2026-01-01 00:00"]),
                        "ow_aqi": [200.0], "om_aqi": [90.0], "aq_aqi": [np.nan]})
    assert fuse(raw, mode="mean").loc[0, "aqi"] == 90.0
