import pandas as pd

from agentweather import config as C
from agentweather.features.fusion import conform_raw
from agentweather.pipelines import backfill
from agentweather.pipelines.feature_pipeline import keep_stored


def test_refetching_an_hour_keeps_live_source_readings():
    hours = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:00"])
    stored = conform_raw(pd.DataFrame({"ts": hours[:1], "ow_temp": [20.0], "om_temp": [19.0]}))
    new = conform_raw(pd.DataFrame({"ts": hours, "om_temp": [21.0, 22.0]}))
    out = keep_stored(new, stored).set_index("ts")
    assert out.loc[hours[0], "ow_temp"] == 20.0      # kept
    assert out.loc[hours[0], "om_temp"] == 21.0      # newer value wins
    assert pd.isna(out.loc[hours[1], "ow_temp"])


def test_air_history_fills_only_empty_values(monkeypatch):
    hours = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:00"])
    saved = {}

    class Store:
        def read(self, name):
            return conform_raw(pd.DataFrame({"ts": hours, "om_temp": [19.0, 20.0], "ow_pm25": [7.0, None]}))

        def append(self, name, df):
            saved[name] = df.set_index("ts")

    history = pd.DataFrame({"ts": hours, "ow_pm25": [1.0, 2.0], "ow_pm10": [3.0, 4.0], "ow_aqi": [5.0, 6.0]})
    monkeypatch.setattr(backfill, "get_store", lambda: Store())
    monkeypatch.setattr(backfill.openweather, "fetch_air_history", lambda start, end: history)
    backfill.restore_air_history(days=730)
    out = saved[C.FG_RAW]
    assert out.loc[hours[0], "ow_pm25"] == 7.0      # a saved reading is never replaced
    assert out.loc[hours[1], "ow_pm25"] == 2.0
    assert out.loc[hours[1], "om_temp"] == 20.0     # the other sources stay
