import pandas as pd

from agentweather.features.fusion import conform_raw
from agentweather.pipelines.feature_pipeline import keep_stored


def test_refetching_an_hour_keeps_live_source_readings():
    hours = pd.to_datetime(["2026-01-01 00:00", "2026-01-01 01:00"])
    stored = conform_raw(pd.DataFrame({"ts": hours[:1], "ow_temp": [20.0], "om_temp": [19.0]}))
    new = conform_raw(pd.DataFrame({"ts": hours, "om_temp": [21.0, 22.0]}))
    out = keep_stored(new, stored).set_index("ts")
    assert out.loc[hours[0], "ow_temp"] == 20.0      # kept
    assert out.loc[hours[0], "om_temp"] == 21.0      # newer value wins
    assert pd.isna(out.loc[hours[1], "ow_temp"])
