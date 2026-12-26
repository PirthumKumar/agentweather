import numpy as np
import pandas as pd
import pytest
 
from agentweather import config as C
from agentweather.models.base import NaiveModel, regression_metrics
from agentweather.registry import get_registry
from agentweather.storage import get_store
from agentweather.training.train import load_feature_frame, run_training, split_points
 
 
def test_split_is_time_based_without_overlap(backfilled):
    df = load_feature_frame(get_store())
    train_end, origins = split_points(df)
    assert origins.min() > train_end
    assert origins.max() <= df.index.max() - pd.Timedelta(hours=24)
 
 
def test_naive_is_value_24h_ago(backfilled):
    df = load_feature_frame(get_store())
    o = df.index[-30:-26]
    p = NaiveModel("temp").predict_origins(df, o)
    assert np.allclose(p.values, df.loc[o, "temp"].values)
    # forecast issued at t for t+24 equals the realised value 24h before the target time
    assert np.allclose(p.values, df["temp"].shift(0).loc[o].values)
 
 
def test_metrics_perfect_and_bad():
    assert regression_metrics([1, 2, 3], [1, 2, 3])["rmse"] == 0
    assert regression_metrics([1, 2, 3], [3, 2, 1])["r2"] < 0
 
 
def test_training_promotes_then_keeps_champion(backfilled):
    store, reg = get_store(), get_registry()
    s1 = run_training(store, reg, metrics=["temp", "humidity"], explain=False)
    assert s1.groupby("metric_name").promoted.any().all()                      # first run: nothing to beat
    assert set(s1.family) >= {"baseline", "statistical", "classical_ml"}       # model families present
    s2 = run_training(store, reg, metrics=["temp", "humidity"], explain=False)
    assert not s2.promoted.any()                                              # same data -> no replacement
    assert reg.latest_version("temp") == 1
 
 
def test_candidate_not_better_never_replaces(backfilled, monkeypatch):
    store, reg = get_store(), get_registry()
    run_training(store, reg, metrics=["temp"], explain=False)
    import agentweather.training.train as T
    monkeypatch.setattr(T, "_rmse_of", lambda *a, **k: 0.0)                    # pretend champion is perfect
    s = run_training(store, reg, metrics=["temp"], explain=False)
    assert not s.promoted.any() and reg.latest_version("temp") == 1
 
 
def test_lstm_trains_if_torch_available(backfilled):
    from agentweather.models.lstm_model import TORCH_OK, LSTMModel
    if not TORCH_OK:
        return
    df = load_feature_frame(get_store())
    train_end, origins = split_points(df)
    m = LSTMModel("temp")
    m.EPOCHS = 3
    m.fit(df, train_end)
    p = m.predict_origins(df, origins)
    assert len(p) == len(origins) and p.notna().all()


def test_every_champion_is_explained(backfilled):
    pytest.importorskip("shap")
    store, reg = get_store(), get_registry()
    run_training(store, reg, metrics=["temp"], explain=True)
    ex = store.read(C.FG_EXPLAIN)
    assert {"permutation", "shap", "lime"} <= set(ex.method)
