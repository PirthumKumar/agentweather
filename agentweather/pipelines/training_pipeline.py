"""Training pipeline entry point (daily + whenever the Drift Agent requests it).
 
    python -m agentweather.pipelines.training_pipeline --reason scheduled
"""
from __future__ import annotations
 
import argparse
import logging
 
import pandas as pd
 
from ..registry import get_registry
from ..storage import get_store
from ..training.train import run_training
 
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reason", default="scheduled")
    ap.add_argument("--no-explain", action="store_true")
    a = ap.parse_args()
    store = get_store()
    summary = run_training(store, get_registry(), reason=a.reason, explain=not a.no_explain)
    if store.name == "hopsworks":
        store.materialize()
    pd.set_option("display.width", 200)
    print(summary[["metric_name", "model_name", "family", "rmse", "mae", "r2", "skill_vs_naive",
                   "beats_baseline", "is_champion", "promoted"]].round(3).to_string(index=False))
