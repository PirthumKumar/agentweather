"""Cold-start helper: write hindcast forecasts for the last 24 origins so the dashboard shows a full
24-hour curve immediately (afterwards the hourly Forecast Agent keeps the ledger growing).
 
    python -m agentweather.pipelines.seed_ledger
"""
from __future__ import annotations
 
import logging
 
import pandas as pd
 
from .. import config as C
from ..agents.forecast_agent import ledger_rows, load_recent_features, predict_dict
from ..registry import get_registry
from ..storage import get_store
 
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    store, reg = get_store(), get_registry()
    df = load_recent_features(store)
    rows = []
    for origin in df.index[-24:]:
        raw, used = predict_dict(df, reg, origin)
        rows += ledger_rows(origin, raw, used)
    store.append(C.FG_LEDGER, pd.DataFrame(rows))
    print(f"Seeded {len(rows)} ledger rows")
