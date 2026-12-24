"""Write 3 rows to a throw-away DELTA table and read them back. Touches no project table."""
import logging

import pandas as pd

from agentweather import config as C
from agentweather import storage

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
C.FG_TIME_TRAVEL, C.FG_VERSION = "DELTA", 1
storage.TABLES["aw_smoke_test"] = (["ts"], "ts", "Temporary write test, safe to delete")

store = storage.HopsworksStore()
df = pd.DataFrame({"ts": pd.date_range("2026-01-01", periods=3, freq="h"), "value": [1.0, 2.0, 3.0]})
store.append("aw_smoke_test", df, retries=1)
store.append("aw_smoke_test", df, retries=1)   # same keys again: must upsert, not duplicate
back = store.read("aw_smoke_test")
print(back)
assert len(back) == 3, f"expected 3 rows, got {len(back)}"
print("PASS: direct DELTA write and read work")
