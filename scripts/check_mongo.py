"""Check the MongoDB Atlas connection (write, read, delete a test row) and show the space used."""
import pandas as pd

from agentweather import config as C
from agentweather import storage

storage.TABLES["aw_connection_test"] = (["ts"], "ts", "temporary")
C.MONGODB_DB = C.MONGODB_DB or "agentweather"
store = storage.MongoStore()
df = pd.DataFrame({"ts": pd.date_range("2026-01-01", periods=3, freq="h"), "value": [1.0, None, 3.0]})
store.append("aw_connection_test", df)
store.append("aw_connection_test", df)          # same keys again: must replace, not duplicate
back = store.read("aw_connection_test")
store.db["aw_connection_test"].drop()
assert len(back) == 3, f"expected 3 rows, got {len(back)}"
print("PASS: connection, write, upsert and read work")

client, total = store.db.client, 0
for name in client.list_database_names():
    if name in ("admin", "local", "config"):
        continue
    st = client[name].command("dbStats")
    size = st.get("dataSize", 0) + st.get("indexSize", 0)
    total += size
    print(f"{name:<24} {size / 1e6:8.1f} MB")
print(f"TOTAL {total / 1e6:.1f} MB of 512 MB")
