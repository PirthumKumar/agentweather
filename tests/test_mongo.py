"""MongoDB backend against an in-memory stand-in (no server needed)."""
import sys
import types

import pandas as pd

try:
    import pymongo  # noqa: F401
except ImportError:  # minimal stand-in so the test also runs without the package
    class _ReplaceOne:
        def __init__(self, flt, doc, upsert=False):
            self._filter, self._doc = flt, doc

    sys.modules["pymongo"] = types.SimpleNamespace(ReplaceOne=_ReplaceOne)

from agentweather import config as C
from agentweather.registry import MongoRegistry
from agentweather.storage import MongoStore


class Coll:
    def __init__(self):
        self.docs = {}

    def find(self, flt=None, projection=None):
        out = [dict(d) for d in self.docs.values() if all(d.get(k) == v for k, v in (flt or {}).items())]
        if projection:
            for d in out:
                d.pop("_id", None)
        return out

    def bulk_write(self, ops, ordered=True):
        for op in ops:
            self.docs[op._filter["_id"]] = dict(op._doc)

    def insert_one(self, doc):
        doc.setdefault("_id", len(self.docs) + 1000 + max([0, *[k for k in self.docs]]))
        self.docs[doc["_id"]] = dict(doc)

    def delete_one(self, flt):
        self.docs.pop(flt["_id"])


class DB(dict):
    def __missing__(self, key):
        self[key] = Coll()
        return self[key]


class FS:
    def __init__(self):
        self.files, self.n = {}, 0

    def put(self, data, filename=""):
        self.n += 1
        self.files[self.n] = data
        return self.n

    def get(self, i):
        return types.SimpleNamespace(read=lambda: self.files[i])

    def delete(self, i):
        del self.files[i]


def test_store_upserts_and_round_trips():
    store = MongoStore(db=DB())
    assert store.read(C.FG_FEATURES).empty
    ts = pd.date_range("2026-01-01", periods=3, freq="h")
    store.append(C.FG_FEATURES, pd.DataFrame({"ts": ts, "temp": [1.0, None, 3.0], "gap": [None] * 3}))
    store.append(C.FG_FEATURES, pd.DataFrame({"ts": ts[2:], "temp": [9.0], "gap": [None]}))
    out = store.read(C.FG_FEATURES)
    assert list(out.ts) == list(ts)
    assert out.temp.iloc[2] == 9.0 and pd.isna(out.temp.iloc[1])
    assert out.gap.dtype == "float64" and "_id" not in out


def test_registry_keeps_newest_versions():
    fs = FS()
    reg = MongoRegistry(DB(), fs=fs)
    assert reg.get_champion("aqi") == (None, None)
    for i in range(5):
        assert reg.register("aqi", {"n": i}, {"family": "x", "rmse": float(i)}) == i + 1
    model, info = reg.get_champion("aqi")
    assert model == {"n": 4} and info["version"] == 5
    assert len(fs.files) == MongoRegistry.KEEP_VERSIONS
