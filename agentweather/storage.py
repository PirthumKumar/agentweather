"""Storage layer.

One small interface (`Store.read` / `Store.append`) with two back-ends:

* MongoDB Atlas            - used automatically when MONGODB_URI is set (feature store + logs)
* Hopsworks Feature Store  - used when only HOPSWORKS_API_KEY is set
* Local parquet folder     - used otherwise (lets you develop & test with no account)

Every table in the project (raw data, features, ledger, logs ...) is a MongoDB
collection (or a Hopsworks Feature Group), so "store all logs in the Feature Store" is satisfied by construction.
All timestamps are stored as timezone-naive UTC.
"""
from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Optional

import pandas as pd

from . import config as C

log = logging.getLogger(__name__)

# name -> (primary key, event-time column, description)
TABLES: dict[str, tuple[list[str], Optional[str], str]] = {
    C.FG_RAW: (["ts"], "ts", "Raw observations from every API source, one row per hour"),
    C.FG_FEATURES: (["ts"], "ts", "Fused, imputed, engineered features and 24h-ahead targets"),
    C.FG_LEDGER: (["forecast_id"], "issued_at", "Forecast Ledger: every model forecast"),
    C.FG_AGENT_STATE: (["state_id"], "saved_at", "Shared LangGraph state saved between runs"),
    C.FG_ALERTS: (["alert_id"], "issued_at", "Alerts written by the Alert Agent"),
    C.FG_REPORTS: (["report_id"], "generated_at", "News-style weather reports"),
    C.FG_LLM_CALLS: (["call_id"], "logged_at", "Every LLM call: prompt, response, latency, status"),
    C.FG_FAILURES: (["failure_id"], "logged_at", "Failed LLM calls / agent errors"),
    C.FG_DRIFT: (["drift_id"], "logged_at", "Drift events"),
    C.FG_MODEL_METRICS: (["run_id"], "trained_at", "Validation metrics of every candidate model per training run"),
    C.FG_DRIFT_REF: (["ref_id"], "trained_at", "Training-set reference distribution used for data drift"),
    C.FG_EXPLAIN: (["explain_id"], "trained_at", "SHAP / LIME explanations"),
}

TIME_COLS = {"ts", "issued_at", "target_ts", "saved_at", "generated_at", "logged_at", "trained_at"}


def normalise_times(df: pd.DataFrame) -> pd.DataFrame:
    """Make every known time column timezone-naive UTC datetime64[ns]."""
    df = df.copy()
    for c in df.columns:
        if c in TIME_COLS:
            s = pd.to_datetime(df[c], utc=True).dt.tz_localize(None)
            df[c] = s.astype("datetime64[ns]")
    return df


def clean_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Hopsworks cannot store a column whose values are all None (dtype 'null') and mixed None/number
    object columns. Turn them into float64 (NaN) before every insert."""
    df = df.copy()
    for c in df.columns:
        if c in TIME_COLS:
            continue
        s = df[c]
        if s.dtype == object:
            if s.isna().all():
                df[c] = s.astype("float64")
            else:
                num = pd.to_numeric(s, errors="coerce")
                if num.notna().sum() == s.notna().sum():
                    df[c] = num.astype("float64")
    return df

def dedupe_latest(df: pd.DataFrame, pk: list[str]) -> pd.DataFrame:
    """Append-only tables (FG_TIME_TRAVEL=NONE) can hold the same key twice (e.g. a forecast-only row and the later
    version with its target). Keep, per key, the most complete row (most non-null values; the newest wins ties)."""
    if df.empty or not set(pk) <= set(df.columns):
        return df
    d = df.copy()
    d["_filled"] = d.notna().sum(axis=1)
    d = d.sort_values("_filled", kind="stable").drop_duplicates(subset=pk, keep="last").drop(columns="_filled")
    return d.sort_values(pk[0]).reset_index(drop=True)

INT_TYPES = {"bigint": "int64", "int": "int32", "smallint": "int16", "tinyint": "int8"}


def align_dtypes(df: pd.DataFrame, schema: dict, keep: set[str] | None = None) -> pd.DataFrame:
    """Cast columns to the types the existing Feature Group expects (bigint -> int64, int -> int32,
    double -> float64). The Feature Store fixes the type on the first insert and rejects any other.

    * Columns in ``df`` that are not in the FG schema are dropped (Hopsworks rejects unknown
      columns), unless they are in ``keep`` (primary key / event time / time columns).
    * Schema columns missing from ``df`` are added as typed NaN so the row shape always matches
      the Feature Group.
    * Each present column is cast to the FG type.
    """
    df = df.copy()
    schema = dict(schema)
    keep = keep or set()
    # Never drop key / time columns even if hsfs does not list them as features
    keep = keep | set(TIME_COLS)
    # Drop unknown columns so the insert matches the fixed FG schema
    extra = [c for c in df.columns if c not in schema and c not in keep]
    if extra:
        df = df.drop(columns=extra)
    # Add missing schema columns (typed NaN) so the row always matches the FG
    for col, typ in schema.items():
        if col in df.columns:
            continue
        t = str(typ).lower()
        if t in INT_TYPES:
            df[col] = pd.array([0] * len(df), dtype=INT_TYPES[t])
        else:
            df[col] = float("nan")
    # Cast present columns to the FG types
    for col, typ in schema.items():
        if col not in df.columns:
            continue
        t = str(typ).lower()
        if t in INT_TYPES:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).round().astype(INT_TYPES[t])
        elif t in ("double", "float"):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df

# Log tables: send rows now, run their Spark materialization job once a day (training pipeline)
# instead of on every hourly run. Each job costs Hopsworks compute.
DEFERRED = (C.FG_RAW, C.FG_LLM_CALLS, C.FG_FAILURES, C.FG_DRIFT)


class LocalStore:
    name = "local"

    def __init__(self) -> None:
        C.LOCAL_STORE.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str):
        return C.LOCAL_STORE / f"{name}.parquet"

    def read(self, name: str) -> pd.DataFrame:
        p = self._path(name)
        return pd.read_parquet(p) if p.exists() else pd.DataFrame()

    def append(self, name: str, df: pd.DataFrame, retries: int = 3) -> None:
        if df is None or df.empty:
            return
        pk = TABLES[name][0]
        df = clean_dtypes(normalise_times(df))
        old = self.read(name)
        out = pd.concat([old, df], ignore_index=True) if not old.empty else df
        out = out.drop_duplicates(subset=pk, keep="last")
        sort_col = TABLES[name][1]
        if sort_col in out.columns:
            out = out.sort_values(sort_col)
        out.reset_index(drop=True).to_parquet(self._path(name), index=False)


def _to_bson(v):
    """numpy / pandas scalars -> plain Python values MongoDB accepts (NaN / NaT -> None)."""
    if isinstance(v, (list, tuple)):
        return [_to_bson(x) for x in v]
    if isinstance(v, dict):
        return {k: _to_bson(x) for k, x in v.items()}
    if v is None or (pd.api.types.is_scalar(v) and pd.isna(v)):
        return None
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    return v.item() if hasattr(v, "item") else v


def mongo_database():
    """Connect to Atlas. Error text is reduced to the error type so the URI never reaches a (public) log."""
    if "<" in C.MONGODB_URI or not C.MONGODB_URI.startswith("mongodb"):
        raise RuntimeError("MONGODB_URI is not valid: it must start with mongodb and contain no < > signs")
    from pymongo import MongoClient   # lazy: tests and local runs do not need it

    try:
        client = MongoClient(C.MONGODB_URI, serverSelectionTimeoutMS=30000,
                             compressors="zlib")   # free tier limits network transfer
        client.admin.command("ping")
    except Exception as exc:
        raise RuntimeError(
            f"Could not connect to MongoDB ({type(exc).__name__}). Check the password inside MONGODB_URI "
            "and the Atlas IP Access List.") from None
    return client[C.MONGODB_DB]


class MongoStore:
    """One collection per table; the primary key is the document _id, so re-writing a row replaces it."""

    name = "mongodb"
    CACHE_SECONDS = 120    # one run reads the same table several times
    BATCH = 1000

    def __init__(self, db=None) -> None:
        self.db = db if db is not None else mongo_database()
        self._cache: dict = {}

    def read(self, name: str) -> pd.DataFrame:
        hit = self._cache.get(name)
        if hit and time.time() - hit[0] < self.CACHE_SECONDS:
            return hit[1].copy()
        # a failed read raises: it must never look like "no history"
        df = pd.DataFrame(list(self.db[name].find({}, {"_id": 0})))
        if not df.empty:
            for c in df.columns[df.isna().all()]:
                if c not in TIME_COLS:
                    df[c] = df[c].astype("float64")
            df = normalise_times(df)
            sort_col = TABLES[name][1]
            if sort_col in df.columns:
                df = df.sort_values(sort_col, kind="stable").reset_index(drop=True)
        self._cache[name] = (time.time(), df)
        return df.copy()

    def append(self, name: str, df: pd.DataFrame, retries: int = 3) -> None:
        if df is None or df.empty:
            return
        from pymongo import ReplaceOne

        pk = TABLES[name][0]
        ops = []
        for row in normalise_times(df).to_dict("records"):
            doc = {k: _to_bson(v) for k, v in row.items()}
            doc["_id"] = doc[pk[0]] if len(pk) == 1 else "|".join(str(doc[k]) for k in pk)
            ops.append(ReplaceOne({"_id": doc["_id"]}, doc, upsert=True))
        self._cache.pop(name, None)
        for i in range(0, len(ops), self.BATCH):
            self.db[name].bulk_write(ops[i:i + self.BATCH], ordered=False)
        log.info("Wrote %d rows into %s on MongoDB", len(ops), name)


class HopsworksStore:
    name = "hopsworks"

    def __init__(self) -> None:
        import hopsworks  # imported lazily so the dashboard/test envs stay light

        kwargs = {"api_key_value": C.HOPSWORKS_API_KEY}
        if C.HOPSWORKS_PROJECT:
            kwargs["project"] = C.HOPSWORKS_PROJECT
        if C.HOPSWORKS_HOST:
            kwargs["host"] = C.HOPSWORKS_HOST
        self.project = hopsworks.login(**kwargs)
        self.fs = self.project.get_feature_store()
        self._fgs: dict = {}
        self._broken = ""   # set after a failed job, so one run cannot start dozens of failing jobs

    # Hopsworks rejects anything else with HTTP 400 "Not supported time travel format"
    # (errorCode 270253). Checking here fails in a second instead of after a long fetch.
    SUPPORTED_TIME_TRAVEL = ("HUDI", "DELTA", "ICEBERG")

    def _fg(self, name: str, create: bool = False):
        if C.FG_TIME_TRAVEL not in self.SUPPORTED_TIME_TRAVEL:
            raise ValueError(
                f"FG_TIME_TRAVEL={C.FG_TIME_TRAVEL!r} is not supported by this Hopsworks project. "
                f"Set it to one of {', '.join(self.SUPPORTED_TIME_TRAVEL)} (use HUDI unless you have "
                "a reason not to)."
            )
        if name in self._fgs:
            return self._fgs[name]
        pk, et, desc = TABLES[name]
        if create:
            # Offline-only DELTA tables with stream=False are written directly from Python
            # (delta-rs): no Spark job, so no compute spent per insert.
            direct = {"stream": False} if C.FG_TIME_TRAVEL == "DELTA" else {}
            fg = self.fs.get_or_create_feature_group(**direct,
                name=name, version=C.FG_VERSION, primary_key=pk, event_time=et,
                description=desc,
                time_travel_format=C.FG_TIME_TRAVEL,
                online_enabled=False,
                statistics_config=False,
            )
            try:   # existing tables keep statistics on (an extra job per insert) unless switched off
                if fg.id and fg.statistics_config and fg.statistics_config.enabled:
                    fg.statistics_config = False
                    fg.update_statistics_config()
            except Exception as exc:
                log.warning("Could not disable statistics for %s: %s", name, exc)
        else:
            try:
                fg = self.fs.get_feature_group(name, version=C.FG_VERSION)
            except Exception:
                fg = None
        if fg is not None:
            self._fgs[name] = fg
        return fg

    def read(self, name: str) -> pd.DataFrame:
        fg = self._fg(name)
        if fg is None:
            return pd.DataFrame()
        last = None
        for attempt in range(1, 5):       # the Hopsworks query service can time out on a cold start
            try:
                return dedupe_latest(normalise_times(fg.read()), TABLES[name][0])
            except Exception as exc:
                last = exc
                log.warning("Reading %s failed (attempt %s/4): %s", name, attempt, str(exc)[:150])
                time.sleep(15 * attempt)
        # Never treat a failed read of the feature table as "no history": the pipeline would then
        # overwrite good rows with rows whose lags and targets are empty.
        if name == C.FG_FEATURES:
            raise RuntimeError(f"Could not read '{name}' from Hopsworks: {last}")
        log.error("Could not read '%s' from Hopsworks after 4 attempts (%s) - proceeding with empty history", name, last)
        return pd.DataFrame()

    def append(self, name: str, df: pd.DataFrame, retries: int = 2) -> None:
        if df is None or df.empty:
            return
        if self._broken:
            raise RuntimeError(f"Skipped write to {name}: an earlier Hopsworks job failed ({self._broken})")
        fg = self._fg(name, create=True)
        df = clean_dtypes(normalise_times(df))
        # Build schema map from the existing Feature Group and align before insert
        fg_features = fg.features or []
        schema = {f.name: f.type for f in fg_features}
        # Never drop the primary key / event time columns even if hsfs omits them from features
        pk, et, _desc = TABLES[name]
        keep = {c for c in ([pk[0]] if pk else []) + ([et] if et else []) if c}
        # Only align against a schema that actually describes data columns. A brand-new FG is
        # lazy and reports no features until its first insert, and a FG that was created from a
        # keys-only insert is permanently stuck that way; aligning against either would drop
        # every data column and upload a keys-only frame that the materialization job rejects.
        if set(schema) - keep:
            try:
                df = align_dtypes(df, schema, keep=keep)
            except Exception as exc:
                log.warning("Could not align dtypes for %s: %s", name, exc)

        if name in DEFERRED and C.FG_TIME_TRAVEL != "DELTA":
            fg.insert(df, write_options={"start_offline_materialization": False, "kafka_timeout": 300})
            log.info("Queued %d rows for %s (materialized daily)", len(df), name)
            return

        last_exc = None
        for attempt in range(1, retries + 1):
            try:
                try:
                    fg.insert(df, wait=True, write_options={"kafka_timeout": 300, "retries": 3})  # Hopsworks >= 4.x
                except TypeError:  # older client versions
                    fg.insert(df, write_options={"wait_for_job": True, "kafka_timeout": 300})
                log.info("Inserted %d rows into %s on Hopsworks", len(df), name)
                return
            except Exception as exc:
                last_exc = exc
                msg = str(exc)[:200]
                if type(exc).__name__ == "JobExecutionException":
                    # A failed job (e.g. compute quota used up) is not fixed by starting more jobs.
                    self._broken = msg
                    raise
                # Schema incompatibility won't fix itself; materialization glitches might
                if "not compatible" in msg or attempt == retries:
                    log.error(
                        "Insert into %s failed after %s attempts (%s). "
                        "This usually means a schema mismatch between the DataFrame and the "
                        "existing Feature Group. Check column names/types in the Hopsworks UI "
                        f"(Feature Group: {name}, version {C.FG_VERSION}).",
                        name, retries, msg,
                    )
                    break
                delay = 30 * attempt
                log.warning("Insert into %s failed (attempt %s/%s): %s - retrying in %d s",
                            name, attempt, retries, msg, delay)
                time.sleep(delay)
        if len(df) <= 5000:     # small writes gain nothing from being split into blocks
            raise last_exc
        # The serverless materialization job cannot handle very large single inserts; fall
        # back to large blocks so the write still completes (same keys -> idempotent upsert).
        self._insert_in_blocks(fg, name, df)

    def materialize(self, names=DEFERRED) -> None:
        """Run the postponed materialization jobs (called once a day)."""
        if C.FG_TIME_TRAVEL == "DELTA":      # direct writes: there are no jobs to run
            return
        for name in names:
            fg = self._fg(name)
            if fg is None:
                continue
            try:
                fg.materialization_job.run(await_termination=True)
            except Exception as exc:
                log.error("Materialization of %s failed: %s", name, str(exc)[:200])
                return

    FALLBACK_BLOCK_DAYS = 90

    def _insert_in_blocks(self, fg, name: str, df: pd.DataFrame) -> None:
        ts_col = TABLES[name][1]
        if ts_col not in df.columns:
            raise RuntimeError(f"Cannot block-insert {name}: no time column")
        ts = pd.to_datetime(df[ts_col])
        start, end = ts.min(), ts.max()
        log.warning("Falling back to block inserts for %s (%d rows in ~%d-day blocks)",
                    name, len(df), self.FALLBACK_BLOCK_DAYS)
        cur = start
        while cur <= end:
            nxt = cur + pd.Timedelta(days=self.FALLBACK_BLOCK_DAYS) - pd.Timedelta(seconds=1)
            block = df[(ts >= cur) & (ts <= nxt)]
            if block.empty:
                cur = nxt + pd.Timedelta(seconds=1)
                continue
            try:
                fg.insert(block, wait=True, write_options={"kafka_timeout": 300})
                log.info("Inserted %d rows into %s (%s -> %s)", len(block), name, block[ts_col].min(), block[ts_col].max())
            except Exception as exc:
                log.error("Block insert into %s failed for %s -> %s: %s", name, block[ts_col].min(), block[ts_col].max(), str(exc)[:200])
                raise
            cur = nxt + pd.Timedelta(seconds=1)
        self._fgs.pop(name, None)


@lru_cache(maxsize=1)
def get_store():
    backend = C.STORAGE_BACKEND
    if backend == "mongodb" or (backend == "auto" and C.MONGODB_URI):
        log.info("Using MongoDB Atlas feature store")
        return MongoStore()
    if backend == "hopsworks" or (backend == "auto" and C.HOPSWORKS_API_KEY):
        log.info("Using Hopsworks feature store")
        return HopsworksStore()
    log.info("Using LOCAL parquet store at %s", C.LOCAL_STORE)
    return LocalStore()
