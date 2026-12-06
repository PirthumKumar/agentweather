"""RunLog: collects every log record during one agent run and writes them to the Feature Store
in ONE batch at the end (one insert per table keeps Hopsworks usage and run time low)."""
from __future__ import annotations
 
import logging
import uuid
from datetime import datetime, timezone
 
import pandas as pd
 
from .. import config as C
 
log = logging.getLogger(__name__)
 
 
def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)
 
 
def uid() -> str:
    return uuid.uuid4().hex[:16]
 
 
class RunLog:
    def __init__(self, store):
        self.store = store
        self.buf: dict[str, list[dict]] = {k: [] for k in (
            C.FG_LEDGER, C.FG_LLM_CALLS, C.FG_FAILURES, C.FG_DRIFT, C.FG_ALERTS, C.FG_REPORTS)}
 
    def add(self, table: str, **row) -> None:
        self.buf[table].append(row)
 
    def failure(self, agent: str, component: str, error_type: str, message: str, model: str = "", resolution: str = ""):
        log.error("[%s/%s] %s: %s", agent, component, error_type, message)
        self.add(C.FG_FAILURES, failure_id=uid(), logged_at=utcnow(), agent=agent, component=component,
                 model=model, error_type=error_type, error_message=str(message)[:1000], resolution=resolution)
 
    def flush(self) -> None:
        for table, rows in self.buf.items():
            if rows:
                try:
                    self.store.append(table, pd.DataFrame(rows))
                except Exception as exc:  # never lose the whole run because one table failed
                    log.exception("Could not write %s: %s", table, exc)
                self.buf[table] = []
