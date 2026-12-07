"""Hourly agent run (after ingestion):   python -m agentweather.pipelines.agent_run"""
from __future__ import annotations
 
import logging
 
from ..agents.graph import build_graph, load_state, save_state
from ..agents.llm import LLMClient
from ..agents.logs import RunLog
from ..registry import get_registry
from ..storage import get_store
 
log = logging.getLogger("agent_run")
 
 
def run() -> dict:
    store, registry = get_store(), get_registry()
    run_log = RunLog(store)
    prev = load_state(store)
    graph = build_graph(store, registry, run_log, LLMClient(run_log))
    final = {}
    try:
        final = graph.invoke({"persisted": prev, "activity": []})
        for a in final.get("activity", []):
            log.info("[%s] %s", a["agent"], a["message"])
    finally:                      # logs are saved even if something crashed
        run_log.flush()
        if final:
            save_state(store, prev, final)
    return final
 
 
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run()
