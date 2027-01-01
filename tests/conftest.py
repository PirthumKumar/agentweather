import sys
from pathlib import Path
 
import pytest
from synthetic import make_raw
 
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
 
 
@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Isolated local store + registry, no API keys."""
    from agentweather import config as C
    from agentweather.storage import get_store
 
    monkeypatch.setattr(C, "LOCAL_STORE", tmp_path / "store")
    monkeypatch.setattr(C, "LOCAL_REGISTRY", tmp_path / "reg")
    monkeypatch.setattr(C, "MODEL_CACHE", tmp_path / "cache")
    monkeypatch.setattr(C, "GROQ_API_KEY", "")
    monkeypatch.setattr(C, "STORAGE_BACKEND", "local")
    get_store.cache_clear()
    yield C
    get_store.cache_clear()
 
 
@pytest.fixture()
def backfilled(env, monkeypatch):
    from agentweather.pipelines import backfill
 
    monkeypatch.setattr(backfill, "_fetch_all_raw", lambda start, end: make_raw(days=45))
    backfill.run(days=45)
    return env
