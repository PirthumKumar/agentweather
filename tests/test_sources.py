"""Source clients and the LLM model-discovery fallback - all with fake HTTP (no keys needed)."""
from agentweather import config as C
from agentweather.agents import llm as L
from agentweather.agents.logs import RunLog
from agentweather.sources import aqicn
from agentweather.storage import get_store
 
 
def _fake_feed(lat, lon, aqi="109"):
    return {"status": "ok", "data": {"aqi": aqi, "city": {"name": "Test station", "geo": [lat, lon]},
                                     "iaqi": {"pm25": {"v": 40}, "pm10": {"v": 70}}}}
 
 
def test_aqicn_accepts_station_near_city(monkeypatch):
    monkeypatch.setattr(C, "AQICN_TOKEN", "x")
    monkeypatch.setattr(C, "AQICN_STATION", "@11790")
    seen = {}
    monkeypatch.setattr(aqicn, "get_json", lambda url, params=None, **k: seen.setdefault("url", url) and _fake_feed(24.84, 67.01))
    out = aqicn.fetch_current()
    assert out["aq_aqi"] == 109.0 and out["aq_pm25"] == 40.0
    assert "@11790" in seen["url"]                      # the fixed station is used, not geo search
 
 
def test_aqicn_ignores_far_away_station(monkeypatch):
    monkeypatch.setattr(C, "AQICN_TOKEN", "x")
    monkeypatch.setattr(C, "AQICN_STATION", "")
    monkeypatch.setattr(aqicn, "get_json", lambda *a, **k: _fake_feed(23.0, 72.5))   # Ahmedabad
    assert aqicn.fetch_current() == {}                 # ~800 km away -> ignored
 
 
def test_aqicn_handles_dash_values_and_missing_token(monkeypatch):
    monkeypatch.setattr(C, "AQICN_TOKEN", "")
    assert aqicn.fetch_current() == {}
    monkeypatch.setattr(C, "AQICN_TOKEN", "x")
    monkeypatch.setattr(C, "AQICN_STATION", "")
    monkeypatch.setattr(aqicn, "get_json", lambda *a, **k: _fake_feed(24.86, 67.01, aqi="-"))
    assert aqicn.fetch_current()["aq_aqi"] is None
 
 
class _Resp:
    def __init__(self, code, payload=None, text=""):
        self.status_code, self._p, self.text = code, payload or {}, text
 
    def json(self):
        return self._p
 
 
def test_llm_discovers_a_working_model_after_404(env, monkeypatch):
    monkeypatch.setattr(C, "GROQ_API_KEY", "k")
    monkeypatch.setattr(L.time, "sleep", lambda s: None)
    ok = {"choices": [{"message": {"content": "hello world"}}]}
 
    def fake_post(url, headers=None, json=None, timeout=None):
        return _Resp(200, ok) if json["model"] == "new-llama" else _Resp(404, text="model does not exist")
 
    monkeypatch.setattr(L.requests, "post", fake_post)
    monkeypatch.setattr(L.requests, "get", lambda *a, **k: _Resp(200, {"data": [
        {"id": "whisper-large"}, {"id": "new-llama"}, {"id": "old-guard"}]}))
    rl = RunLog(get_store())
    res = L.LLMClient(rl, models=["retired-model"]).chat("t", "t", "s", "u")
    assert res.ok and res.model == "new-llama"
    assert len(rl.buf[C.FG_FAILURES]) >= 1             # the 404 was still logged as a failure
