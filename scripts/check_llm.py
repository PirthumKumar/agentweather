"""Ask the LLM one short question about the newest stored weather and print the answer."""
from agentweather import config as C
from agentweather.agents.llm import LLMClient
from agentweather.agents.logs import RunLog
from agentweather.storage import get_store

store = get_store()
row = store.read(C.FG_FEATURES).iloc[-1]
facts = f"time (UTC) {row.ts}, temperature {row.temp:.1f} C, humidity {row.humidity:.0f} %, US AQI {row.aqi:.0f}"
run_log = RunLog(store)
res = LLMClient(run_log).chat("report_agent", "health_check", "Answer in one short sentence using only the data.",
                              f"Summarise the current weather in {C.CITY_NAME}: {facts}")
run_log.flush()
print("DATA :", facts)
print("MODEL:", res.model)
print("REPLY:", res.text)
assert res.ok, f"LLM failed: {res.error}"
print("PASS: the LLM works")
