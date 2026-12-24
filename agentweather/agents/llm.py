"""LLM client (Groq, OpenAI-compatible) with retries, model fallback and FULL call logging.
 
Every attempt writes a row to `agent_call_log` (prompt, response, latency, status) and every failed
attempt additionally to `failure_log`. If all attempts fail the caller receives ok=False and must
use its hard-coded fallback - so the system never depends on the LLM being up.
"""
from __future__ import annotations
 
import json
import re
import time
from dataclasses import dataclass
 
import requests
 
from .. import config as C
from .logs import RunLog, uid, utcnow
 
URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS_URL = "https://api.groq.com/openai/v1/models"
_SKIP = ("whisper", "guard", "tts", "vision", "embed", "prompt", "orpheus", "playai", "compound", "safeguard")
 
 
@dataclass
class LLMResult:
    ok: bool
    text: str = ""
    model: str = ""
    latency_ms: int = 0
    error: str = ""
 
 
class LLMClient:
    def __init__(self, run_log: RunLog, models: list[str] | None = None, timeout: int = 30, retries: int = 2):
        self.run_log = run_log
        self.models = models or [m for m in (C.GROQ_MODEL, C.GROQ_FALLBACK_MODEL) if m]
        self.timeout, self.retries = timeout, retries
        self._discovered = False
 
    def _discover_models(self) -> list[str]:
        """Groq retires models from time to time (HTTP 404 'model does not exist'). Ask Groq which chat
        models this key can use right now and try them - so the agents keep working without a code change."""
        self._discovered = True
        try:
            r = requests.get(MODELS_URL, headers={"Authorization": f"Bearer {C.GROQ_API_KEY}"}, timeout=15)
            ids = [m["id"] for m in r.json().get("data", []) if m.get("active", True)]
        except Exception:
            return []
        chat = [i for i in ids if not any(k in i.lower() for k in _SKIP)]
        chat.sort(key=lambda i: (0 if "llama" in i.lower() else 1, i))   # prefer llama chat models
        return chat[:3]
 
    def _log_call(self, agent, purpose, model, prompt, response, latency_ms, status, http_status=None, error="", attempt=1):
        self.run_log.add(C.FG_LLM_CALLS, call_id=uid(), logged_at=utcnow(), agent=agent, purpose=purpose,
                         model=model, prompt=prompt[:6000], response_text=response[:6000], latency_ms=int(latency_ms),
                         call_status=status, http_status=int(http_status or 0), error_message=error[:500], attempt=attempt)
 
    def chat(self, agent: str, purpose: str, system: str, user: str, json_mode: bool = False,
             temperature: float = 0.3, max_tokens: int = 900) -> LLMResult:
        prompt = f"[system]\n{system}\n[user]\n{user}"
        if not C.GROQ_API_KEY:
            self._log_call(agent, purpose, "-", prompt, "", 0, "skipped_no_api_key")
            self.run_log.failure(agent, "llm", "no_api_key", "GROQ_API_KEY is not set - using fallback text")
            return LLMResult(False, error="no_api_key")
        last_err = ""
        queue, i = list(dict.fromkeys(self.models)), 0
        while i < len(queue):
            model = queue[i]
            i += 1
            for attempt in range(1, self.retries + 1):
                body = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
                if model.startswith("openai/gpt-oss"):   # reasoning models: keep thinking short, leave room to answer
                    body.update(reasoning_effort="low", max_tokens=max_tokens + 1000)
                if json_mode:
                    body["response_format"] = {"type": "json_object"}
                t0 = time.time()
                try:
                    r = requests.post(URL, headers={"Authorization": f"Bearer {C.GROQ_API_KEY}"}, json=body,
                                      timeout=self.timeout)
                    ms = (time.time() - t0) * 1000
                    if r.status_code == 200:
                        text = r.json()["choices"][0]["message"]["content"] or ""
                        if text.strip():
                            self._log_call(agent, purpose, model, prompt, text, ms, "success", 200, attempt=attempt)
                            return LLMResult(True, text.strip(), model, int(ms))
                        status, last_err = "empty_response", "empty response"
                    else:
                        status = "rate_limited" if r.status_code == 429 else "http_error"
                        last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                    self._log_call(agent, purpose, model, prompt, "", ms, status, r.status_code, last_err, attempt)
                    self.run_log.failure(agent, "llm", status, last_err, model,
                                         "retry" if attempt < self.retries else "next model / template fallback")
                    if r.status_code == 404 and not self._discovered:       # model retired -> find working ones
                        queue += [m for m in self._discover_models() if m not in queue]
                    if r.status_code in (400, 401, 403, 404):               # retrying the same model cannot help
                        break
                except requests.Timeout:
                    last_err = f"timeout after {self.timeout}s"
                    self._log_call(agent, purpose, model, prompt, "", (time.time() - t0) * 1000, "timeout", error=last_err, attempt=attempt)
                    self.run_log.failure(agent, "llm", "timeout", last_err, model)
                except Exception as exc:
                    last_err = repr(exc)
                    self._log_call(agent, purpose, model, prompt, "", (time.time() - t0) * 1000, "exception", error=last_err, attempt=attempt)
                    self.run_log.failure(agent, "llm", "exception", last_err, model)
                time.sleep(2 * attempt)
        return LLMResult(False, error=last_err or "all models failed")
 
 
def extract_json(text: str):
    """LLMs sometimes wrap JSON in prose or ``` fences - pull out the first JSON object."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
