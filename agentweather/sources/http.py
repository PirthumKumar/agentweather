"""Tiny HTTP helper with retries - API downtime must never crash the pipeline."""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

import requests

log = logging.getLogger(__name__)

# One pooled session for the whole process: keeps TCP connections alive across
# the many chunked requests a backfill makes instead of re-handshaking every time.
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "agentweather/1.0"})


def get_json(
    url: str,
    params: Optional[dict] = None,
    retries: int = 3,
    timeout: int = 20,
    backoff: float = 1.0,
    cap: float = 60.0,
) -> Optional[Any]:
    """GET *url* and return the parsed JSON, or ``None`` if every attempt fails.

    A slow or down API never raises - the caller decides what to do with
    ``None`` (skip the source, fall back to another one, ...).
    """
    host = url.split("://", 1)[-1].split("/", 1)[0]
    last_exc: Optional[BaseException] = None
    for attempt in range(1, retries + 1):
        try:
            r = SESSION.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            log.warning("GET %s -> HTTP %s (attempt %s/%s)", host, r.status_code, attempt, retries)
        except requests.RequestException as exc:
            last_exc = exc
            log.warning("GET %s failed: %s (attempt %s/%s)", host, exc, attempt, retries)
        if attempt < retries:
            delay = min(backoff * (2 ** (attempt - 1)), cap)
            time.sleep(delay)
    log.warning("GET %s gave up after %s attempts (%s)", host, retries, last_exc)
    return None
