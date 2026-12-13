"""Load the Brain model when a student opens the course assistant, so the first question does not wait ~15 s.

POST /api/warmup (app.py) calls `WARMUP.request(session_id)` and answers at once; the work runs in the
background: one GET of Ollama's /api/ps on the Brain's own endpoint and, only when it lists no model at
all, one generate request with an empty prompt. Ollama answers an empty prompt by loading the model and
returning (done_reason "load"); nothing is generated, and num_predict 1 only keeps it that way should a
server version start generating. keep_alive is not sent, so the server's own idle timer applies: a
model that is already loaded is not touched (its idle timer is not reset) and unloads after its usual idle
time. A list with other models is UNKNOWN (an alias or another tag spelling): nothing is loaded then.

Limits, so page views cannot keep the model loaded or flood the endpoint:
- at most one warm-up runs at a time;
- a load is sent at most once per LOAD_COOLDOWN_SEC across all sessions;
- a check (/api/ps only) starts at most once per CHECK_COOLDOWN_SEC;
- a session counts as warmed once its request was accepted; a busy or throttled answer does not use it
  up, so the page may ask again next time it is shown.
Someone opening the page with a new session every minute can still load the model right after each
unload: the cost is the model staying loaded, bounded by one load per minute. A per-address limit belongs
in the gateway if that happens.

A non-Ollama endpoint, a failed check or a failed load only log; nothing here can fail a request.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable

import httpx

from utils import ollama_state as ollama

logger = logging.getLogger(__name__)

LOAD_COOLDOWN_SEC = 60.0
CHECK_COOLDOWN_SEC = 10.0
LOAD_TIMEOUT_SEC = 120.0      # loading the Brain takes ~16 s and its endpoint may serve one request at a time
_SESSIONS_MAX = 10_000        # remembered session ids, oldest dropped first

ACCEPTED, ALREADY, THROTTLED, BUSY = "accepted", "already", "throttled", "busy"


async def _load(base_url: str, model: str, api_key: str | None) -> str:
    """One generate request with an empty prompt, which only loads the model: "loaded", "failed" or "skipped"."""
    url = ollama.native_url(base_url, "/api/generate")
    if not url:
        return "skipped"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    body = {"model": model, "prompt": "", "stream": False, "options": {"num_predict": 1}}
    try:
        async with httpx.AsyncClient(timeout=LOAD_TIMEOUT_SEC) as client:
            resp = await client.post(url, json=body, headers=headers)
        return "loaded" if resp.status_code == 200 else "failed"
    except Exception as e:  # noqa: BLE001 - the kind only; the result is logged by the caller
        logger.debug("brain warmup load failed (%s)", type(e).__name__)
        return "failed"


class Warmup:
    def __init__(self, base_url: str, model: str | None, api_key: str | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 check: Callable[..., Awaitable[str]] | None = None,
                 load: Callable[..., Awaitable[str]] | None = None):
        self.base_url, self.model, self.api_key = base_url, model, api_key
        self.clock = clock
        # looked up at call time, so patching ollama_state.brain_state / _load reaches the default
        self.check = check or (lambda *a: ollama.brain_state(*a))
        self.load = load or (lambda *a: _load(*a))
        self.sessions: OrderedDict[str, None] = OrderedDict()
        self.last_check: float | None = None
        self.last_load: float | None = None
        self.task: asyncio.Task | None = None

    def request(self, session_id: str) -> str:
        """Start a warm-up in the background when allowed; the status says what happened."""
        if session_id in self.sessions:
            return ALREADY
        if self.task is not None and not self.task.done():
            return BUSY
        now = self.clock()
        if self.last_check is not None and now - self.last_check < CHECK_COOLDOWN_SEC:
            return THROTTLED
        self.last_check = now
        self.sessions[session_id] = None
        while len(self.sessions) > _SESSIONS_MAX:
            self.sessions.popitem(last=False)
        self.task = asyncio.get_running_loop().create_task(self._run())
        return ACCEPTED

    async def _run(self) -> str:
        started = self.clock()
        state = await self.check(self.base_url, self.model, self.api_key)
        result = "not_needed" if state == ollama.LOADED else "unknown"
        if state == ollama.COLD and self.model:
            now = self.clock()
            if self.last_load is not None and now - self.last_load < LOAD_COOLDOWN_SEC:
                result = "load_throttled"
            else:
                self.last_load = now
                result = await self.load(self.base_url, self.model, self.api_key)
        logger.info("brain warmup", extra={"brain_state": state, "warmup_result": result,
                                           "warmup_sec": round(self.clock() - started, 2)})
        return result


def _default() -> Warmup:
    from paths import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL

    return Warmup(OPENAI_BASE_URL, OPENAI_MODEL, OPENAI_API_KEY)


WARMUP = _default()
