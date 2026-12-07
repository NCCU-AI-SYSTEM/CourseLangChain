"""Which endpoint answers the planner: the primary, or the fallback when the primary cannot.

Configuration A (2026/12/07): the primary is qwen on <cslab> (llama.cpp, 4 slots shared with other
users), the fallback e4b on nccu-ollama. The planner's reply is needed before the search can start,
so a request the primary cannot answer is sent to the fallback straight away:

- failure: timeout, HTTP error, refused connection, or a reply without a JSON object. Counted by
  a Cooldown: PLANNER_COOLDOWN_AFTER in a row and the primary is skipped for PLANNER_COOLDOWN
  seconds, so an endpoint that is down does not cost every request PLANNER_TIMEOUT seconds.
- busy: PLANNER_MAX_CONCURRENT requests are already at the primary. The request waits up to
  PLANNER_QUEUE_WAIT seconds for a slot, then goes to the fallback. Waiting longer would add the
  primary's whole answer time (p50 2.6 s) to a request the fallback answers now; not waiting at
  all would send to e4b a request that a slot freeing a moment later could have taken. Busy is load,
  not a broken endpoint, so it does not count toward the cooldown.

Without a fallback (PLANNER_FALLBACK_MODEL empty) there is one endpoint, as before: no cooldown
(nothing else could answer) and a full primary is waited for up to PLANNER_TIMEOUT.

Only the route, the reason and the time are logged, never the question and never the host:
<cslab>'s name stays out of the logs, /api/health and error reports.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

from course_search import llm
from course_search.cooldown import Cooldown, iso
from course_search.llm import ChatResult, parse_json_object

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Endpoint:
    name: str           # primary | fallback
    model: str
    base_url: str
    api_key: str
    extra: dict
    timeout: float


@dataclass(frozen=True)
class Routed:
    result: ChatResult
    route: str          # primary | fallback | failed (nothing answered)
    reason: str         # ok, or why the primary did not answer: cooldown, busy, timeout, http_<code>, ...
    seconds: float      # the whole call, both endpoints and the wait for a slot included


def has_json(content: str) -> bool:
    return parse_json_object(content) is not None


class PlannerRouter:
    def __init__(self, primary: Endpoint, fallback: Endpoint | None = None, *, max_concurrent: int = 2,
                 queue_wait: float = 1.0, cooldown: Cooldown | None = None, chat_fn: Callable | None = None,
                 wall: Callable[[], float] = time.time):
        self.primary, self.fallback = primary, fallback
        self.max_concurrent, self.queue_wait = max_concurrent, queue_wait
        self.cooldown = cooldown or Cooldown(3, 60, name="planner primary", log=logger)
        self.chat_fn = chat_fn or llm.chat
        self.wall = wall
        self._slots = threading.BoundedSemaphore(max_concurrent)
        self._lock = threading.Lock()
        self._in_flight = 0
        self._served = {"primary": 0, "fallback": 0, "failed": 0}
        self._last_fallback_at: float | None = None
        self._last_fallback_reason: str | None = None

    # ── one request ──────────────────────────────────────────────────────────

    def chat(self, messages: list[dict], *, fmt: dict | str | None = None, model: str | None = None,
             valid: Callable[[str], bool] = has_json) -> Routed:
        """model overrides the primary's model (CourseSearch.planner_model); the fallback keeps its own."""
        t0 = time.monotonic()
        res, reason = self._try_primary(messages, fmt, model or self.primary.model, valid)
        if reason == "ok":
            return self._done(res, "primary", reason, t0)
        if self.fallback is None:
            return self._done(res, "failed", reason, t0)
        fb = self._call(self.fallback, self.fallback.model, messages, fmt)
        fb_kind = fb.kind or ("" if valid(fb.content) else "bad_json")
        if fb_kind:
            failed = ChatResult("", [], fb.seconds, 0, 0, 0, error=f"primary {reason}; fallback {fb_kind}",
                                kind=fb_kind)
            return self._done(failed, "failed", reason, t0)
        return self._done(fb, "fallback", reason, t0)

    def _try_primary(self, messages, fmt, model, valid) -> tuple[ChatResult | None, str]:
        """(reply, "ok") or (reply or None, why the primary did not answer)."""
        if self.fallback is not None and not self.cooldown.acquire():
            return None, "cooldown"
        # A probe at the end of a cooldown that then finds no free slot gives no verdict; the Cooldown
        # lets the next probe through one period later (see Cooldown.acquire).
        wait = self.queue_wait if self.fallback is not None else self.primary.timeout
        if not self._slots.acquire(timeout=wait):
            return None, "busy"
        with self._lock:
            self._in_flight += 1
        try:
            res = self._call(self.primary, model, messages, fmt)
        finally:
            with self._lock:
                self._in_flight -= 1
            self._slots.release()
        kind = res.kind or ("" if valid(res.content) else "bad_json")
        if not kind:
            self.cooldown.succeeded()
            return res, "ok"
        if self.fallback is not None:
            self.cooldown.failed(kind)
            logger.warning("planner primary failed (%s) after %.1fs; %s", kind, res.seconds, self.cooldown.state())
        return res, kind

    def _call(self, ep: Endpoint, model: str, messages, fmt) -> ChatResult:
        t0 = time.monotonic()
        try:
            return self.chat_fn(model, messages, fmt=fmt, timeout=ep.timeout, base_url=ep.base_url,
                                api_key=ep.api_key, extra=ep.extra)
        except Exception as e:  # noqa: BLE001 - a bug in the client is one more failed attempt
            logger.error("planner %s call raised %s", ep.name, type(e).__name__, exc_info=e)
            return ChatResult("", [], time.monotonic() - t0, 0, 0, 0, error=type(e).__name__, kind="error")

    def _done(self, res: ChatResult | None, route: str, reason: str, t0: float) -> Routed:
        seconds = time.monotonic() - t0
        if res is None:     # skipped primary, no fallback: cannot happen (no fallback means no skip)
            res = ChatResult("", [], seconds, 0, 0, 0, error=f"primary {reason}", kind=reason)
        with self._lock:
            self._served[route] += 1
            if route != "primary":
                self._last_fallback_at, self._last_fallback_reason = self.wall(), reason
        _tag(route, reason)
        if route == "primary":
            logger.debug("planner route=primary reason=ok seconds=%.2f", seconds)
        elif reason == "cooldown":
            logger.debug("planner route=%s reason=cooldown seconds=%.2f", route, seconds)
        else:
            logger.info("planner route=%s reason=%s seconds=%.2f", route, reason, seconds)
        return Routed(res, route, reason, seconds)

    # ── /api/health ──────────────────────────────────────────────────────────

    def status(self) -> dict:
        """Models and counts only: no base URL, no key, no host name."""
        cd = self.cooldown.status()
        with self._lock:
            served, in_flight = dict(self._served), self._in_flight
            last_at, last_reason = self._last_fallback_at, self._last_fallback_reason
        route = "fallback" if self.fallback is not None and cd["in_cooldown"] else "primary"
        return {"route": route, "primary_model": self.primary.model,
                "fallback_model": self.fallback.model if self.fallback else None,
                "max_concurrent": self.max_concurrent, "in_flight": in_flight, "queue_wait": self.queue_wait,
                "primary": cd, "served": served,
                "last_fallback_at": iso(last_at), "last_fallback_reason": last_reason}


def _tag(route: str, reason: str) -> None:
    """Into this request's log fields and error tags (observability.context), next to request_id."""
    try:
        from observability import context
    except ImportError:     # course_search used outside the app
        return
    context.planner_route.set(route)
    context.planner_reason.set(reason)


def from_settings() -> PlannerRouter:
    import paths as P

    primary = Endpoint("primary", P.PLANNER_MODEL, P.PLANNER_BASE_URL, P.PLANNER_API_KEY, P.PLANNER_EXTRA,
                       P.PLANNER_TIMEOUT)
    fallback = (Endpoint("fallback", P.PLANNER_FALLBACK_MODEL, P.PLANNER_FALLBACK_BASE_URL,
                         P.PLANNER_FALLBACK_API_KEY, P.PLANNER_FALLBACK_EXTRA, P.PLANNER_FALLBACK_TIMEOUT)
                if P.PLANNER_FALLBACK_MODEL else None)
    return PlannerRouter(primary, fallback, max_concurrent=P.PLANNER_MAX_CONCURRENT,
                         queue_wait=P.PLANNER_QUEUE_WAIT,
                         cooldown=Cooldown(P.PLANNER_COOLDOWN_AFTER, P.PLANNER_COOLDOWN, name="planner primary",
                                           log=logger))


_router: PlannerRouter | None = None
_router_lock = threading.Lock()


def get_router() -> PlannerRouter:
    global _router
    if _router is None:
        with _router_lock:
            if _router is None:
                _router = from_settings()
    return _router
