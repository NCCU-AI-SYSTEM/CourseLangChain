"""The planner's one endpoint: at most PLANNER_MAX_CONCURRENT calls at once, a busy error otherwise.

The planner is qwen on <cslab> (llama.cpp, 4 slots shared with other users). Decided 2026/12/07: no
second endpoint, and no search on the raw sentence when the planner fails. So:

- A request waits up to PLANNER_QUEUE_WAIT seconds for one of the PLANNER_MAX_CONCURRENT slots.
  No slot by then: PlannerBusy (queue_full).
- qwen does not answer within PLANNER_TIMEOUT: PlannerBusy (timeout). The server is loaded.
- Connection error after one retry, HTTP error, or a reply without a JSON object: PlannerUnavailable.

Both carry failure_code (planner_busy / planner_unavailable) and user_message. retrieve_tool lets
them through, LangGraph's ToolNode passes them on, and harness.describe_failure turns them into an
AgentFailure: the student sees 系統忙碌中 with the request id, the log has the code and the kind.

Only the code, the kind and the time are logged, never the question and never the host: <cslab>'s
name stays out of the logs, /api/health and error reports.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime
from typing import Callable

from course_search import llm
from course_search.llm import ChatResult, parse_json_object

logger = logging.getLogger(__name__)

BUSY_MESSAGE = "系統忙碌中，請稍後再試。"
UNAVAILABLE_MESSAGE = "課程查詢暫時無法使用，請稍後再試。"


class PlannerFailure(Exception):
    """The planner gave no reading of the sentence. kind: queue_full, timeout, connection, http_<code>,
    bad_json or error; it and the seconds go to the log, never to the student."""

    failure_code = "planner_unavailable"
    user_message = UNAVAILABLE_MESSAGE

    def __init__(self, kind: str, seconds: float):
        super().__init__(f"{self.failure_code} ({kind}) after {seconds:.1f}s")
        self.kind, self.seconds = kind, seconds


class PlannerBusy(PlannerFailure):
    failure_code = "planner_busy"
    user_message = BUSY_MESSAGE


class PlannerUnavailable(PlannerFailure):
    pass


def _iso(t: float | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


class PlannerGate:
    def __init__(self, model: str, *, max_concurrent: int = 2, queue_wait: float = 15.0,
                 chat_fn: Callable | None = None, wall: Callable[[], float] = time.time):
        self.model, self.max_concurrent, self.queue_wait = model, max_concurrent, queue_wait
        self.chat_fn = chat_fn or llm.chat
        self.wall = wall
        self._slots = threading.BoundedSemaphore(max_concurrent)
        self._lock = threading.Lock()
        self._in_flight = self._waiting = 0
        self._last_failure: dict | None = None

    def chat(self, messages: list[dict], *, fmt: dict | str | None = None, model: str | None = None) -> ChatResult:
        """The reply, which holds a JSON object; otherwise raises PlannerBusy or PlannerUnavailable.
        model overrides the gate's (CourseSearch.planner_model)."""
        t0 = time.monotonic()
        with self._lock:
            self._waiting += 1
        try:
            got = self._slots.acquire(timeout=self.queue_wait)
        finally:
            with self._lock:
                self._waiting -= 1
        if not got:
            raise self._failed(PlannerBusy, "queue_full", t0)
        with self._lock:
            self._in_flight += 1
        try:
            res = self._call(model or self.model, messages, fmt)
        finally:
            with self._lock:
                self._in_flight -= 1
            self._slots.release()
        if res.kind == "timeout":
            raise self._failed(PlannerBusy, "timeout", t0)
        if res.kind:
            raise self._failed(PlannerUnavailable, res.kind, t0)
        if parse_json_object(res.content) is None:
            raise self._failed(PlannerUnavailable, "bad_json", t0)
        return res

    def _call(self, model: str, messages, fmt) -> ChatResult:
        t0 = time.monotonic()
        try:
            return self.chat_fn(model, messages, fmt=fmt)
        except Exception as e:  # noqa: BLE001 - a bug in the client is one more failed call
            logger.error("planner call raised %s", type(e).__name__, exc_info=e)
            return ChatResult("", [], time.monotonic() - t0, 0, 0, 0, error=type(e).__name__, kind="error")

    def _failed(self, cls: type[PlannerFailure], kind: str, t0: float) -> PlannerFailure:
        exc = cls(kind, time.monotonic() - t0)
        with self._lock:
            self._last_failure = {"code": cls.failure_code, "kind": kind, "at": _iso(self.wall())}
        logger.warning("planner failed: %s", exc)
        return exc

    def status(self) -> dict:
        """For /api/health: the model and counts only, no base URL, no key, no host name."""
        with self._lock:
            return {"model": self.model, "max_concurrent": self.max_concurrent, "in_flight": self._in_flight,
                    "waiting": self._waiting, "queue_wait": self.queue_wait,
                    "last_failure": dict(self._last_failure) if self._last_failure else None}


_gate: PlannerGate | None = None
_gate_lock = threading.Lock()


def get_gate() -> PlannerGate:
    global _gate
    if _gate is None:
        with _gate_lock:
            if _gate is None:
                import paths as P

                _gate = PlannerGate(P.PLANNER_MODEL, max_concurrent=P.PLANNER_MAX_CONCURRENT,
                                    queue_wait=P.PLANNER_QUEUE_WAIT)
    return _gate
