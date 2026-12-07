"""The planner's one endpoint: at most PLANNER_MAX_CONCURRENT calls at once, a busy error otherwise.

The planner is qwen on a shared llama.cpp server (4 slots, used by others too). Decided 2026/12/07: no
second endpoint, and no search on the raw sentence when the planner fails. So:

- A request waits up to PLANNER_QUEUE_WAIT seconds for one of the PLANNER_MAX_CONCURRENT slots.
  No slot by then: PlannerBusy (queue_full). PLANNER_MAX_QUEUE requests already waiting: PlannerBusy
  (queue_limit) at once. Each waiting request holds a thread of asyncio's default executor (sync tools
  run there), which also serves app.py's to_thread calls; the cap keeps a burst from taking it all.
- qwen does not answer within PLANNER_TIMEOUT, or answers 429 / 503: PlannerBusy. The server is loaded.
- Connection error after one retry, another HTTP error, or a reply without a JSON object: PlannerUnavailable.
- The answer is over (the student pressed stop, L2 timed out) while the request waits: PlannerCancelled,
  and nothing is sent. Cancelling the answer task does not stop the tool thread, so the wait checks
  observability.context.answer_over every _POLL_SEC; a request already at qwen cannot be called back.

Both carry failure_code (planner_busy / planner_unavailable) and user_message. retrieve_tool lets
them through, LangGraph's ToolNode passes them on, and harness.describe_failure turns them into an
AgentFailure: the student sees 系統忙碌中 with the request id, the log has the code and the kind.

Only the code, the kind and the time are logged, never the question and never the host: the planner host's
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
    """The planner gave no reading of the sentence. kind: queue_full, queue_limit, timeout, connection,
    http_<code>, bad_json, error or answer_over; it and the seconds go to the log, never to the student."""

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


class PlannerCancelled(PlannerFailure):
    """The answer ended while the request waited for a slot; nobody reads the result."""

    failure_code = "planner_cancelled"
    user_message = BUSY_MESSAGE


_BUSY_KINDS = frozenset({"timeout", "http_429", "http_503"})
_POLL_SEC = 0.2


def _answer_over() -> threading.Event | None:
    try:
        from observability import context
    except ImportError:     # course_search used outside the app
        return None
    return context.answer_over.get()


def _iso(t: float | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


class PlannerGate:
    def __init__(self, model: str, *, max_concurrent: int = 2, queue_wait: float = 15.0, max_queue: int = 20,
                 chat_fn: Callable | None = None, wall: Callable[[], float] = time.time):
        self.model, self.max_concurrent, self.queue_wait = model, max_concurrent, queue_wait
        self.max_queue = max_queue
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
        over = _answer_over()
        got = self._slots.acquire(blocking=False)
        if not got:
            with self._lock:
                full = self._waiting >= self.max_queue
                if not full:
                    self._waiting += 1
            if full:
                raise self._failed(PlannerBusy, "queue_limit", t0)
            try:
                got = self._wait_for_slot(t0, over)
            finally:
                with self._lock:
                    self._waiting -= 1
            if not got:
                if over is not None and over.is_set():
                    raise self._cancelled(t0)
                raise self._failed(PlannerBusy, "queue_full", t0)
        if over is not None and over.is_set():     # the slot came after the answer ended
            self._slots.release()
            raise self._cancelled(t0)
        with self._lock:
            self._in_flight += 1
        try:
            res = self._call(model or self.model, messages, fmt)
        finally:
            with self._lock:
                self._in_flight -= 1
            self._slots.release()
        if res.kind in _BUSY_KINDS:
            raise self._failed(PlannerBusy, res.kind, t0)
        if res.kind:
            raise self._failed(PlannerUnavailable, res.kind, t0)
        if parse_json_object(res.content) is None:
            raise self._failed(PlannerUnavailable, "bad_json", t0)
        return res

    def _wait_for_slot(self, t0: float, over: threading.Event | None) -> bool:
        """Wait up to queue_wait for a slot, in steps of _POLL_SEC so that a finished answer is noticed."""
        deadline = t0 + self.queue_wait
        while True:
            if over is not None and over.is_set():
                return False
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            if self._slots.acquire(timeout=min(left, _POLL_SEC)):
                return True

    def _call(self, model: str, messages, fmt) -> ChatResult:
        t0 = time.monotonic()
        try:
            return self.chat_fn(model, messages, fmt=fmt)
        except Exception as e:  # noqa: BLE001 - a bug in the client is one more failed call
            # only the class: the message can hold the URL or the question (p16 LOW-2)
            logger.error("planner call raised %s (a bug in the client)", type(e).__name__)
            return ChatResult("", [], time.monotonic() - t0, 0, 0, 0, error=type(e).__name__, kind="error")

    def _cancelled(self, t0: float) -> PlannerCancelled:
        exc = PlannerCancelled("answer_over", time.monotonic() - t0)
        logger.info("planner request dropped: the answer ended while it waited for a slot (%.1fs)", exc.seconds)
        return exc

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
                    "waiting": self._waiting, "max_queue": self.max_queue, "queue_wait": self.queue_wait,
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
                                    queue_wait=P.PLANNER_QUEUE_WAIT, max_queue=P.PLANNER_MAX_QUEUE)
    return _gate
