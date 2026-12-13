"""At most ASK_MAX_CONCURRENT answers run the Brain at once; the rest wait in a first-in first-out queue.

The Brain on its Ollama server answers one request at a time (OLLAMA_NUM_PARALLEL=1). Without a gate, six
students asking at once all start, and Ollama serves them one after another anyway: each screen shows
"thinking" for a minute or more with no idea why. With the gate, /api/ask (app.py) tells a waiting student
how many people are ahead and about how long that takes (the `queue` SSE event, see main.py).

- `join()` gives a Ticket: running at once when a slot is free and nobody waits, otherwise queued. With
  ASK_MAX_QUEUE tickets already queued it raises QueueFull, and the student is told to try again later.
- `Ticket.finish()` gives the slot back or leaves the queue. app.py calls it in a `finally`, so a closed
  tab, the stop button, a lost connection, a timeout or an exception all free the slot. It is idempotent.
- The estimate is a moving average of the last HISTORY answers that ended normally (stopped and failed ones
  would pull it off). Without any, there is no estimate (eta_sec None) rather than a guess.

Everything here runs on the event loop thread, so no locks; `changed` wakes a waiting ticket whenever its
place in the queue or its state changes.
"""
from __future__ import annotations

import asyncio
import heapq
import math
import time
from collections import deque
from collections.abc import Callable

HISTORY = 5
# a running answer past the average still needs some time; never estimate less than this for it
MIN_REMAINING_SEC = 5.0

WAITING, RUNNING, DONE = "waiting", "running", "done"


class QueueFull(Exception):
    """ASK_MAX_QUEUE requests are already waiting."""


class Ticket:
    def __init__(self, gate: AskGate, state: str, now: float):
        self.gate = gate
        self.state = state
        self.joined_at = now
        self.started_at: float | None = now if state == RUNNING else None
        self.changed = asyncio.Event()

    @property
    def waiting(self) -> bool:
        return self.state == WAITING

    def ahead(self) -> int:
        """How many queued requests are before this one (0 = next in line). 0 once it runs."""
        return self.gate._ahead(self)

    def people_ahead(self) -> int:
        """What the screen says: answers running now plus the queued requests before this one. 0 once it runs."""
        return len(self.gate._running) + self.ahead() if self.state == WAITING else 0

    def eta_sec(self) -> int | None:
        """About how many seconds until this one starts; None without finished answers to go by."""
        return self.gate._eta(self)

    async def wait_change(self, timeout: float) -> None:
        """Return when the place in the queue or the state changes, or after timeout seconds.
        The caller clears `changed` before reading ahead(), so a change in between is not missed."""
        try:
            await asyncio.wait_for(self.changed.wait(), timeout)
        except TimeoutError:
            pass

    def finish(self, ok: bool = False) -> None:
        """Give the slot back or leave the queue; ok: the answer ended normally (counts for the estimate)."""
        self.gate._finish(self, ok)


class AskGate:
    def __init__(self, max_concurrent: int, max_queue: int, clock: Callable[[], float] = time.monotonic):
        if max_concurrent < 1 or max_queue < 0:
            raise ValueError("max_concurrent >= 1 and max_queue >= 0")
        self.max_concurrent, self.max_queue, self.clock = max_concurrent, max_queue, clock
        self._running: list[Ticket] = []
        self._waiting: deque[Ticket] = deque()
        self._durations: deque[float] = deque(maxlen=HISTORY)
        self.rejected = 0

    def join(self) -> Ticket:
        now = self.clock()
        if not self._waiting and len(self._running) < self.max_concurrent:
            ticket = Ticket(self, RUNNING, now)
            self._running.append(ticket)
            return ticket
        if len(self._waiting) >= self.max_queue:
            self.rejected += 1
            raise QueueFull
        ticket = Ticket(self, WAITING, now)
        self._waiting.append(ticket)
        return ticket

    def _finish(self, ticket: Ticket, ok: bool) -> None:
        if ticket.state == WAITING:
            self._waiting.remove(ticket)
        elif ticket.state == RUNNING:
            self._running.remove(ticket)
            if ok and ticket.started_at is not None:
                self._durations.append(self.clock() - ticket.started_at)
        else:
            return
        ticket.state = DONE
        self._promote()
        for t in self._waiting:      # everyone behind moved up, or the estimate changed
            t.changed.set()

    def _promote(self) -> None:
        now = self.clock()
        while self._waiting and len(self._running) < self.max_concurrent:
            ticket = self._waiting.popleft()
            ticket.state, ticket.started_at = RUNNING, now
            self._running.append(ticket)
            ticket.changed.set()

    def _ahead(self, ticket: Ticket) -> int:
        if ticket.state != WAITING:
            return 0
        return self._waiting.index(ticket)

    def average_sec(self) -> float | None:
        return sum(self._durations) / len(self._durations) if self._durations else None

    def _eta(self, ticket: Ticket) -> int | None:
        """Seconds until each slot frees, assuming every answer takes the average: the running ones have
        their elapsed time taken off, each request ahead takes the earliest free slot for one average."""
        avg = self.average_sec()
        if avg is None or ticket.state != WAITING:
            return None
        now = self.clock()
        slots = [max(avg - (now - t.started_at), MIN_REMAINING_SEC) for t in self._running
                 if t.started_at is not None]
        slots += [0.0] * (self.max_concurrent - len(slots))
        heapq.heapify(slots)
        for _ in range(self._ahead(ticket)):
            heapq.heappush(slots, heapq.heappop(slots) + avg)
        return round_eta(slots[0])

    def status(self) -> dict:
        """For /api/health: counts and the average only."""
        avg = self.average_sec()
        return {"max_concurrent": self.max_concurrent, "max_queue": self.max_queue,
                "running": len(self._running), "waiting": len(self._waiting),
                "average_sec": round(avg, 1) if avg is not None else None, "rejected": self.rejected}


def round_eta(sec: float) -> int:
    """Whole seconds, rounded up; past 10 s to the next multiple of 5 (the screen says 約 X 秒)."""
    sec = max(1, math.ceil(sec))
    return sec if sec < 10 else int(math.ceil(sec / 5) * 5)


_gate: AskGate | None = None


def get_gate() -> AskGate:
    global _gate
    if _gate is None:
        import paths as P

        _gate = AskGate(P.ASK_MAX_CONCURRENT, P.ASK_MAX_QUEUE)
    return _gate
