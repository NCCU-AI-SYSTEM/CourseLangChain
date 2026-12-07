"""Skip a failing backend for a while after it failed several times in a row.

Moved out of tools/retrieve.py so the planner's endpoint router (course_search.planner_route) can use
the same rule as the GPU / CPU search fallback.
"""
from __future__ import annotations

import logging
import threading
import time

logger = logging.getLogger(__name__)


def iso(t: float | None) -> str | None:
    from datetime import datetime

    return None if t is None else datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


class Cooldown:
    """After `after` runtime failures in a row, skip this engine for `seconds`; then let one
    request try it (the others keep skipping it for one more period while it does).

    tools/retrieve.py guards the GPU engine (skipped: the CPU engine answers) and the CPU engine
    (skipped: unavailable) with one each; course_search/planner_route.py guards the primary planner
    endpoint (skipped: the fallback endpoint answers). A GPU that keeps running out of memory, or a
    planner endpoint that keeps timing out, then does not cost every request a failed attempt. seconds=0 turns this off. A success
    resets the count. Logs the start (in the caller's warning), the end and the recovery (info);
    skipped requests only at debug. clock drives the logic (monotonic); wall only stamps the times
    status() reports.
    """

    def __init__(self, after: int, seconds: float, clock=time.monotonic, wall=time.time, name: str = "gpu",
                 log: logging.Logger | None = None):
        self.after, self.seconds, self.clock, self.wall, self.name = after, seconds, clock, wall, name
        self.log = log or logger
        self.failures, self.until, self.until_wall, self.skipped = 0, 0.0, None, 0
        self.last_kind, self.last_failure_at = None, None
        self._lock = threading.Lock()

    def _tripped(self) -> bool:
        return self.seconds > 0 and self.failures >= self.after

    def acquire(self) -> bool:
        """True: try this engine. False: cooling down, skip it."""
        with self._lock:
            if not self._tripped():
                return True
            now = self.clock()
            if now < self.until:
                self.skipped += 1
                return False
            # Cooldown over. This caller probes; pushing `until` on keeps the others off meanwhile,
            # and if the probe ends without a verdict (a code bug), it is tried again one period later.
            self.log.info("%s cooldown over after skipping it for %d requests; trying it", self.name, self.skipped)
            self.until, self.until_wall, self.skipped = now + self.seconds, self.wall() + self.seconds, 0
            return True

    def failed(self, kind: str) -> bool:
        """Count a runtime failure; True when this one starts a cooldown."""
        with self._lock:
            self.failures += 1
            self.last_kind, self.last_failure_at = kind, self.wall()
            if not self._tripped():
                return False
            self.until, self.until_wall, self.skipped = self.clock() + self.seconds, self.wall() + self.seconds, 0
            return True

    def state(self) -> str:
        """For the failure warning: failures=n/N, or that this failure started a cooldown."""
        return (f"cooldown started for {self.seconds:g}s" if self._tripped()
                else f"failures={self.failures}/{self.after}")

    def succeeded(self) -> None:
        with self._lock:
            if self.failures:
                self.log.info("%s recovered after %d runtime failures", self.name, self.failures)
            self.failures, self.until, self.until_wall, self.skipped = 0, 0.0, None, 0

    def status(self) -> dict:
        """For /api/health: no question text and no exception message, only the kind and times."""
        with self._lock:
            cooling = self._tripped() and self.clock() < self.until
            return {"in_cooldown": cooling, "cooldown_until": iso(self.until_wall) if cooling else None,
                    "failures": self.failures, "fallback_after": self.after, "cooldown_seconds": self.seconds,
                    "last_failure_kind": self.last_kind, "last_failure_at": iso(self.last_failure_at)}
