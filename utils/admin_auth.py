"""ADMIN_TOKEN check shared by every /api/admin/... route (session transcripts, guestbook moderation).

The token travels in the X-Admin-Token header only (never a query string: those end up in access
logs). Compared with hmac.compare_digest. ADMIN_TOKEN unset or shorter than 32 characters: every
admin call is refused, so a forgotten .env never opens the admin page.

Failed attempts are limited: per client (X-Real-IP set by our nginx, else the socket peer) at most
FAIL_LIMIT failures per FAIL_WINDOW_SEC, and all clients together at most GLOBAL_FAIL_LIMIT; past that a wrong token gets
429 until the window passes. The right token always passes (behind the tunnel every visitor shares
one address, so a lockout would let anyone lock the admins out); with a 48-hex token guessing is
not the risk the limit is for, it only slows a spray down and keeps the log quiet.
"""
from __future__ import annotations

import hmac
import logging
import os
import threading
import time
from collections import deque
from typing import Callable

from fastapi import HTTPException, Request

logger = logging.getLogger(__name__)

HEADER = "X-Admin-Token"
MIN_TOKEN_LEN = 32
FAIL_LIMIT = 5
GLOBAL_FAIL_LIMIT = 30
FAIL_WINDOW_SEC = 600.0


class FailureLimiter:
    def __init__(self, per_client: int = FAIL_LIMIT, overall: int = GLOBAL_FAIL_LIMIT,
                 window: float = FAIL_WINDOW_SEC, clock: Callable[[], float] = time.monotonic):
        self.per_client, self.overall, self.window, self.clock = per_client, overall, window, clock
        self._fails: dict[str, deque[float]] = {}
        self._all: deque[float] = deque()
        self._lock = threading.Lock()

    def _trim(self, q: deque[float], now: float) -> None:
        while q and now - q[0] > self.window:
            q.popleft()

    def blocked(self, client: str) -> bool:
        with self._lock:
            now = self.clock()
            self._trim(self._all, now)
            q = self._fails.get(client)
            if q is not None:
                self._trim(q, now)
                if not q:
                    del self._fails[client]
                    q = None
            return len(self._all) >= self.overall or (q is not None and len(q) >= self.per_client)

    def fail(self, client: str) -> None:
        with self._lock:
            now = self.clock()
            self._all.append(now)
            self._fails.setdefault(client, deque()).append(now)
            if len(self._fails) > 10000:          # bound memory under a spray of fake addresses
                self._fails.clear()


_limiter = FailureLimiter()


def client_key(request: Request) -> str:
    real = request.headers.get("x-real-ip", "").strip()
    if real:
        return real[:64]
    return request.client.host if request.client else "unknown"


def configured_token() -> str:
    token = os.getenv("ADMIN_TOKEN", "").strip()
    return token if len(token) >= MIN_TOKEN_LEN else ""


def check_token(presented: str | None, expected: str) -> bool:
    if not expected or not presented:
        return False
    return hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8"))


def require_admin(request: Request) -> None:
    """FastAPI dependency: 403 on a wrong or missing token, 429 while failures are over the limit."""
    verify(request, _limiter)


def verify(request: Request, limiter: FailureLimiter) -> None:
    """The right token always passes, so wrong guesses cannot lock the admins out (all visitors share
    one client key behind the tunnel); a wrong token is refused with 429 while over the limit."""
    if check_token(request.headers.get(HEADER), configured_token()):
        return
    client = client_key(request)
    if limiter.blocked(client):
        raise HTTPException(status_code=429, detail="嘗試次數過多，請稍後再試。")
    limiter.fail(client)
    logger.warning("admin auth failed")
    raise HTTPException(status_code=403, detail="權限不足。")
