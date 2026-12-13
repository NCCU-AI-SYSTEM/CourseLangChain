"""Session transcripts: the game assistant's write endpoint, and the admin read API.

  GET  /api/session-log/status                 {enabled}: the front end shows the notice line only when on
  POST /api/session-log/assistant              one finished turn of the game assistant (front end posts it)
  GET  /api/admin/sessions?assistant=&date=    session list (X-Admin-Token)
  GET  /api/admin/sessions/{assistant}/{key}   one session's turns in time order (X-Admin-Token)

The write endpoint is public (the visitor's browser calls it), so it only takes this one shape:
body at most MAX_BODY bytes, unknown fields refused, strings capped, source URLs http(s) only,
and rate limited per session, per client and overall. Storage and privacy rules: utils/session_log.py.
"""
from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from collections import deque
from typing import Any, Callable

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from utils import session_log
from utils.admin_auth import require_admin

router = APIRouter()

MAX_BODY = 48 * 1024
_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
_URL = re.compile(r"^https?://[^\s<>\"']{1,500}$", re.IGNORECASE)


class RateLimiter:
    """Sliding-window counters: per key and overall."""

    def __init__(self, per_key: int, overall: int, window: float, clock: Callable[[], float] = time.monotonic):
        self.per_key, self.overall, self.window, self.clock = per_key, overall, window, clock
        self._keys: dict[str, deque[float]] = {}
        self._all: deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self, *keys: str) -> bool:
        with self._lock:
            now = self.clock()
            while self._all and now - self._all[0] > self.window:
                self._all.popleft()
            queues = []
            for key in keys:
                q = self._keys.setdefault(key, deque())
                while q and now - q[0] > self.window:
                    q.popleft()
                queues.append(q)
            if len(self._all) >= self.overall or any(len(q) >= self.per_key for q in queues):
                return False
            self._all.append(now)
            for q in queues:
                q.append(now)
            if len(self._keys) > 20000:
                self._keys = {k: q for k, q in self._keys.items() if q}
            return True


# A game turn takes several seconds; 20 a minute per session is far above a real visitor. No per-client
# key: behind the tunnel every visitor has the same address. The overall cap bounds disk use together
# with session_log's daily byte cap.
_write_limiter = RateLimiter(per_key=20, overall=60, window=60.0)


class Source(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(default="", max_length=300)
    url: str = Field(default="", max_length=500)
    host: str = Field(default="", max_length=200)

    @field_validator("url")
    @classmethod
    def _http_only(cls, v: str) -> str:
        if v and not _URL.match(v):
            raise ValueError("url must be http(s)")
        return v


class AssistantTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: str = Field(min_length=8, max_length=128)
    question: str = Field(min_length=1, max_length=session_log.MAX_QUESTION)
    answer: str = Field(default="", max_length=session_log.MAX_ANSWER)
    sources: list[Source] = Field(default_factory=list, max_length=session_log.MAX_SOURCES)
    live: bool | None = None
    error: bool = False
    elapsed_ms: int | None = Field(default=None, ge=0, le=3_600_000)
    personal: bool = False

    @field_validator("session_id")
    @classmethod
    def _sid(cls, v: str) -> str:
        if not _SESSION_ID.match(v):
            raise ValueError("bad session_id")
        return v


async def _read_body(request: Request) -> bytes:
    length = request.headers.get("content-length")
    if length is not None:
        try:
            if int(length) > MAX_BODY:
                raise HTTPException(status_code=413, detail="內容過大。")
        except ValueError:
            raise HTTPException(status_code=400, detail="格式錯誤。") from None
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > MAX_BODY:
            raise HTTPException(status_code=413, detail="內容過大。")
    return bytes(body)


@router.get("/api/session-log/status")
async def session_log_status():
    return {"enabled": session_log.enabled()}


@router.post("/api/session-log/assistant", status_code=204)
async def log_assistant_turn(request: Request):
    if not session_log.enabled():
        raise HTTPException(status_code=404, detail="Not Found")
    if "application/json" not in request.headers.get("content-type", ""):
        raise HTTPException(status_code=415, detail="只接受 JSON。")
    raw = await _read_body(request)
    try:
        turn = AssistantTurn.model_validate(json.loads(raw))
    except (ValueError, ValidationError):
        raise HTTPException(status_code=422, detail="格式錯誤。") from None
    key = session_log.session_key(turn.session_id) or session_log.ANONYMOUS
    if not _write_limiter.allow(f"s:{key}"):
        raise HTTPException(status_code=429, detail="太頻繁，請稍後再試。")
    flags = session_log.has_personal_data(turn.session_id)
    personal = turn.personal or flags["transcript"] or flags["moodle"]
    record = {
        "v": 1,
        "assistant": "game",
        "ts": round(time.time(), 3),
        "session": key,
        "question": session_log.mask_ids(turn.question),
        "answer": session_log.PERSONAL_PLACEHOLDER if personal else turn.answer,
        "personal": personal,
        "personal_flags": (["client"] if turn.personal else []) + [k for k, v in flags.items() if v],
        "sources": [] if personal else [s.model_dump() for s in turn.sources],
        "live": turn.live,
        "total_ms": turn.elapsed_ms,
        "error": "client_error" if turn.error else None,
        "completed": not turn.error,
    }
    session_log.write(record)
    return None


def _store() -> session_log.SessionStore:
    store = session_log.get_store()
    if store is None:
        raise HTTPException(status_code=503, detail="紀錄目錄未設定。")
    return store


@router.get("/api/admin/sessions", dependencies=[Depends(require_admin)])
async def admin_sessions(assistant: str | None = Query(None), date: str | None = Query(None)) -> dict[str, Any]:
    if assistant is not None and assistant not in session_log.ASSISTANTS:
        raise HTTPException(status_code=422, detail="助手別錯誤。")
    if date is not None and not session_log.valid_date(date):
        raise HTTPException(status_code=422, detail="日期格式錯誤。")
    store = _store()
    items = await asyncio.to_thread(store.sessions, date, assistant)
    return {"items": items[:500], "days": store.days(), "enabled": session_log.enabled()}


@router.get("/api/admin/sessions/{assistant}/{key}", dependencies=[Depends(require_admin)])
async def admin_session_turns(assistant: str, key: str, date: str | None = Query(None)) -> dict[str, Any]:
    if assistant not in session_log.ASSISTANTS or not session_log.valid_key(key):
        raise HTTPException(status_code=404, detail="找不到這個 session。")
    if date is not None and not session_log.valid_date(date):
        raise HTTPException(status_code=422, detail="日期格式錯誤。")
    turns = await asyncio.to_thread(_store().turns, assistant, key, date)
    if not turns:
        raise HTTPException(status_code=404, detail="找不到這個 session。")
    return {"assistant": assistant, "session": key, "turns": turns}
