"""Session transcripts for the admin page: one JSON line per answered turn, in $LOG_DIR/sessions/.

SESSION_LOG=on turns it on (default off). Two writers:
  - the course assistant: app.py wraps the /api/ask generator with observe_ask(); the record is
    written once the answer ends (or the visitor leaves), from the SSE events that went out.
  - the campus game assistant (its back end is a partner's service): the front end posts each
    finished turn to /api/session-log/assistant (routers/admin_sessions.py).

Storage is JSONL under LOG_DIR, one file per Taiwan date (sessions/YYYY-MM-DD.jsonl), because LOG_DIR is
the app container's only writable mount, and the database is the release data package that
ops.deploy swaps and rolls back as a whole. Files older than SESSION_LOG_RETENTION_DAYS (30) are
deleted on the first write of each day and when the admin list is read. A day's file stops at
MAX_DAY_BYTES and nothing is written below MIN_FREE_BYTES free, so the public write endpoint
cannot fill the disk; admin reads stream line by line and stop at MAX_READ_LINES.

Privacy: session ids are stored as a sha256 digest, never raw (the raw id unlocks the session's
schedule and profile). A turn of a session that holds a transcript (成績單) or a Moodle login has
its answer replaced by PERSONAL_PLACEHOLDER and its progress, search, cards and plans dropped: only
the question and the flags are kept. 9-digit runs (student ids) in questions are masked. Course
cards keep public course data only. Moodle credentials and transcript contents never reach these
events; nothing else from the request (headers, IP) is stored.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterator

logger = logging.getLogger(__name__)

PERSONAL_PLACEHOLDER = "含個人資料，未記錄"
ASSISTANTS = ("course", "game")
RETENTION_DAYS_DEFAULT = 30
ANONYMOUS = "0" * 16          # turns asked without a session_id

# per-field caps (characters / items); a record is a few kB at most
MAX_QUESTION = 2000
MAX_ANSWER = 20000
MAX_PROGRESS = 40
MAX_COURSES = 30
MAX_PLANS = 10
MAX_SOURCES = 20
_END = "SPECIAL_END_TOKEN"
_COURSE_KEYS = ("course_id", "name", "teacher", "time", "credits")
MAX_DAY_BYTES = 200 * 1024 * 1024     # one day's file stops growing past this (disk-fill guard)
MIN_FREE_BYTES = 1024 * 1024 * 1024   # and nothing is written when LOG_DIR has less free space
MAX_READ_LINES = 200_000              # lines one admin request reads at most
# 9-digit runs (student ids) are masked in stored questions: visitors type them into the chat
_STUDENT_ID = re.compile(r"(?<!\d)\d{9}(?!\d)")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HASH = re.compile(r"^[0-9a-f]{16}$")


def enabled() -> bool:
    return os.getenv("SESSION_LOG", "off").strip().lower() in ("on", "1", "true", "yes")


def retention_days() -> int:
    try:
        return max(1, int(os.getenv("SESSION_LOG_RETENTION_DAYS", str(RETENTION_DAYS_DEFAULT))))
    except ValueError:
        return RETENTION_DAYS_DEFAULT


def session_key(session_id: str | None) -> str | None:
    """The stored id: a sha256 digest (16 hex). The raw id is never written."""
    if not session_id:
        return None
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:16]


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\d)09\d{2}-?\d{3}-?\d{3}(?!\d)")


def mask_ids(text: str) -> str:
    """Student ids, e-mail addresses and mobile numbers typed into a question are masked."""
    text = _EMAIL.sub("＊＊＊@＊＊＊", text)
    text = _PHONE.sub("＊＊＊＊＊＊＊＊＊＊", text)
    return _STUDENT_ID.sub("＊＊＊＊＊＊＊＊＊", text)


def valid_key(value: str) -> bool:
    return bool(_HASH.match(value or ""))


def valid_date(value: str) -> bool:
    if not _DATE.match(value or ""):
        return False
    try:
        dt.date.fromisoformat(value)
        return True
    except ValueError:
        return False


def _clip(text: Any, limit: int) -> str:
    text = text if isinstance(text, str) else ("" if text is None else str(text))
    return text if len(text) <= limit else text[:limit] + "…"


def has_personal_data(session_id: str | None) -> dict:
    """{transcript, moodle}: what personal data this session holds right now."""
    if not session_id:
        return {"transcript": False, "moodle": False}
    from tools import session_moodle, session_profile

    try:
        transcript = session_profile.get_profile(session_id) is not None
    except Exception:  # noqa: BLE001 - unknown counts as personal
        transcript = True
    try:
        moodle = bool(session_moodle.summary(session_id).get("connected"))
    except Exception:  # noqa: BLE001
        moodle = True
    return {"transcript": transcript, "moodle": moodle}


# ── storage ──────────────────────────────────────────────────────────────────

# Day files follow Taiwan's date (no DST): the app container runs in UTC, where the day would turn at 08:00
_TAIPEI = dt.timezone(dt.timedelta(hours=8))


def taipei_today() -> dt.date:
    return dt.datetime.now(_TAIPEI).date()


class SessionStore:
    """Append-only JSONL files, one per local date. Thread-safe within one process."""

    def __init__(self, directory: str | Path, retention: int = RETENTION_DAYS_DEFAULT,
                 today: Callable[[], dt.date] = taipei_today):
        self.dir = Path(directory)
        self.retention = retention
        self.today = today
        self._lock = threading.Lock()
        self._purged_on: dt.date | None = None
        self._skipped: tuple | None = None

    def _path(self, day: dt.date | str) -> Path:
        return self.dir / f"{day if isinstance(day, str) else day.isoformat()}.jsonl"

    def append(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._purge_locked()
            path = self._path(self.today())
            if path.exists() and path.stat().st_size + len(line) > MAX_DAY_BYTES:
                self._skip_once("daily size cap reached")
                return
            if shutil.disk_usage(self.dir).free < MIN_FREE_BYTES:
                self._skip_once("low disk space")
                return
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, line.encode("utf-8"))
            finally:
                os.close(fd)

    def _skip_once(self, reason: str) -> None:
        key = (self.today(), reason)
        if self._skipped != key:
            self._skipped = key
            logger.warning("session log: not writing (%s)", reason)

    def purge(self) -> None:
        with self._lock:
            self._purged_on = None
            self._purge_locked()

    def _purge_locked(self) -> None:
        today = self.today()
        if self._purged_on == today or not self.dir.is_dir():
            return
        cutoff = today - dt.timedelta(days=self.retention)
        for path in self.dir.glob("*.jsonl"):
            stem = path.stem
            if valid_date(stem) and dt.date.fromisoformat(stem) < cutoff:
                try:
                    path.unlink()
                except OSError as e:
                    logger.warning("session log: could not delete an old file (%s)", type(e).__name__)
        self._purged_on = today

    def days(self) -> list[str]:
        if not self.dir.is_dir():
            return []
        return sorted((p.stem for p in self.dir.glob("*.jsonl") if valid_date(p.stem)), reverse=True)

    def read_day(self, day: str, budget: list[int] | None = None) -> Iterator[dict]:
        """Records of one day, one line at a time. budget = [lines left] shared across days."""
        if not valid_date(day):
            return
        path = self._path(day)
        if not path.is_file():
            return
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if budget is not None:
                    if budget[0] <= 0:
                        return
                    budget[0] -= 1
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    yield rec

    # ── admin queries ──
    def sessions(self, day: str | None = None, assistant: str | None = None) -> list[dict]:
        """One row per (assistant, session) of the given day (or all kept days), newest first."""
        self.purge()
        days = [day] if day else self.days()
        groups: dict[tuple[str, str], dict] = {}
        budget = [MAX_READ_LINES]
        for d in days:
            for rec in self.read_day(d, budget):
                a, key = rec.get("assistant"), rec.get("session")
                if a not in ASSISTANTS or not key or (assistant and a != assistant):
                    continue
                g = groups.setdefault((a, key), {"assistant": a, "session": key, "day": d, "turns": 0,
                                                 "first_question": _clip(rec.get("question"), 200), "started": rec.get("ts"),
                                                 "last": rec.get("ts"), "total_ms": 0, "personal": False})
                g["turns"] += 1
                ts = rec.get("ts") or 0
                if g["turns"] > 1 and ts < (g["started"] or 0):   # files are in time order; ties keep the first
                    g["started"], g["first_question"] = ts, _clip(rec.get("question"), 200)
                g["last"] = max(g["last"] or 0, ts)
                g["total_ms"] += int(rec.get("total_ms") or 0)
                g["personal"] = g["personal"] or bool(rec.get("personal"))
        return sorted(groups.values(), key=lambda g: g["started"] or 0, reverse=True)

    def turns(self, assistant: str, key: str, day: str | None = None) -> list[dict]:
        days = [day] if day else self.days()
        budget = [MAX_READ_LINES]
        out = [rec for d in days for rec in self.read_day(d, budget)
               if rec.get("assistant") == assistant and rec.get("session") == key][:500]
        return sorted(out, key=lambda r: r.get("ts") or 0)


_store: SessionStore | None = None
_store_lock = threading.Lock()


def get_store() -> SessionStore | None:
    """None when LOG_DIR is not set (nowhere to write)."""
    global _store
    directory = os.getenv("LOG_DIR", "")
    if not directory:
        return None
    with _store_lock:
        if _store is None:
            _store = SessionStore(Path(directory) / "sessions", retention_days())
        return _store


def write(record: dict) -> bool:
    """Append one record; never raises (a logging failure must not break an answer)."""
    store = get_store()
    if store is None or not enabled():
        return False
    try:
        store.append(record)
        return True
    except Exception as e:  # noqa: BLE001
        logger.warning("session log write failed (%s)", type(e).__name__)
        return False


# ── course assistant: built from the /api/ask SSE events ─────────────────────

def _payload(event: str) -> dict | None:
    if not isinstance(event, str) or not event.startswith("data: "):
        return None
    try:
        payload = json.loads(event[len("data: "):])
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _course_card(c: Any) -> dict | None:
    if not isinstance(c, dict) or not c.get("course_id"):
        return None
    return {k: _clip(c.get(k), 120) for k in _COURSE_KEYS if c.get(k) is not None}


def _plan(p: Any) -> dict:
    if not isinstance(p, dict):
        return {}
    courses = p.get("courses") if isinstance(p.get("courses"), list) else []
    ids = [c.get("course_id") for c in courses if isinstance(c, dict) and c.get("course_id")]
    out = {"course_ids": ids[:20]}
    for k in ("index", "id", "name", "title", "total_credits", "credits"):
        if isinstance(p.get(k), (str, int, float)):
            out[k] = p[k]
    return out


class TurnRecorder:
    """Collects one /api/ask turn from its SSE events. Only the final untyped `data` is the answer:
    answer drafts (answer_delta / answer_retract) and the meta event are skipped."""

    def __init__(self, question: str, session_id: str | None, clock: Callable[[], float] = time.monotonic,
                 wall: Callable[[], float] = time.time):
        self.clock = clock
        self.started = clock()
        self.ts = wall()
        self.question = question
        self.session_id = session_id
        self.answer: str | None = None
        self.error: str | None = None
        self.request_id: str | None = None
        self.progress: list[str] = []
        self.courses: list[dict] = []
        self.plans: list[dict] = []
        self.search: list[dict] = []
        self.validation: dict | None = None
        self.queue_first: float | None = None
        self.queue_wait: float | None = None
        self.queue_max_ahead = 0
        self.ended = False
        self.demo = False

    def observe(self, event: str) -> None:
        payload = _payload(event)
        if payload is None:
            return
        kind = payload.get("type")
        if kind == "meta":
            self.request_id = _clip(payload.get("request_id"), 64) or None
        elif kind == "queue":
            now = self.clock()
            if self.queue_first is None:
                self.queue_first = now
            if payload.get("started"):
                self.queue_wait = round(now - self.queue_first, 1)
            else:
                ahead = payload.get("ahead")
                if isinstance(ahead, int):
                    self.queue_max_ahead = max(self.queue_max_ahead, ahead)
        elif kind == "progress":
            if len(self.progress) < MAX_PROGRESS and payload.get("text"):
                self.progress.append(_clip(payload["text"], 200))
        elif kind == "courses":
            for c in payload.get("courses") or []:
                card = _course_card(c)
                if card and len(self.courses) < MAX_COURSES:
                    self.courses.append(card)
        elif kind == "plans":
            self.plans.extend(_plan(p) for p in (payload.get("plans") or [])[:MAX_PLANS])
            self.plans = self.plans[:MAX_PLANS]
        elif kind == "search":
            if len(self.search) < 5:
                self.search.append(_search(payload))
        elif kind == "validation":
            self.validation = {"status": _clip(payload.get("status"), 20),
                               "message": _clip(payload.get("message"), 200)}
        elif kind is None and "data" in payload:
            if payload["data"] == _END:
                self.ended = True
            elif payload.get("error"):
                self.error = _clip(payload["error"], 64)
                self.answer = _clip(payload.get("data"), 500)
            else:
                self.answer = _clip(payload["data"], MAX_ANSWER)

    def record(self) -> dict:
        personal = has_personal_data(self.session_id)
        is_personal = personal["transcript"] or personal["moodle"]
        if self.queue_first is not None and self.queue_wait is None:
            self.queue_wait = round(self.clock() - self.queue_first, 1)
        return {
            "v": 1,
            "assistant": "course",
            "ts": round(self.ts, 3),
            "session": session_key(self.session_id) or ANONYMOUS,
            "request_id": self.request_id,
            "question": mask_ids(_clip(self.question, MAX_QUESTION)),
            "answer": PERSONAL_PLACEHOLDER if is_personal and self.answer is not None else self.answer,
            "personal": is_personal,
            "personal_flags": [k for k, v in personal.items() if v],
            # progress lines, search conditions, cards and plans can echo the transcript: dropped too
            "progress": [] if is_personal else self.progress,
            "search": [] if is_personal else self.search,
            "courses": [] if is_personal else self.courses,
            "plans": [] if is_personal else self.plans,
            "validation": self.validation,
            "queue_wait_sec": self.queue_wait,
            "queue_max_ahead": self.queue_max_ahead or None,
            "total_ms": int((self.clock() - self.started) * 1000),
            "error": self.error,
            "completed": self.ended and self.answer is not None,
        }


def _search(payload: dict) -> dict:
    def rows(name: str, keys: tuple[str, ...]) -> list[dict]:
        items = payload.get(name) if isinstance(payload.get(name), list) else []
        return [{k: (_clip(r.get(k), 80) if isinstance(r.get(k), str) else r.get(k)) for k in keys
                 if isinstance(r.get(k), (str, int, float))} for r in items[:20] if isinstance(r, dict)]

    out: dict[str, Any] = {"conditions": rows("conditions", ("label", "text")),
           "funnel": rows("funnel", ("text", "left")),
           "relaxed": rows("relaxed", ("label", "left"))}
    if isinstance(payload.get("rank"), str):
        out["rank"] = _clip(payload["rank"], 120)
    if isinstance(payload.get("shown"), int):
        out["shown"] = payload["shown"]
    return out


async def observe_ask(gen: AsyncIterator[str], question: str, session_id: str | None) -> AsyncIterator[str]:
    """Pass the /api/ask events through unchanged; write the turn's record when the stream ends,
    fails or is closed (visitor left). SESSION_LOG off: the generator is returned as is."""
    recorder = TurnRecorder(question, session_id)
    try:
        async for event in gen:
            try:
                recorder.observe(event)
            except Exception as e:  # noqa: BLE001 - a log bug never changes the answer
                logger.warning("session log observe failed (%s)", type(e).__name__)
            yield event
    finally:
        try:
            write(recorder.record())
        except Exception as e:  # noqa: BLE001
            logger.warning("session log record failed (%s)", type(e).__name__)
        aclose = getattr(gen, "aclose", None)
        if aclose is not None:
            await aclose()


def wrap_ask(gen: AsyncIterator[str], question: str, session_id: str | None) -> AsyncIterator[str]:
    return observe_ask(gen, question, session_id) if enabled() else gen
