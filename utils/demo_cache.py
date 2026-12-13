"""Demo question cache for the exhibition: replay a recorded answer instead of running the Brain.

With DEMO_CACHE=on, a question from ops/demo_questions.txt asked as the first turn of a session that has no
transcript, no Moodle login and an empty timetable is answered from a recording: the same SSE events
(progress, search funnel, courses, plans, answer text) in the same order, compressed to about REPLAY_SEC
seconds. No Brain, no planner, no queue. Any other turn or session runs as usual: its answer would differ.

Matching: the question after normalize() (NFKC, no whitespace, no trailing ？?。！!, case folded) equals a
listed question normalized the same way.

Recording: a listed question without an entry runs as usual, and is recorded when this process can write
the directory. The deployed app mounts it read-only and only replays; `python -m ops.demo_cache rebuild`
records in a one-off process with the directory writable (-all: the nccu-demo-cache service). An entry is
saved only when the answer ended normally: no error event, no validation event (corrected or replaced
answers are not shown to every visitor), and not the empty-answer fallback. Draft events (answer_delta,
answer_retract, sent while STREAM_ANSWER=on) are not recorded: only the final answer, which passed the full L3.

Each entry holds the conversation state of the recorded turn too (the checkpointer's messages, tool results
included). A hit writes it into the session's thread, so a follow-up question reads the same context as
after a real answer.

Key: the contract version, the semester and the release's document-text hash (course_struct.meta). A new
release or semester means a new key, and old entries are no longer found. Entries live in DEMO_CACHE_DIR
(the deployment's data directory, not git), one JSON file per question. Only the listed question, the
events and the state are stored; the log has hit counts and the question's position in the list.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
import unicodedata
from collections.abc import Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

QUESTIONS_FILE = Path(__file__).resolve().parent.parent / "ops" / "demo_questions.txt"
REPLAY_SEC = 4.0
END_EVENT = f"data: {json.dumps({'data': 'SPECIAL_END_TOKEN'})}\n\n"
# Not part of a recording: per-request events, and the drafts of a streamed answer (the recording keeps only
# the final answer; replay() rebuilds the drafts from it when STREAM_ANSWER is on).
_NOT_RECORDED = ("meta", "queue", "answer_delta", "answer_retract")
# A replayed answer is shown as at most this many draft pieces (whole lines) before the final answer.
REPLAY_DRAFT_PIECES = 6
_TRAILING = "？?。！!．.～~"
_SPACE = re.compile(r"\s+")


def normalize(question: str) -> str:
    text = _SPACE.sub("", unicodedata.normalize("NFKC", question or ""))
    return text.rstrip(_TRAILING).casefold()


def read_questions(path: Path = QUESTIONS_FILE) -> list[str]:
    """The listed questions as written (the front end shows them as buttons)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def release_data_key() -> str:
    """contract version, semester and the release's document-text hash, e.g. v10-1151-3fa9c1d2e4b5.
    The app has the release's meta in its loaded search (no query on the event loop); the maintenance
    command reads course_struct.meta with one query instead of loading the search."""
    import paths as P
    from course_search.store import release_meta_pg
    from tools import retrieve

    engine = retrieve._engine
    meta = engine.bundle.meta if engine is not None else release_meta_pg(P.DATABASE_URL)
    hashes = "|".join(f"{k}={meta[k]}" for k in sorted(meta) if str(k).startswith("embedding_text_hash:"))
    if not hashes:
        raise RuntimeError("the release has no document-text hash in course_struct.meta")
    digest = hashlib.sha256(hashes.encode()).hexdigest()[:12]
    return f"v{P.SCHEMA_VERSION}-{P.COURSE_YEAR}{P.COURSE_SEMESTER}-{digest}"


def _payload(event: str) -> dict | None:
    if not event.startswith("data: "):
        return None          # keepalive comment
    try:
        payload = json.loads(event[len("data: "):])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


class Recorder:
    """Watches one answer's SSE events; save() writes the entry if the answer is fit to replay."""

    def __init__(self, cache: DemoCache, question: str, clock: Callable[[], float] = time.monotonic):
        self.cache, self.question, self.clock = cache, question, clock
        self.started = clock()
        self.events: list[dict] = []
        self.rejected: str | None = None
        self.answered = False
        self.dropped = False

    def observe(self, event: str) -> None:
        payload = _payload(event)
        if payload is None or payload.get("type") in _NOT_RECORDED or payload.get("data") == "SPECIAL_END_TOKEN":
            return
        if payload.get("error"):
            self.rejected = self.rejected or "error"
        elif payload.get("type") == "validation":
            self.rejected = self.rejected or "validation"
        elif "data" in payload and not payload.get("type"):
            from harness import EMPTY_MESSAGE

            if payload["data"] == EMPTY_MESSAGE:
                self.rejected = self.rejected or "empty"
            self.answered = True
        self.events.append({"t": round(self.clock() - self.started, 3), "data": event[len("data: "):].strip()})

    def observe_safely(self, event: str) -> None:
        """observe(), but a failure only drops this recording; the visitor's answer goes on."""
        try:
            self.observe(event)
        except Exception as e:  # noqa: BLE001
            self.dropped = True
            self.rejected = self.rejected or type(e).__name__
            logger.warning("demo cache recording dropped (%s)", type(e).__name__)

    async def save(self, read_messages: Callable[[], Awaitable[list]]) -> bool:
        reason = self.rejected or (None if self.answered else "no_answer")
        if reason is None:
            try:
                messages = await read_messages()
                self.cache.write(self.question, self.events, messages)
            except Exception as e:  # noqa: BLE001 - a failed recording only means no cache entry
                reason = type(e).__name__
        logger.info("demo cache recording", extra={"demo_index": self.cache.index(self.question),
                                                   "demo_saved": reason is None, "demo_reason": reason})
        return reason is None


class DemoCache:
    def __init__(self, directory: str | Path, enabled: bool, questions: list[str] | None = None,
                 data_key: Callable[[], str] = release_data_key, replay_sec: float = REPLAY_SEC,
                 sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep, stream_answer: bool = False):
        self.dir, self.enabled = Path(directory), enabled
        self.stream_answer = stream_answer
        self.questions = read_questions() if questions is None else list(questions)
        self._normalized = {normalize(q): i for i, q in enumerate(self.questions)}
        self._data_key_fn, self._data_key = data_key, None
        self.replay_sec, self.sleep = replay_sec, sleep
        self.hits = 0
        self.recorded = 0
        self._writable: bool | None = None

    # ── matching ─────────────────────────────────────────────────────────────
    def index(self, question: str) -> int | None:
        return self._normalized.get(normalize(question))

    def data_key(self) -> str:
        if self._data_key is None:
            self._data_key = self._data_key_fn()
        return self._data_key

    def _path(self, question: str) -> Path:
        digest = hashlib.sha256(f"{self.data_key()}\n{normalize(question)}".encode()).hexdigest()[:24]
        return self.dir / f"{digest}.json"

    def eligible(self, question: str, session_id: str | None) -> bool:
        """A listed question in a session without personal data. The caller still checks it is the first turn."""
        if not self.enabled or not session_id or self.index(question) is None:
            return False
        from tools import session_moodle, session_profile, session_schedule

        return (session_profile.get_profile(session_id) is None
                and not session_moodle.summary(session_id).get("connected")
                and not session_schedule.has_courses(session_id))

    # ── storage ──────────────────────────────────────────────────────────────
    def load(self, question: str) -> dict | None:
        path = self._path(question)
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as e:
            logger.warning("demo cache entry unreadable (%s)", type(e).__name__)
            return None
        if entry.get("data_key") != self.data_key() or entry.get("question") != normalize(question):
            return None
        return entry

    def write(self, question: str, events: list[dict], messages: list) -> None:
        from langchain_core.messages import messages_to_dict

        entry = {"data_key": self.data_key(), "question": normalize(question),
                 "listed": self.questions[self.index(question) or 0], "events": events,
                 "messages": messages_to_dict(messages),
                 "recorded_at": datetime.now().astimezone().isoformat(timespec="seconds")}
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self._path(question)
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        self.recorded += 1

    def writable(self) -> bool:
        """Whether this process can save entries. The deployed app mounts the directory read-only and only
        replays; ops.demo_cache rebuild records in a one-off process with it writable. Checked once."""
        if self._writable is None:
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
                probe = self.dir / f".write-check-{os.getpid()}"
                probe.write_text("")
                probe.unlink()
                self._writable = True
            except OSError:
                self._writable = False
        return self._writable

    def recorder(self, question: str) -> Recorder:
        return Recorder(self, question)

    # ── replay ───────────────────────────────────────────────────────────────
    def messages_for(self, entry: dict, question: str) -> list:
        """The recorded turn's messages, the first user message worded as this visitor asked it."""
        from langchain_core.messages import HumanMessage, messages_from_dict

        messages = messages_from_dict(entry.get("messages") or [])
        for i, m in enumerate(messages):
            if isinstance(m, HumanMessage):
                messages[i] = HumanMessage(content=question, id=m.id)
                break
        return messages

    def gaps(self, times: list[float]) -> list[float]:
        """Seconds before each event: half the original rhythm, half even steps, summing to replay_sec."""
        n = len(times)
        if n == 0:
            return []
        total = times[-1] if times[-1] > 0 else 0.0
        out, prev = [], 0.0
        for t in times:
            share = (t - prev) / total if total else 1 / n
            out.append(self.replay_sec * (0.5 * max(share, 0.0) + 0.5 / n))
            prev = t
        return out

    async def replay(self, entry: dict):
        """The recorded events at the compressed pace, then the end token."""
        self.hits += 1
        logger.info("demo cache hit", extra={"demo_index": self.index(entry.get("listed", "")),
                                             "demo_hits": self.hits})
        events = entry.get("events") or []
        for gap, ev in zip(self.gaps([float(e.get("t", 0)) for e in events]), events):
            pieces = self._drafts(ev["data"]) if self.stream_answer else []
            # The answer's share of the time is spread over its drafts, like a live streamed answer
            for piece in pieces:
                await self.sleep(gap / (len(pieces) + 1))
                yield f"data: {json.dumps({'type': 'answer_delta', 'text': piece}, ensure_ascii=False)}\n\n"
            await self.sleep(gap / (len(pieces) + 1) if pieces else gap)
            yield f"data: {ev['data']}\n\n"
        yield END_EVENT

    @staticmethod
    def _drafts(data: str) -> list[str]:
        """The final answer as whole-line draft pieces; other events give none.

        The pieces are cut from an answer that already passed the full L3 when it was recorded, so they show
        nothing the final answer does not. The last line stays out: the final event replaces the draft anyway.
        """
        try:
            payload = json.loads(data)
        except ValueError:
            return []
        text = payload.get("data") if isinstance(payload, dict) and not payload.get("type") else None
        if not isinstance(text, str) or payload.get("error") or "\n" not in text:
            return []
        lines = text.splitlines(keepends=True)[:-1]
        size = max(1, -(-len(lines) // REPLAY_DRAFT_PIECES))   # ceil: at most REPLAY_DRAFT_PIECES pieces
        return ["".join(lines[i:i + size]) for i in range(0, len(lines), size)]

    def status(self) -> dict:
        """For /api/health: no questions, only counts and the key."""
        if not self.enabled:
            return {"enabled": False}
        try:
            key = self.data_key()
            entries = sum(1 for q in self.questions if self._path(q).exists())
        except Exception as e:  # noqa: BLE001 - health must answer
            return {"enabled": True, "error": type(e).__name__}
        return {"enabled": True, "data_key": key, "questions": len(self.questions), "entries": entries,
                "hits": self.hits, "recorded": self.recorded, "records": self.writable()}


_cache: DemoCache | None = None


def get_cache() -> DemoCache:
    global _cache
    if _cache is None:
        import paths as P

        _cache = DemoCache(P.DEMO_CACHE_DIR, P.DEMO_CACHE, stream_answer=P.STREAM_ANSWER)
    return _cache
