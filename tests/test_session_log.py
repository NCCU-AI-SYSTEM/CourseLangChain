"""Session transcripts (utils/session_log.py), the admin token (utils/admin_auth.py) and their routes
(routers/admin_sessions.py).

    uv run python -m tests.test_session_log
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import tempfile
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests._runner import run
from utils import admin_auth, session_log
from utils.admin_auth import FailureLimiter
from routers import admin_sessions

TOKEN = "a" * 48


def _ev(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


class _Env:
    """SESSION_LOG on, a fresh LOG_DIR and store, ADMIN_TOKEN set; restores everything after."""

    def __init__(self, **extra):
        self.extra = extra

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory()
        env = {"SESSION_LOG": "on", "LOG_DIR": self.tmp.name, "ADMIN_TOKEN": TOKEN, **self.extra}
        self.patch = mock.patch.dict(os.environ, env)
        self.patch.start()
        session_log._store = None
        admin_auth._limiter = FailureLimiter()
        admin_sessions._write_limiter = admin_sessions.RateLimiter(per_key=20, overall=60, window=60.0)
        return Path(self.tmp.name) / "sessions"

    def __exit__(self, *exc):
        self.patch.stop()
        session_log._store = None
        self.tmp.cleanup()


def _no_personal(_sid):
    return {"transcript": False, "moodle": False}


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(admin_sessions.router)
    return TestClient(app)


async def _collect(gen):
    return [e async for e in gen]


async def _fake_answer():
    yield _ev({"type": "meta", "request_id": "r1"})
    yield _ev({"type": "progress", "stage": "thinking", "text": "正在理解你的問題"})
    yield _ev({"type": "search", "conditions": [{"label": "星期", "text": "星期三"}],
               "funnel": [{"text": "全部課程", "left": 3000}, {"text": "星期三", "left": 400}],
               "relaxed": [], "rank": "依主題相關度", "shown": 10})
    yield _ev({"type": "courses", "courses": [{"course_id": "000346001", "name": "統計學", "teacher": "王",
                                               "time": "三234", "credits": "3", "extra": "x"}]})
    yield _ev({"type": "answer_delta", "text": "草稿"})
    yield _ev({"type": "answer_retract"})
    yield _ev({"data": "最終答案"})
    yield _ev({"data": "SPECIAL_END_TOKEN"})


# ── course assistant ─────────────────────────────────────────────────────────

def test_ask_turn_is_recorded_with_only_the_final_answer():
    with _Env() as d, mock.patch.object(session_log, "has_personal_data", _no_personal):
        events = asyncio.run(_collect(session_log.wrap_ask(_fake_answer(), "星期三的統計課", "sid-12345678")))
        assert len(events) == 8                       # passed through unchanged
        rec = json.loads(next(d.glob("*.jsonl")).read_text().splitlines()[0])
        assert rec["assistant"] == "course" and rec["answer"] == "最終答案" and rec["completed"]
        assert rec["session"] == session_log.session_key("sid-12345678")
        assert "sid-12345678" not in json.dumps(rec)   # raw session id never stored
        assert rec["courses"] == [{"course_id": "000346001", "name": "統計學", "teacher": "王",
                                   "time": "三234", "credits": "3"}]
        assert rec["search"][0]["funnel"][1] == {"text": "星期三", "left": 400}
        assert rec["progress"] == ["正在理解你的問題"] and rec["request_id"] == "r1"


def test_personal_session_answer_is_replaced():
    with _Env() as d, mock.patch.object(session_log, "has_personal_data",
                                        lambda _s: {"transcript": True, "moodle": False}):
        asyncio.run(_collect(session_log.wrap_ask(_fake_answer(), "我還缺幾學分", "sid-12345678")))
        rec = json.loads(next(d.glob("*.jsonl")).read_text())
        assert rec["answer"] == session_log.PERSONAL_PLACEHOLDER
        assert rec["personal"] and rec["personal_flags"] == ["transcript"]
        assert rec["question"] == "我還缺幾學分"
        assert rec["progress"] == [] and rec["courses"] == [] and rec["search"] == []


def test_student_ids_in_questions_are_masked():
    assert session_log.mask_ids("我是 110306001 學號") == "我是 ＊＊＊＊＊＊＊＊＊ 學號"
    assert session_log.mask_ids("課號 0003460012") == "課號 0003460012"   # 10 digits kept
    assert session_log.mask_ids("寄到 someone@example.com 或 0912-345-678") == "寄到 ＊＊＊@＊＊＊ 或 ＊＊＊＊＊＊＊＊＊＊"


def test_daily_size_cap_stops_writing():
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(session_log, "MAX_DAY_BYTES", 300):
        store = session_log.SessionStore(Path(tmp), 30, today=lambda: dt.date(2026, 12, 14))
        for _ in range(10):
            store.append({"assistant": "course", "session": "x", "question": "q" * 50})
        assert (Path(tmp) / "2026-12-14.jsonl").stat().st_size <= 300


def test_off_writes_nothing_and_returns_the_generator():
    with _Env(SESSION_LOG="off") as d:
        gen = _fake_answer()
        assert session_log.wrap_ask(gen, "q", "sid-12345678") is gen
        asyncio.run(_collect(gen))
        assert not d.exists()


def test_closed_stream_still_writes_an_incomplete_record():
    async def leave_early():
        gen = session_log.wrap_ask(_fake_answer(), "q", "sid-12345678")
        await gen.__anext__()
        await gen.aclose()

    with _Env() as d, mock.patch.object(session_log, "has_personal_data", _no_personal):
        asyncio.run(leave_early())
        rec = json.loads(next(d.glob("*.jsonl")).read_text())
        assert rec["completed"] is False and rec["answer"] is None


def test_queue_wait_and_error_code():
    async def queued():
        yield _ev({"type": "queue", "ahead": 2})
        yield _ev({"type": "queue", "ahead": 0, "started": True})
        yield _ev({"data": "目前使用的人比較多", "error": "ask_busy", "request_id": "r"})
        yield _ev({"data": "SPECIAL_END_TOKEN"})

    with _Env() as d, mock.patch.object(session_log, "has_personal_data", _no_personal):
        asyncio.run(_collect(session_log.wrap_ask(queued(), "q", "sid-12345678")))
        rec = json.loads(next(d.glob("*.jsonl")).read_text())
        assert rec["error"] == "ask_busy" and rec["queue_max_ahead"] == 2
        assert rec["queue_wait_sec"] is not None


def test_day_files_follow_taiwan_date():
    with mock.patch.object(session_log.dt, "datetime", wraps=dt.datetime) as fake:
        fake.now.side_effect = lambda tz=None: dt.datetime(2026, 12, 13, 23, 30, tzinfo=dt.timezone.utc).astimezone(tz)
        assert session_log.taipei_today() == dt.date(2026, 12, 14)


def test_retention_deletes_files_older_than_30_days():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "2026-11-01.jsonl").write_text("{}\n")
        (d / "2026-11-20.jsonl").write_text("{}\n")
        (d / "notes.txt.jsonl").write_text("{}\n")
        store = session_log.SessionStore(d, 30, today=lambda: dt.date(2026, 12, 14))
        store.append({"assistant": "course", "session": "x"})
        names = sorted(p.name for p in d.iterdir())
        assert names == ["2026-11-20.jsonl", "2026-12-14.jsonl", "notes.txt.jsonl"], names


# ── admin token ──────────────────────────────────────────────────────────────

def test_admin_requires_the_token_in_the_header():
    with _Env():
        c = _client()
        assert c.get("/api/admin/sessions").status_code == 403
        assert c.get("/api/admin/sessions", headers={"X-Admin-Token": "b" * 48}).status_code == 403
        assert c.get("/api/admin/sessions", params={"token": TOKEN}).status_code == 403
        assert c.get("/api/admin/sessions", headers={"X-Admin-Token": TOKEN}).status_code == 200


def test_short_or_missing_admin_token_refuses_everything():
    for value in ("", "short"):
        with _Env(ADMIN_TOKEN=value):
            r = _client().get("/api/admin/sessions", headers={"X-Admin-Token": value})
            assert r.status_code == 403, value


def test_failures_are_limited_but_the_right_token_passes():
    with _Env():
        c = _client()
        for _ in range(admin_auth.FAIL_LIMIT):
            assert c.get("/api/admin/sessions", headers={"X-Admin-Token": "wrong"}).status_code == 403
        assert c.get("/api/admin/sessions", headers={"X-Admin-Token": "wrong"}).status_code == 429
        # the right token still passes: guesses from the shared tunnel address cannot lock admins out
        assert c.get("/api/admin/sessions", headers={"X-Admin-Token": TOKEN}).status_code == 200


def test_failure_limiter_window_and_overall_cap():
    now = [0.0]
    lim = FailureLimiter(per_client=2, overall=3, window=10, clock=lambda: now[0])
    lim.fail("a"); lim.fail("a")
    assert lim.blocked("a") and not lim.blocked("b")
    lim.fail("b")
    assert lim.blocked("c")                      # overall cap
    now[0] = 11
    assert not lim.blocked("a") and not lim.blocked("c")


# ── game assistant write endpoint and admin read ─────────────────────────────

def _turn(**kw):
    body = {"session_id": "game-sid-1234", "question": "圖書館幾點關", "answer": "**22:00**",
            "sources": [{"title": "圖書館", "url": "https://example.edu/lib", "host": "example.edu"}],
            "elapsed_ms": 1200}
    body.update(kw)
    return body


def test_assistant_turn_round_trip_through_admin():
    with _Env():
        c = _client()
        assert c.post("/api/session-log/assistant", json=_turn()).status_code == 204
        h = {"X-Admin-Token": TOKEN}
        items = c.get("/api/admin/sessions", headers=h, params={"assistant": "game"}).json()["items"]
        assert len(items) == 1 and items[0]["turns"] == 1 and items[0]["first_question"] == "圖書館幾點關"
        key = items[0]["session"]
        turns = c.get(f"/api/admin/sessions/game/{key}", headers=h).json()["turns"]
        assert turns[0]["answer"] == "**22:00**" and turns[0]["sources"][0]["url"] == "https://example.edu/lib"
        assert c.get("/api/admin/sessions", headers=h, params={"assistant": "course"}).json()["items"] == []
        assert c.get("/api/admin/sessions/game/../etc", headers=h).status_code == 404


def test_first_question_is_the_first_turn_even_within_the_same_second():
    with tempfile.TemporaryDirectory() as tmp:
        store = session_log.SessionStore(Path(tmp), 30, today=lambda: dt.date(2026, 12, 14))
        for q in ("第一題", "第二題"):
            store.append({"assistant": "course", "session": "a" * 16, "ts": 100.0, "question": q})
        assert store.sessions()[0]["first_question"] == "第一題"


def test_assistant_endpoint_refuses_bad_shapes():
    with _Env():
        c = _client()
        bad = [
            _turn(extra="x"),
            _turn(session_id="../../x"),
            _turn(question=""),
            _turn(question="q" * (session_log.MAX_QUESTION + 1)),
            _turn(sources=[{"title": "x", "url": "javascript:alert(1)"}]),
            _turn(sources=[{"title": "x"}] * (session_log.MAX_SOURCES + 1)),
        ]
        for body in bad:
            assert c.post("/api/session-log/assistant", json=body).status_code == 422, body
        big = json.dumps(_turn(answer="x" * (admin_sessions.MAX_BODY + 10)))
        r = c.post("/api/session-log/assistant", content=big, headers={"content-type": "application/json"})
        assert r.status_code == 413
        r = c.post("/api/session-log/assistant", content="q=1", headers={"content-type": "text/plain"})
        assert r.status_code == 415


def test_assistant_personal_turn_drops_the_answer():
    with _Env() as d:
        _client().post("/api/session-log/assistant", json=_turn(personal=True))
        rec = json.loads(next(d.glob("*.jsonl")).read_text())
        assert rec["answer"] == session_log.PERSONAL_PLACEHOLDER and rec["sources"] == []
    with _Env() as d, mock.patch.object(session_log, "has_personal_data",
                                        lambda _s: {"transcript": False, "moodle": True}):
        _client().post("/api/session-log/assistant", json=_turn())
        rec = json.loads(next(d.glob("*.jsonl")).read_text())
        assert rec["answer"] == session_log.PERSONAL_PLACEHOLDER and rec["personal_flags"] == ["moodle"]


def test_assistant_endpoint_rate_limit_and_off():
    with _Env():
        c = _client()
        codes = [c.post("/api/session-log/assistant", json=_turn()).status_code for _ in range(25)]
        assert codes.count(204) == 20 and codes[-1] == 429
    with _Env(SESSION_LOG="off") as d:
        c = _client()
        assert c.post("/api/session-log/assistant", json=_turn()).status_code == 404
        assert c.get("/api/session-log/status").json() == {"enabled": False}
        assert not d.exists()


if __name__ == "__main__":
    run(globals())
