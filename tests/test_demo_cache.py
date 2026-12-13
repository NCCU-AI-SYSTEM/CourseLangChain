"""示範題快取(utils/demo_cache.py 與 app.generate_streaming 的命中、錄製)。

    uv run python -m tests.test_demo_cache
"""
from __future__ import annotations

import asyncio
import json
import tempfile

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests._runner import run
from utils import ask_gate, demo_cache
from utils.ask_gate import AskGate
from utils.demo_cache import DemoCache, normalize, read_questions

QUESTIONS = ["星期三下午有什麼 AI 相關的課？", "有沒有教 Python 的課？"]


def _cache(directory: str, enabled: bool = True, key: str = "v10-1151-abc") -> DemoCache:
    async def no_sleep(_):
        return None

    return DemoCache(directory, enabled, QUESTIONS, data_key=lambda: key, sleep=no_sleep)


def test_normalize():
    assert normalize("星期三下午有什麼 AI 相關的課？") == normalize("星期三下午有什麼ai相關的課")
    assert normalize("有沒有教 Python 的課?") == normalize("有沒有教ｐｙｔｈｏｎ的課。")
    assert normalize("統計學") != normalize("統計")


def test_the_shipped_list_is_readable_and_has_no_duplicates():
    questions = read_questions()
    assert 6 <= len(questions) <= 12, questions
    assert len({normalize(q) for q in questions}) == len(questions)
    assert not any("Moodle" in q or "作業" in q for q in questions), "personal questions must not be cached"


def test_eligible_only_when_on_listed_and_no_personal_data():
    from tools import session_moodle, session_profile, session_schedule

    with tempfile.TemporaryDirectory() as d:
        on, off = _cache(d), _cache(d, enabled=False)
        assert on.eligible("有沒有教Python的課", "s-el")
        assert not off.eligible("有沒有教Python的課", "s-el")
        assert not on.eligible("有沒有教 Java 的課？", "s-el")
        assert not on.eligible("有沒有教Python的課", None)

        session_profile._STORE["s-prof"] = {"x": 1}
        session_schedule._STORE["s-sched"] = ["1151000000001"]
        saved = session_moodle.summary
        session_moodle.summary = lambda sid: {"connected": sid == "s-moodle"}
        try:
            assert not on.eligible("有沒有教Python的課", "s-prof")
            assert not on.eligible("有沒有教Python的課", "s-sched")
            assert not on.eligible("有沒有教Python的課", "s-moodle")
        finally:
            session_moodle.summary = saved
            session_profile._STORE.pop("s-prof", None)
            session_schedule._STORE.pop("s-sched", None)


def test_gaps_keep_the_order_and_sum_to_the_replay_length():
    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d)
        gaps = cache.gaps([0.5, 1.0, 20.0, 21.0, 40.0])
        assert abs(sum(gaps) - cache.replay_sec) < 1e-9
        assert all(g > 0 for g in gaps)
        assert gaps[2] > gaps[1], "a long wait in the original stays longer than a short one"
        assert cache.gaps([]) == []
        assert abs(sum(cache.gaps([0, 0, 0])) - cache.replay_sec) < 1e-9


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


_MESSAGES = [HumanMessage("有沒有教 Python 的課？", id="h1"),
             AIMessage("", id="a1", tool_calls=[{"name": "retrieve_tool", "args": {"query": "python"}, "id": "c1"}]),
             ToolMessage("課程清單", tool_call_id="c1", id="t1"),
             AIMessage("有,這幾門", id="a2")]


def _record(cache: DemoCache, events: list[dict]) -> bool:
    rec = cache.recorder(QUESTIONS[1])
    for e in events:
        rec.observe(_sse(e))
    rec.observe(": keepalive\n\n")

    async def read():
        return _MESSAGES

    return asyncio.run(rec.save(read))


GOOD = [{"type": "meta", "request_id": "r1"}, {"type": "queue", "ahead": 0, "started": True},
        {"type": "progress", "stage": "thinking", "text": "正在理解你的問題"},
        {"type": "search", "conditions": [], "funnel": [{"text": "全部課程", "left": 2813}]},
        {"type": "courses", "courses": [{"course_id": "1151000000001"}]},
        {"data": "有,這幾門"}, {"data": "SPECIAL_END_TOKEN"}]


def test_a_good_answer_is_saved_without_meta_queue_or_end():
    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d)
        assert _record(cache, GOOD)
        entry = cache.load("有沒有教python的課")
        kinds = [json.loads(e["data"]).get("type", "text") for e in entry["events"]]
        assert kinds == ["progress", "search", "courses", "text"], kinds
        assert entry["listed"] == QUESTIONS[1]
        restored = cache.messages_for(entry, "有沒有教Python的課")
        assert [type(m).__name__ for m in restored] == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]
        assert restored[0].content == "有沒有教Python的課"


def test_failed_corrected_or_empty_answers_are_not_saved():
    from harness import EMPTY_MESSAGE

    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d)
        assert not _record(cache, GOOD[:-2] + [{"data": "抱歉", "error": "timeout"}, GOOD[-1]])
        assert not _record(cache, GOOD[:-1] + [{"type": "validation", "status": "corrected"}, GOOD[-1]])
        assert not _record(cache, GOOD[:-2] + [{"data": EMPTY_MESSAGE}, GOOD[-1]])
        assert not _record(cache, GOOD[:-2] + [GOOD[-1]])
        assert cache.load(QUESTIONS[1]) is None


def test_a_new_release_or_semester_misses():
    with tempfile.TemporaryDirectory() as d:
        assert _record(_cache(d, key="v10-1151-abc"), GOOD)
        assert _cache(d, key="v10-1151-abc").load(QUESTIONS[1]) is not None
        assert _cache(d, key="v10-1151-def").load(QUESTIONS[1]) is None
        assert _cache(d, key="v10-1152-abc").load(QUESTIONS[1]) is None


def test_replay_keeps_the_order_and_ends():
    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d)
        _record(cache, GOOD)
        slept = []

        async def sleep(s):
            slept.append(s)

        cache.sleep = sleep

        async def go():
            return [e async for e in cache.replay(cache.load(QUESTIONS[1]))]

        out = asyncio.run(go())
        payloads = [json.loads(e[6:]) for e in out]
        assert [p.get("type", p.get("data")) for p in payloads] == \
            ["progress", "search", "courses", "有,這幾門", "SPECIAL_END_TOKEN"]
        assert abs(sum(slept) - cache.replay_sec) < 1e-9 and len(slept) == 4
        assert cache.hits == 1


LONG_ANSWER = "以下是星期三的課:\n\n| 課程名稱 | 時間 |\n|---|---|\n| 機器學習 | 三234 |\n| 資料庫 | 三56 |\n\n兩門不衝堂。"
STREAMED = GOOD[:-2] + [{"type": "answer_delta", "text": "以下是星期三的課:\n\n"},
                        {"type": "answer_retract"},
                        {"type": "answer_delta", "text": "| 課程名稱 | 時間 |\n"},
                        {"data": LONG_ANSWER}, GOOD[-1]]


def test_drafts_are_not_recorded_only_the_final_answer():
    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d)
        assert _record(cache, STREAMED)
        kinds = [json.loads(e["data"]).get("type", "text") for e in cache.load(QUESTIONS[1])["events"]]
        assert kinds == ["progress", "search", "courses", "text"], kinds


def _replay(cache) -> tuple[list[dict], list[float]]:
    slept = []

    async def sleep(s):
        slept.append(s)

    cache.sleep = sleep

    async def go():
        return [e async for e in cache.replay(cache.load(QUESTIONS[1]))]

    return [json.loads(e[6:]) for e in asyncio.run(go())], slept


def test_replay_with_stream_answer_shows_line_drafts_then_the_final_answer():
    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d)
        _record(cache, STREAMED)
        cache.stream_answer = True
        payloads, slept = _replay(cache)
        kinds = [p.get("type", "text") for p in payloads]
        drafts = [p["text"] for p in payloads if p.get("type") == "answer_delta"]
        assert kinds[:3] == ["progress", "search", "courses"] and kinds[-2:] == ["text", "text"]  # answer, end
        assert 1 <= len(drafts) <= 6 and all(t.endswith("\n") for t in drafts)
        assert LONG_ANSWER.startswith("".join(drafts)) and "".join(drafts) != LONG_ANSWER
        assert payloads[-2]["data"] == LONG_ANSWER and "answer_retract" not in kinds
        assert abs(sum(slept) - cache.replay_sec) < 1e-9   # same total length as without drafts


def test_replay_without_stream_answer_has_no_drafts():
    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d)
        _record(cache, STREAMED)
        payloads, _ = _replay(cache)
        assert "answer_delta" not in [p.get("type") for p in payloads]


def test_a_one_line_answer_replays_without_drafts():
    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d)
        _record(cache, GOOD)
        cache.stream_answer = True
        payloads, _ = _replay(cache)
        assert "answer_delta" not in [p.get("type") for p in payloads]


# ── app.generate_streaming ───────────────────────────────────────────────────

class _Brain:
    """agent.brain_agent: the checkpointer's state per thread."""

    def __init__(self):
        self.threads: dict[str, list] = {}

    async def aget_state(self, config):
        class S:
            values = {"messages": list(self.threads.get(config["configurable"]["thread_id"], []))}
        return S()

    async def aupdate_state(self, config, update, as_node=None):
        self.threads.setdefault(config["configurable"]["thread_id"], []).extend(update["messages"])


class _Agent:
    def __init__(self):
        self.brain_agent = _Brain()
        self.asked: list[str] = []

    async def astream(self, question, thread_id=None):
        self.asked.append(question)
        yield {"type": "progress", "stage": "thinking", "text": "正在理解你的問題"}
        yield {"type": "courses", "courses": [{"course_id": "1151000000001"}]}
        self.brain_agent.threads[thread_id] = list(_MESSAGES)
        yield "有,這幾門"


def _payloads(events):
    return [json.loads(e[6:]) for e in events if e.startswith("data: ")]


def test_first_turn_records_then_another_session_replays_without_brain_or_queue():
    import app as app_module

    agent = _Agent()
    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d)
        gate = AskGate(1, 0)
        saved = app_module._agent, ask_gate._gate, demo_cache._cache
        app_module._agent, ask_gate._gate, demo_cache._cache = agent, gate, cache
        try:
            async def ask(q, sid):
                return _payloads([e async for e in app_module.generate_streaming(q, sid)])

            first = asyncio.run(ask("有沒有教 Python 的課？", "s-a"))
            assert agent.asked == ["有沒有教 Python 的課？"]
            assert first[-2] == {"data": "有,這幾門"}
            assert cache.load(QUESTIONS[1]) is not None and cache.recorded == 1

            holder = gate.join()                      # the Brain is busy and the queue is full
            hit = asyncio.run(ask("有沒有教python的課", "s-b"))
            assert agent.asked == ["有沒有教 Python 的課？"], "a hit must not reach the Brain"
            assert [p.get("type", p.get("data")) for p in hit] == \
                ["meta", "progress", "courses", "有,這幾門", "SPECIAL_END_TOKEN"], hit
            assert hit[0]["request_id"] != first[0]["request_id"] or hit[0]["request_id"] is None
            assert len(agent.brain_agent.threads["s-b"]) == 4, "the recorded turn is the session's history"
            assert agent.brain_agent.threads["s-b"][0].content == "有沒有教python的課"

            busy = asyncio.run(ask("有沒有教python的課", "s-b"))   # second turn: runs as usual (queue full)
            assert busy[1].get("error") == "ask_busy", busy
            holder.finish()

            other = asyncio.run(ask("統計學的評分方式是什麼？", "s-c"))   # not listed
            assert agent.asked[-1] == "統計學的評分方式是什麼？" and cache.load("統計學的評分方式是什麼？") is None
            assert cache.hits == 1
            assert other[-1] == {"data": "SPECIAL_END_TOKEN"}
        finally:
            app_module._agent, ask_gate._gate, demo_cache._cache = saved
    assert gate.status()["running"] == 0


def _ask_once(agent, cache, q, sid, on_event=None):
    import app as app_module

    saved = app_module._agent, ask_gate._gate, demo_cache._cache
    app_module._agent, ask_gate._gate, demo_cache._cache = agent, AskGate(1, 5), cache
    try:
        async def go():
            out = []
            async for e in app_module.generate_streaming(q, sid):
                out.append(e)
                if on_event:
                    on_event(e)
            return out
        return asyncio.run(go())
    finally:
        app_module._agent, ask_gate._gate, demo_cache._cache = saved


def test_saved_before_the_end_token_goes_out():
    """The page and the rebuild command hang up on the end token: the entry must exist by then."""
    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d)
        seen = []

        def on_event(e):
            if "SPECIAL_END_TOKEN" in e:
                seen.append(cache.load(QUESTIONS[1]) is not None)

        _ask_once(_Agent(), cache, QUESTIONS[1], "s-end", on_event)
        assert seen == [True]


def test_session_changed_during_the_answer_is_not_saved():
    from tools import session_profile

    class _Uploads(_Agent):
        async def astream(self, question, thread_id=None):
            async for x in super().astream(question, thread_id):
                session_profile._STORE[thread_id] = {"x": 1}     # transcript uploaded mid-answer
                yield x

    class _TwoTurns(_Agent):
        async def astream(self, question, thread_id=None):
            async for x in super().astream(question, thread_id):
                yield x
            self.brain_agent.threads[thread_id] = [HumanMessage("另一個分頁先問的", id="h0")] + list(_MESSAGES)

    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d)
        try:
            _ask_once(_Uploads(), cache, QUESTIONS[1], "s-up")
        finally:
            session_profile._STORE.pop("s-up", None)
        assert cache.load(QUESTIONS[1]) is None
        _ask_once(_TwoTurns(), cache, QUESTIONS[1], "s-two")
        assert cache.load(QUESTIONS[1]) is None
        _ask_once(_Agent(), cache, QUESTIONS[1], "s-ok")
        assert cache.load(QUESTIONS[1]) is not None


def test_a_recording_failure_does_not_cut_the_answer():
    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d)

        def boom(self, event):
            raise ValueError("bad")

        saved = demo_cache.Recorder.observe
        demo_cache.Recorder.observe = boom
        try:
            out = _payloads(_ask_once(_Agent(), cache, QUESTIONS[1], "s-boom"))
        finally:
            demo_cache.Recorder.observe = saved
        assert out[-2] == {"data": "有,這幾門"} and out[-1] == {"data": "SPECIAL_END_TOKEN"}
        assert not any(p.get("error") for p in out)
        assert cache.load(QUESTIONS[1]) is None


def test_off_never_reads_or_writes_the_cache():
    import app as app_module

    agent = _Agent()
    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d, enabled=False)
        saved = app_module._agent, ask_gate._gate, demo_cache._cache
        app_module._agent, ask_gate._gate, demo_cache._cache = agent, AskGate(1, 5), cache
        try:
            async def ask(q, sid):
                return [e async for e in app_module.generate_streaming(q, sid)]

            asyncio.run(ask("有沒有教 Python 的課？", "s-off"))
            asyncio.run(ask("有沒有教 Python 的課？", "s-off2"))
        finally:
            app_module._agent, ask_gate._gate, demo_cache._cache = saved
        assert len(agent.asked) == 2 and cache.recorded == 0 and cache.status() == {"enabled": False}


def test_a_read_only_directory_replays_but_does_not_record():
    """The deployed app mounts the directory read-only: entries are replayed, missing ones are answered
    as usual and not recorded (ops.demo_cache rebuild records)."""
    import os

    with tempfile.TemporaryDirectory() as d:
        _record(_cache(d), GOOD)                  # an entry for QUESTIONS[1], written while writable
        os.chmod(d, 0o500)
        try:
            cache = _cache(d)
            if os.access(d, os.W_OK):
                return "running as root: the directory stays writable"
            assert not cache.writable()
            agent = _Agent()
            hit = _payloads(_ask_once(agent, cache, QUESTIONS[1], "s-ro-hit"))
            assert agent.asked == [] and hit[-1] == {"data": "SPECIAL_END_TOKEN"}
            _ask_once(agent, cache, QUESTIONS[0], "s-ro-miss")
            assert agent.asked == [QUESTIONS[0]] and cache.load(QUESTIONS[0]) is None
            assert cache.recorded == 0 and cache.hits == 1 and cache.status()["records"] is False
        finally:
            os.chmod(d, 0o700)


def test_rebuild_records_each_question_through_the_app_path():
    from ops import demo_cache as ops_cache

    import app as app_module

    class _FailsFirst(_Agent):
        async def astream(self, question, thread_id=None):
            if question == QUESTIONS[0]:
                yield {"type": "validation", "status": "corrected", "message": "x", "issues": []}
            async for x in super().astream(question, thread_id):
                yield x

    with tempfile.TemporaryDirectory() as d:
        cache = _cache(d)
        _record(cache, GOOD)                       # an old entry: rebuild replaces it, it is not replayed
        old = cache.load(QUESTIONS[1])["recorded_at"]
        agent = _FailsFirst()
        saved = app_module._agent, ask_gate._gate, demo_cache._cache
        app_module._agent, ask_gate._gate, demo_cache._cache = agent, AskGate(1, 5), cache
        try:
            failed = asyncio.run(ops_cache.record(cache, [0, 1]))
        finally:
            app_module._agent, ask_gate._gate, demo_cache._cache = saved
        assert failed == [1], failed
        assert agent.asked == QUESTIONS, "both asked; the old entry was deleted first, not replayed"
        assert cache.load(QUESTIONS[0]) is None and cache.load(QUESTIONS[1]) is not None
        assert cache.load(QUESTIONS[1])["recorded_at"] >= old


def test_the_data_key_comes_from_the_release_meta():
    import course_search.store as store
    from tools import retrieve

    meta = {"semester": "115-1", "embedding_text_hash:e5": "abc", "embedding_hf_id:e5": "x"}
    saved, saved_engine = store.release_meta_pg, retrieve._engine
    store.release_meta_pg = lambda dsn: dict(meta)
    retrieve._engine = None
    try:
        k1 = demo_cache.release_data_key()
        meta["embedding_text_hash:e5"] = "def"
        k2 = demo_cache.release_data_key()
        meta.pop("embedding_text_hash:e5")
        from tests._runner import raises

        with raises(RuntimeError):
            demo_cache.release_data_key()
        # the app: the loaded search's meta, no query
        class _Engine:
            class bundle:
                meta = {"embedding_text_hash:e5": "abc"}

        def no_query(dsn):
            raise AssertionError("the app must not query PostgreSQL for the key")

        store.release_meta_pg = no_query
        retrieve._engine = _Engine()
        assert demo_cache.release_data_key() == k1
    finally:
        store.release_meta_pg, retrieve._engine = saved, saved_engine
    import paths as P

    assert k1.startswith(f"v{P.SCHEMA_VERSION}-{P.COURSE_YEAR}{P.COURSE_SEMESTER}-") and k1 != k2


def test_demo_endpoint():
    from fastapi.testclient import TestClient

    import app as app_module

    with tempfile.TemporaryDirectory() as d:
        saved = demo_cache._cache
        try:
            demo_cache._cache = _cache(d, enabled=False)
            body = TestClient(app_module.app).get("/api/demo").json()
            assert body == {"enabled": False, "questions": []}
            demo_cache._cache = _cache(d)
            body = TestClient(app_module.app).get("/api/demo").json()
            assert body == {"enabled": True, "questions": QUESTIONS}
        finally:
            demo_cache._cache = saved


if __name__ == "__main__":
    run(globals())
