"""回答過程的進度事件:progress(喚醒模型、思考、工具、結果)與 search(檢索的篩選過程)。

跑:`uv run python -m tests.test_stream_progress`(在 CourseLangChain/ 下)
不需要 LLM、資料庫:brain_agent 換成假的,/api/ps 用 httpx 的 MockTransport。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

import main
from agents import progress_phrases
from agents import stream_progress as progress
from course_search.condition_result import ConditionResult
from course_search.pipeline import Config, SearchDiag, V4Search
from course_search.planner import Plan
from harness import SafeAgentExecutor
from main import CourseLangGraph
from tests._runner import run
from tools import search_progress
from tools.retrieve import retrieve_tool
from tools.schedule_tool import schedule_tool

main._existing_course_ids = lambda ids: set(ids)

RETRIEVE_OUT = "\n".join([
    "1. 機器學習｜course_id: 1151703001001｜時間: 三234｜老師: 王小明｜學分: 3",
    "2. 資料庫系統｜course_id: 1151703002001｜時間: 二56｜老師: 李大華｜學分: 3",
])


# ── /api/ps ──────────────────────────────────────────────────────────────────

def test_ps_url_is_next_to_the_openai_base():
    assert progress.ps_url("http://host:11434/v1") == "http://host:11434/api/ps"
    assert progress.ps_url("http://host:11434/v1/") == "http://host:11434/api/ps"
    assert progress.ps_url("https://generativelanguage.example/v1beta/openai/") is None
    assert progress.ps_url("") is None


def test_model_state_reads_the_loaded_models():
    loaded = {"models": [{"name": "gemma4:31b", "model": "gemma4:31b"}]}
    assert progress.model_state(loaded, "gemma4:31b") == progress.LOADED
    assert progress.model_state({"models": [{"name": "qwen:latest"}]}, "qwen") == progress.LOADED
    assert progress.model_state({"models": []}, "gemma4:31b") == progress.COLD
    # 列了別的模型:可能是別名或 tag 寫法不同,不說在喚醒
    assert progress.model_state({"models": [{"name": "gemma4:e4b"}]}, "gemma4:31b") == progress.UNKNOWN
    assert progress.model_state({"error": "x"}, "gemma4:31b") == progress.UNKNOWN
    assert progress.model_state(None, "gemma4:31b") == progress.UNKNOWN


def _with_transport(handler):
    real = httpx.AsyncClient

    def client(**kw):
        return real(transport=httpx.MockTransport(handler), **kw)

    httpx.AsyncClient = client
    return real


def test_brain_state_asks_ps_with_the_key_and_never_raises():
    seen = {}

    def ok(request):
        seen["url"], seen["auth"] = str(request.url), request.headers.get("authorization")
        return httpx.Response(200, json={"models": []})

    real = _with_transport(ok)
    try:
        state = asyncio.run(progress.brain_state("http://brain:1/v1", "gemma4:31b", "k"))
        assert state == progress.COLD
        assert seen == {"url": "http://brain:1/api/ps", "auth": "Bearer k"}

        httpx.AsyncClient = real
        _with_transport(lambda r: httpx.Response(404))
        assert asyncio.run(progress.brain_state("http://brain:1/v1", "m")) == progress.UNKNOWN

        def boom(request):
            raise httpx.ConnectError("refused")

        httpx.AsyncClient = real
        _with_transport(boom)
        assert asyncio.run(progress.brain_state("http://brain:1/v1", "m")) == progress.UNKNOWN
        assert asyncio.run(progress.brain_state("http://brain:1/v1", None)) == progress.UNKNOWN
    finally:
        httpx.AsyncClient = real


# ── 工具與中間文字的句子 ───────────────────────────────────────────────────────

def test_tool_lines_are_sentences_without_tool_names():
    labels = {"some_mcp_tool": "正在查 Moodle…"}
    q = progress.tool_text("retrieve_tool", {"input": {"query": "星期三下午英文授課", "config": {}}}, labels)
    assert q.startswith("先抓到你要星期三 13–18 點、") and "授課的課" in q, q
    assert progress.tool_text("retrieve_tool", {"input": {"query": "推薦好課"}}, labels) in progress_phrases.READING
    info = progress.tool_text("course_info_tool", {"input": {"course_ids": "1151703001001", "fields": "grading"}},
                              labels, {"1151703001001": "統計學"})
    assert "「統計學」" in info and "評分方式" in info
    assert "5 門候選課" in progress.tool_text("schedule_tool", {"input": {"course_ids": "1,2,3,4,5"}}, labels)
    assert progress.tool_text("my_schedule_tool", {"input": {"action": "view"}}, labels) in (
        "正在看你目前排了哪些課…", "正在打開你的課表看看…")
    assert progress.tool_text("some_mcp_tool", {}, labels) == "正在查 Moodle…"
    assert progress.tool_text("unknown_tool", {}, labels) is None


def test_tool_done_lines():
    assert progress.tool_done_text("retrieve_tool", RETRIEVE_OUT, courses=2) == "找到 2 門候選課"
    assert progress.tool_done_text("retrieve_tool", "沒有可列出的課程", courses=0) == "沒有找到完全符合的課"
    assert progress.tool_done_text("retrieve_tool", "ERROR: 暫時無法使用", courses=0) == "這一步沒有拿到資料"
    assert progress.tool_done_text("schedule_tool", "...", plans=3) == "排出 3 個方案"
    assert progress.tool_done_text("user_profile_tool", "...") is None
    assert progress.tool_done_text("retrieve_tool", "Error: boom", courses=0) == "這一步沒有拿到資料"
    assert progress.tool_done_text("schedule_tool", "...", plans=0, failed=True) == "這一步沒有拿到資料"


def test_note_keeps_the_first_sentence_and_drops_tool_call_text():
    is_call = main._is_tool_call_text
    assert progress.note_text("我先查星期三下午的課。再看評價。", is_call) == "我先查星期三下午的課。"
    assert progress.note_text('```json\n{"name": "retrieve_tool"}\n```', is_call) is None
    assert progress.note_text('{"name": "retrieve_tool", "arguments": {}}', is_call) is None
    assert progress.note_text("", is_call) is None
    assert len(progress.note_text("長" * 200, is_call)) == 60
    # 工具名、英文、課號、標記、推理標籤都不給學生看
    assert progress.note_text("我先用 retrieve_tool 查星期三的課。", is_call) is None
    assert progress.note_text("Let me search for courses.", is_call) is None
    assert progress.note_text("先查 1151703001001 的大綱。", is_call) is None
    assert progress.note_text("<think>使用者想要", is_call) is None
    assert progress.note_text("好的,我先查查看!", is_call) == "好的，我先查查看！"


# ── 串流 ────────────────────────────────────────────────────────────────────

class _FakeBrain:
    """events: graph events; a float is a pause (seconds) before the next one, like a model that is loading."""

    def __init__(self, events):
        self.events = events

    async def astream_events(self, payload, config=None, version=None):
        for e in self.events:
            if isinstance(e, float):
                await asyncio.sleep(e)
                continue
            await asyncio.sleep(0.001)   # the real graph awaits between events too
            yield e

    async def aget_state(self, config):
        return SimpleNamespace(values={"messages": []})


def _graph(events) -> CourseLangGraph:
    brain = _FakeBrain(events)
    g = object.__new__(CourseLangGraph)
    g.brain_agent = brain
    g.executor = SafeAgentExecutor(brain)
    return g


def _brain_start() -> dict:
    return {"event": "on_chat_model_start", "parent_ids": [], "metadata": {"langgraph_node": main.AGENT_NODE}}


def _brain_end(content: str, tool_calls=None) -> dict:
    msg = AIMessage(content=content, tool_calls=tool_calls or [])
    return {"event": "on_chat_model_end", "data": {"output": msg}, "parent_ids": [],
            "metadata": {"langgraph_node": main.AGENT_NODE}}


SEARCH = {"conditions": [{"label": "星期", "text": "星期三"}], "funnel": [{"text": "全部課程", "left": 2}],
          "relaxed": [], "rank": "依主題「機器學習」排序", "shown": 2}


def _turn(name: str = retrieve_tool.name, output: str = RETRIEVE_OUT) -> list[dict]:
    call = {"name": name, "args": {"query": "星期三的機器學習"}, "id": "c1"}
    return [
        _brain_start(),
        _brain_end("我先查星期三的機器學習課。", [call]),
        {"event": "on_tool_start", "name": name, "run_id": "r1", "data": {"input": {"query": "星期三的機器學習"}}},
        {"event": "on_custom_event", "name": search_progress.PLAN_EVENT, "run_id": "r1",
         "data": {"text": "正在找星期三的機器學習相關的課…"}},
        {"event": "on_custom_event", "name": search_progress.SEARCH_EVENT, "run_id": "r1", "data": SEARCH},
        {"event": "on_tool_end", "name": name, "run_id": "r1", "data": {"output": output}},
        _brain_start(),
        _brain_end("| 課程名稱 | 上課時間 |\n|---|---|\n| 機器學習 | 三234 |"),
    ]


def _collect(g, state: str, delay: float = 0.0) -> list:
    async def fake_state(*a, **kw):
        await asyncio.sleep(delay)
        return state

    real = main.progress.brain_state
    main.progress.brain_state = fake_state
    try:
        async def go():
            return [x async for x in g.astream("星期三的機器學習", thread_id="t-progress")]

        return asyncio.run(go())
    finally:
        main.progress.brain_state = real


def _kinds(items: list) -> list[str]:
    out = []
    for x in items:
        if isinstance(x, str):
            out.append("text")
        elif x.get("type") == "progress":
            out.append(f"progress:{x['stage']}")
        else:
            out.append(x["type"])
    return out


def test_warm_model_turn_order():
    items = _collect(_graph(_turn()), progress.LOADED)
    assert _kinds(items) == ["progress:thinking", "progress:note", "status", "progress:tool", "progress:tool",
                             "search", "courses", "progress:tool_done", "progress:thinking", "text"]
    progress_texts = [x["text"] for x in items if isinstance(x, dict) and x.get("type") == "progress"]
    assert progress_texts == [progress.FIRST_THOUGHT, "我先查星期三的機器學習課。", "先抓到你要星期三的課，正在讀懂其他需求…",
                              "正在找星期三的機器學習相關的課…", "找到 2 門候選課", progress.NEXT_THOUGHT]
    tool_lines = [x for x in items if isinstance(x, dict) and x.get("stage") == "tool"]
    assert all(x["course"] is True for x in tool_lines)
    (search,) = [x for x in items if isinstance(x, dict) and x.get("type") == "search"]
    assert search == {"type": "search", **SEARCH}


def test_cold_model_says_it_is_waking_instead_of_thinking():
    items = _collect(_graph(_turn()), progress.COLD)
    first = items[0]
    assert first == {"type": "progress", "stage": "warming", "text": progress.WARM_TEXT,
                     "eta_sec": progress.WARM_ETA_SEC}
    assert _kinds(items).count("progress:thinking") == 1      # only the second Brain call


def test_cold_result_after_the_first_call_started_is_sent_while_it_loads():
    """/api/ps answers after the Brain call started: thinking first, then warming while no graph event comes."""
    events = _turn()
    events.insert(1, 0.3)   # the first Brain call is loading the model
    items = _collect(_graph(events), progress.COLD, delay=0.05)
    assert _kinds(items)[:2] == ["progress:thinking", "progress:warming"]


def test_cold_result_after_the_first_answer_is_ignored():
    items = _collect(_graph(_turn()), progress.COLD, delay=0.5)
    assert "warming" not in str(items)


def test_unknown_state_shows_nothing_about_the_model():
    items = _collect(_graph(_turn()), progress.UNKNOWN)
    assert _kinds(items)[0] == "progress:thinking"
    assert "warming" not in str(items)


def test_schedule_turn_reports_plan_count():
    items = _collect(_graph(_turn(schedule_tool.name, "沒有方案")), progress.LOADED)
    done = [x["text"] for x in items if isinstance(x, dict) and x.get("stage") == "tool_done"]
    assert done == ["這些課排不出符合條件的課表"]


def test_slow_ps_check_does_not_hold_up_the_answer():
    """/api/ps hangs: no event and no answer waits for it."""
    async def hang(*a, **kw):
        await asyncio.sleep(30)

    real = main.progress.brain_state
    main.progress.brain_state = hang
    try:
        async def go():
            return [x async for x in _graph(_turn()).astream("q", thread_id="t-slow")]

        loop = asyncio.new_event_loop()
        t0 = loop.time()
        items = loop.run_until_complete(go())
        elapsed = loop.time() - t0
        loop.close()
    finally:
        main.progress.brain_state = real
    assert elapsed < 1   # nothing waits for the check
    assert any(isinstance(x, str) for x in items)
    assert _kinds(items)[0] == "progress:thinking"


# ── search 事件的內容 ────────────────────────────────────────────────────────

def _course(cid, name, day, lang="中文"):
    meta = {"name": name, "unit": "資訊科學系", "point": 3.0, "lang": lang, "kind": 2, "lmt_kind": "",
            "sessions": [{"weekday": day, "start": 14, "end": 17}]}
    course = SimpleNamespace(course_id=cid, name=name, teacher="李大華", evaluation="", note="", sub_num=cid[-9:])
    return SimpleNamespace(course=course, course_id=cid, meta=meta, grading={"items": []}, restrictions=[])


def test_pipeline_counts_the_funnel_in_display_order():
    cat = [_course("1151000000001", "機器學習", 3, "英語"), _course("1151000000002", "機器學習", 3),
           _course("1151000000003", "資料庫", 3), _course("1151000000004", "會計", 1, "英語")]
    s = V4Search(cat, doc_fn=lambda c: c.course.name)
    plan = Plan(need="機器學習", cond=ConditionResult(must={"course_lang": ["英語"], "weekday": [3]}))
    s.search(plan, "星期三英語授課的機器學習", 10, Config(rerank=False, relax_min=1, merge_offerings=False))
    d = s.last_diag
    assert d.funnel == [("weekday", 3), ("course_lang", 1)]   # time first, whatever order the plan had
    assert d.funnel[-1][1] == d.full and d.scope is None


def test_search_event_text():
    plan = Plan(need="機器學習", cond=ConditionResult(must={"weekday": [3], "course_lang": ["英語"]}),
                prefs=[{"aspect": "grading", "want": "high"}])
    diag = SearchDiag(total=2813, hard=[("identity", 2700)], after_hard=2700, full=0,
                      funnel=[("weekday", 412), ("course_lang", 0)], steps=[("course_lang", 412)])
    result = SimpleNamespace(plan=plan, diag=diag, hits=[object()] * 12)
    ev = search_progress.search_event(result, 10)
    assert ev["funnel"] == [{"text": "全部課程", "left": 2813}, {"text": "扣掉身分不能修的課", "left": 2700},
                            {"text": "星期三", "left": 412}, {"text": "英語授課", "left": 0}]
    assert ev["relaxed"] == [{"label": "授課語言", "left": 412}]
    assert {"label": "主題", "text": "機器學習"} in ev["conditions"]
    assert {"label": "偏好", "text": "給分高"} in ev["conditions"]
    assert ev["rank"] == "依主題「機器學習」排序，再依偏好調整" and ev["shown"] == 10
    # 不露內部代碼
    assert "weekday" not in str(ev) and "course_lang" not in str(ev) and "identity" not in str(ev)


def test_search_event_says_a_weekday_bound_time_once():
    """The rules give 週三下午 as slot and as weekday: the funnel and the chips show 星期三 13–18 點 once."""
    slot = [{"weekday": [3], "hour_range": [13, 18]}]
    plan = Plan(cond=ConditionResult(must={"weekday": [3], "slot": slot, "course_lang": ["英語"]}))
    diag = SearchDiag(total=2813, after_hard=2813, full=71,
                      funnel=[("weekday", 611), ("slot", 331), ("course_lang", 71)])
    ev = search_progress.search_event(SimpleNamespace(plan=plan, diag=diag, hits=[]), 10)
    assert [s["left"] for s in ev["funnel"]] == [2813, 331, 71]
    assert [c["label"] for c in ev["conditions"]] == ["星期與時段", "授課語言"]


def test_search_event_reaches_astream_events_as_a_custom_event():
    plan = Plan(need="統計")
    result = SimpleNamespace(plan=plan, diag=SearchDiag(total=5, after_hard=5, full=5), hits=[])

    @tool("fake_search")
    def fake_search(query: str, config: RunnableConfig = None) -> str:
        """fake"""
        search_progress.emit(result, 10)
        return "ok"

    async def go():
        return [e async for e in fake_search.astream_events({"query": "x"}, version="v2")]

    events = asyncio.run(go())
    custom = [e for e in events if e["event"] == "on_custom_event"]
    assert len(custom) == 1 and custom[0]["name"] == search_progress.SEARCH_EVENT
    assert custom[0]["data"]["funnel"] == [{"text": "全部課程", "left": 5}]


def test_plan_sentence_reaches_astream_events():
    @tool("fake_plan")
    def fake_plan(query: str) -> str:
        """fake"""
        search_progress.emit_plan(Plan(need="機器學習", cond=ConditionResult(must={"weekday": [3]})))
        return "ok"

    async def go():
        return [e async for e in fake_plan.astream_events({"query": "x"}, version="v2")]

    custom = [e for e in asyncio.run(go()) if e["event"] == "on_custom_event"]
    assert len(custom) == 1 and custom[0]["name"] == search_progress.PLAN_EVENT
    assert "機器學習" in custom[0]["data"]["text"] and "星期三" in custom[0]["data"]["text"]


def test_emit_outside_a_run_is_silent():
    result = SimpleNamespace(plan=Plan(), diag=None, hits=[])
    search_progress.emit(result, 10)


if __name__ == "__main__":
    run(globals())
