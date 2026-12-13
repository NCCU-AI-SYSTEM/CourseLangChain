"""P0-6:串流(/api/ask 預設)與非串流兩條路徑,最終答案送出前都要過 grounding 與 L3。

跑:`uv run python -m tests.test_stream_validation`(在 CourseLangChain/ 下)
不需要 LLM、資料庫:`brain_agent` 換成假的,只吐預先排好的 astream_events。
"""
from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import main
from harness import SafeAgentExecutor
from harness.grounding import FALLBACK_HEADER, SAFE_FALLBACK_MSG, tool_outputs_from_messages
from main import CourseLangGraph
from tests._runner import run
from tools.retrieve import retrieve_tool

# 當期資料庫查詢預設當成「都存在」:測試用的課號是編的,結果不能取決於跑測試的機器有沒有資料庫
# (有資料庫時會被正確判成不在當期)。要測查詢行為的測試自己換掉再換回來。
main._existing_course_ids = lambda ids: set(ids)

RETRIEVE_OUT = "\n".join([
    "1. 機器學習｜course_id: 1151703001001｜時間: 三234｜老師: 王小明｜學分: 3",
    "2. 資料庫系統｜course_id: 1151703002001｜時間: 二56｜老師: 李大華｜學分: 3",
])
TABLE_HEAD = "| 課程名稱 | 上課時間 | 授課老師 |\n|----------|----------|----------|\n"


class _State:
    def __init__(self, messages):
        self.values = {"messages": messages}


class _FakeBrain:
    """只實作 astream 用到的兩個方法。"""

    def __init__(self, events, history=None, state_error=None):
        self.events = events
        self.history = history or []
        self.state_error = state_error

    async def astream_events(self, payload, config=None, version=None):
        for e in self.events:
            if isinstance(e, BaseException):
                raise e
            yield e

    async def aget_state(self, config):
        if self.state_error:
            raise self.state_error
        return _State(self.history)


def _tool_events(name: str, output: str, run_id: str = "r1") -> list[dict]:
    return [
        {"event": "on_tool_start", "name": name, "run_id": run_id},
        {"event": "on_tool_end", "name": name, "run_id": run_id, "data": {"output": output}},
    ]


def _final(content: str) -> dict:
    # 只有 agent 節點的 on_chat_model_end 會被當成最終答案(main.AGENT_NODE)
    return {"event": "on_chat_model_end", "data": {"output": AIMessage(content=content)}, "parent_ids": [],
            "metadata": {"langgraph_node": main.AGENT_NODE}}


def _graph(brain) -> CourseLangGraph:
    g = object.__new__(CourseLangGraph)
    g.brain_agent = brain
    g.executor = SafeAgentExecutor(brain)
    return g


def _collect(g: CourseLangGraph, question: str = "給我機器學習的課") -> list:
    async def go():
        return [x async for x in g.astream(question, thread_id="t-test")]

    return asyncio.run(go())


def _texts(items: list) -> list[str]:
    return [x for x in items if isinstance(x, str)]


def _validation(items: list) -> list[dict]:
    return [x for x in items if isinstance(x, dict) and x.get("type") == "validation"]


# ── 串流 ────────────────────────────────────────────────────────────────────

def test_stream_grounded_answer_unchanged_no_event() -> None:
    answer = TABLE_HEAD + "| 機器學習 | 三234 | 王小明 |"
    items = _collect(_graph(_FakeBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT) + [_final(answer)])))
    assert _texts(items) == [answer]
    assert _validation(items) == []


def test_stream_fabricated_course_id_replaced() -> None:
    answer = "推薦 1151999999999,老師很好。"
    items = _collect(_graph(_FakeBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT) + [_final(answer)])))
    texts = _texts(items)
    assert len(texts) == 1 and FALLBACK_HEADER in texts[0] and "1151999999999" not in texts[0]
    (event,) = _validation(items)
    assert event["status"] == "replaced" and event["message"]
    assert {"code": "unknown_course_id", "course": "1151999999999"} in event["issues"]
    # 順序:候選課卡片 → 文字 → validation
    kinds = [x["type"] if isinstance(x, dict) else "text" for x in items if not (isinstance(x, dict) and x.get("type") in ("status", "progress"))]
    assert kinds == ["courses", "text", "validation"]


def test_stream_wrong_time_corrected() -> None:
    answer = TABLE_HEAD + "| 機器學習 | 四234 | 王小明 |\n| 資料庫系統 | 二56 | 李大華 |"
    items = _collect(_graph(_FakeBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT) + [_final(answer)])))
    (text,) = _texts(items)
    assert "| 機器學習 | 三234 | 王小明 |" in text and "四234" not in text
    (event,) = _validation(items)
    assert event["status"] == "corrected"
    assert event["issues"] == [{"code": "time_mismatch", "course": "機器學習"}]


def test_stream_answer_without_any_tool_call_replaced() -> None:
    # 模型沒查就自己列課(最典型的幻覺)
    answer = TABLE_HEAD + "| 深度學習導論 | 三234 | 王小明 |"
    items = _collect(_graph(_FakeBrain([_final(answer)])))
    assert _texts(items) == [SAFE_FALLBACK_MSG]
    assert _validation(items)[0]["status"] == "replaced"


def test_stream_l3_registry_now_runs() -> None:
    # 既有的 schedule_no_conflict 先前只在非串流路徑跑
    import tools.schedule_tool  # noqa: F401 — 觸發 register_validator

    out = "\n".join([
        "1. 機器學習｜course_id: 1151703001001｜時間: 三234｜老師: 王小明｜學分: 3",
        "2. 深度學習｜course_id: 1151703003001｜時間: 三34｜老師: 林老師｜學分: 3",
    ])
    answer = ("### 方案 1(共 6 學分,上課日:三)\n| 課程名稱 | 上課時間 | 授課老師 | 學分 |\n"
              "|----------|----------|----------|------|\n| 機器學習 | 三234 | 王小明 | 3 |\n| 深度學習 | 三34 | 林老師 | 3 |")
    items = _collect(_graph(_FakeBrain(_tool_events(retrieve_tool.name, out) + [_final(answer)])))
    # check_output 失敗時送出該驗證器登記的 user_message(衝堂檢查有登記)
    from harness import output_validator as ov

    expected = ov._VALIDATORS["schedule_no_conflict"].user_message or main._INVALID_OUTPUT_MSG
    assert _texts(items) == [expected]
    (event,) = _validation(items)
    assert event["status"] == "replaced" and event["issues"][0]["code"] == "l3_rejected"


def test_stream_thread_evidence_counts() -> None:
    # 前一輪查到的課,這一輪沒呼叫工具直接引用 → 不算捏造(總控決定:證據取整個 thread)
    history = [HumanMessage(content="找機器學習"),
               ToolMessage(content=RETRIEVE_OUT, name=retrieve_tool.name, tool_call_id="c1"),
               AIMessage(content="..."), HumanMessage(content="第一門的課號?")]
    answer = "第一門是機器學習,課號 1151703001001,星期三 234 節。"
    items = _collect(_graph(_FakeBrain([_final(answer)], history=history)))
    assert _texts(items) == [answer] and _validation(items) == []


def test_stream_state_error_falls_back_to_turn_outputs() -> None:
    brain = _FakeBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT) + [_final("課號 1151703001001")],
                       state_error=RuntimeError("no checkpointer"))
    items = _collect(_graph(brain))
    assert _texts(items) == ["課號 1151703001001"]


def test_stream_grounding_crash_fails_closed() -> None:
    original = main.ground_answer

    def boom(*_a, **_k):
        raise ValueError("bug")

    main.ground_answer = boom
    try:
        items = _collect(_graph(_FakeBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT) + [_final("隨便")])))
    finally:
        main.ground_answer = original
    assert _texts(items) == [SAFE_FALLBACK_MSG]
    assert _validation(items)[0]["status"] == "replaced"


def test_stream_id_not_in_current_term_replaced() -> None:
    # course_info 的「找不到」訊息讓課號進了證據;當期資料庫查不到 → 仍要擋(取代 V2)
    original = main._existing_course_ids
    main._existing_course_ids = lambda ids: set()
    try:
        events = _tool_events("course_info_tool", "找不到這些課號(本學期資料中沒有): 1151999999999")
        items = _collect(_graph(_FakeBrain(events + [_final("推薦 1151999999999")])))
    finally:
        main._existing_course_ids = original
    assert "1151999999999" not in "".join(_texts(items))
    assert {"code": "course_id_not_in_term", "course": "1151999999999"} in _validation(items)[0]["issues"]



def test_stream_user_id_from_earlier_turn_allowed() -> None:
    history = [HumanMessage(content="1151703009999 有開嗎"), AIMessage(content="查不到"),
               HumanMessage(content="那它是哪個系的")]
    answer = "1151703009999 本學期資料裡沒有,無法判斷開課系所。"
    items = _collect(_graph(_FakeBrain([_final(answer)], history=history)), question="那它是哪個系的")
    assert _texts(items) == [answer]


# ── 審查 pZ:當期查詢不能卡住 event loop(MEDIUM main.py:173)────────────────────

def test_stream_lookup_runs_off_the_event_loop() -> None:
    import time as _time

    original = main._existing_course_ids
    main._existing_course_ids = lambda ids: (_time.sleep(0.6), set(ids))[1]
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.05)
            ticks += 1

    async def go():
        t = asyncio.create_task(ticker())
        g = _graph(_FakeBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT) + [_final("課號 1151703001001")]))
        out = [x async for x in g.astream("q", thread_id="t-loop")]
        t.cancel()
        return out

    try:
        items = asyncio.run(go())
    finally:
        main._existing_course_ids = original
    assert _texts(items) == ["課號 1151703001001"]
    assert ticks >= 6, ticks  # 0.6 秒的查詢期間 event loop 仍在跑


def test_term_lookup_sets_connect_and_statement_timeouts() -> None:
    import psycopg2

    from tools import session_schedule

    seen: dict = {}

    def fake_connect(*args, **kwargs):
        seen.update(kwargs)
        raise psycopg2.OperationalError("refused")

    original = psycopg2.connect
    psycopg2.connect = fake_connect
    try:
        try:
            session_schedule.existing_course_ids(["1151703001001"])
        except psycopg2.OperationalError:
            pass
    finally:
        psycopg2.connect = original
    assert seen.get("connect_timeout") and "statement_timeout" in seen.get("options", "")


# ── 審查 pZ:checkpointer 存驗證後的答案(MEDIUM main.py:337);真的 graph 跑兩輪 ──────

def _real_graph(replies: list):
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.tools import tool
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.prebuilt import create_react_agent

    class _Model(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    @tool("retrieve_tool")
    def fake_retrieve(query: str) -> str:
        """假的 retrieve_tool。"""
        return RETRIEVE_OUT

    return create_react_agent(_Model(responses=replies), tools=[fake_retrieve], checkpointer=InMemorySaver())


def _call(cid: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": "retrieve_tool", "args": {"query": "x"}, "id": cid}])


def test_real_graph_stores_validated_answer_and_reads_history() -> None:
    graph = _real_graph([_call("c1"), AIMessage(content="推薦 1151999999999"),
                         AIMessage(content="第一門是 1151703001001,星期三上課。")])
    g = _graph(graph)
    first = _collect(g, "給我機器學習的課")
    (text,) = _texts(first)
    assert FALLBACK_HEADER in text and "1151999999999" not in text
    cfg = g._base_config("t-test")
    stored = [m for m in graph.get_state(cfg).values["messages"] if m.type == "ai"][-1]
    assert stored.content == text  # 下一輪模型讀到的是使用者看到的版本
    # 第二輪沒有呼叫工具,引用第一輪 retrieve 的課 → 從真的 checkpointer 讀到前一輪的 ToolMessage
    second = _collect(g, "第一門是哪個課號")
    assert _texts(second) == ["第一門是 1151703001001,星期三上課。"] and _validation(second) == []


def test_invoke_stores_validated_answer() -> None:
    graph = _real_graph([_call("c1"), AIMessage(content="推薦 1151999999999")])
    g = _graph(graph)
    out = g.invoke("給我機器學習的課", thread_id="t-inv")
    stored = [m for m in graph.get_state(g._base_config("t-inv")).values["messages"] if m.type == "ai"][-1]
    assert FALLBACK_HEADER in out and stored.content == out


class _RecordingBrain(_FakeBrain):
    def __init__(self, events, history):
        super().__init__(events, history=history)
        self.updates: list = []

    async def aupdate_state(self, config, values):
        self.updates.append(values)


def test_stream_stores_validated_answer_when_client_disconnects() -> None:
    # pZ 複查 LOW:客戶端在答案送出後斷線,generator 被關掉,仍要寫回驗證後的版本
    original = "推薦 1151999999999"
    brain = _RecordingBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT) + [_final(original)],
                            history=[HumanMessage(content="q"), AIMessage(content=original, id="ai-1")])

    async def go():
        gen = _graph(brain).astream("q", thread_id="t-dc")
        async for item in gen:
            if isinstance(item, str):
                await gen.aclose()  # 模擬 Starlette 在斷線時關掉 generator
                return item

    text = asyncio.run(go())
    assert FALLBACK_HEADER in text
    (update,) = brain.updates
    (msg,) = update["messages"]
    assert msg.id == "ai-1" and msg.content == text


def test_stream_does_not_overwrite_a_different_last_message() -> None:
    # 斷線太早、最終答案還沒寫進 checkpointer 時,最後一則 AI 訊息是別的(例如帶 tool_calls 的那則),不能蓋掉
    brain = _RecordingBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT) + [_final("推薦 1151999999999")],
                            history=[HumanMessage(content="q"), AIMessage(content="", id="ai-call")])
    _collect(_graph(brain))
    assert brain.updates == []


# ── rebase 到 harness-v2 之後:整體逾時與查詢失敗(pZ 第四輪 LOW)──────────────────

def test_stream_deadline_leaves_room_for_grounding() -> None:
    # 模型的答案在整體期限前到了,核對(當期查詢最壞約 4 秒)跨過期限,答案仍要送出
    import time as _time

    original = main._existing_course_ids
    main._existing_course_ids = lambda ids: (_time.sleep(0.6), set(ids))[1]
    g = _graph(_FakeBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT) + [_final("課號 1151703001001")]))
    g.executor = SafeAgentExecutor(g.brain_agent, timeout_sec=0.3)
    try:
        items = _collect(g)
    finally:
        main._existing_course_ids = original
    assert _texts(items) == ["課號 1151703001001"], _texts(items)


def test_stream_grace_is_bounded() -> None:
    # 寬限也有上限:核對卡得比寬限還久,照樣回逾時訊息,不會無限等
    import time as _time

    from harness import TIMEOUT_MESSAGE

    original, grace = main._existing_course_ids, main._GROUNDING_GRACE_SEC
    main._existing_course_ids = lambda ids: (_time.sleep(0.8), set(ids))[1]
    main._GROUNDING_GRACE_SEC = 0.2
    g = _graph(_FakeBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT) + [_final("課號 1151703001001")]))
    g.executor = SafeAgentExecutor(g.brain_agent, timeout_sec=0.1)
    try:
        items = _collect(g)
    finally:
        main._existing_course_ids, main._GROUNDING_GRACE_SEC = original, grace
    assert _texts(items) == [TIMEOUT_MESSAGE], _texts(items)


def test_stream_lookup_raising() -> None:
    # 串流層:當期查詢 raise 時,有工具事實支撐的課號放行,只在工具錯誤回顯裡的課號換掉
    def broken(ids):
        raise RuntimeError("db down")

    original = main._existing_course_ids
    main._existing_course_ids = broken
    try:
        ok = _collect(_graph(_FakeBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT) + [_final("課號 1151703001001")])))
        echo = _tool_events("schedule_tool", "ERROR: 這些 id 都找不到:1151999999999")
        bad = _collect(_graph(_FakeBrain(echo + [_final("推薦 1151999999999")])))
    finally:
        main._existing_course_ids = original
    assert _texts(ok) == ["課號 1151703001001"] and _validation(ok) == []
    assert "1151999999999" not in "".join(_texts(bad))
    assert {"code": "unverified_course_id", "course": "1151999999999"} in _validation(bad)[0]["issues"]


def _browser_events(brain, timeout_sec: float = 5.0) -> tuple[list[dict], str]:
    """經過 app.py 的 /api/ask,回傳瀏覽器收到的 SSE 事件與 request id。"""
    import json

    from fastapi.testclient import TestClient

    import app as app_module

    g = _graph(brain)
    g.executor = SafeAgentExecutor(brain, timeout_sec=timeout_sec)
    original = app_module._agent
    app_module._agent = g
    try:
        r = TestClient(app_module.app, raise_server_exceptions=False).get(
            "/api/ask", params={"question": "給我機器學習的課", "session_id": "s-p06"})
    finally:
        app_module._agent = original
    return [json.loads(x[6:]) for x in r.text.splitlines() if x.startswith("data: ")], r.headers.get("x-request-id", "")


def test_l2_failures_keep_error_and_request_id() -> None:
    # L3 留在 _stream_events 裡,外層 yield 的 AgentFailure 不經過核對,錯誤事件照樣帶 error 與 request_id
    import time as _time

    from harness import TIMEOUT_MESSAGE
    from harness.agent_wrapper import ERROR_MESSAGE

    events, rid = _browser_events(_FakeBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT) + [RuntimeError("boom")]))
    assert [e for e in events if "error" in e] == [{"data": ERROR_MESSAGE, "error": "RuntimeError", "request_id": rid}]
    assert rid and events[-1] == {"data": "SPECIAL_END_TOKEN"}

    # 核對(當期查詢)比寬限還久:送逾時錯誤,還沒核對完的答案不會送出
    original, grace = main._existing_course_ids, main._GROUNDING_GRACE_SEC
    main._existing_course_ids = lambda ids: (_time.sleep(0.8), set(ids))[1]
    main._GROUNDING_GRACE_SEC = 0.2
    try:
        events, rid = _browser_events(
            _FakeBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT) + [_final("推薦課號 1151703001001")]), timeout_sec=0.1)
    finally:
        main._existing_course_ids, main._GROUNDING_GRACE_SEC = original, grace
    assert [e for e in events if "error" in e] == [{"data": TIMEOUT_MESSAGE, "error": "timeout", "request_id": rid}]
    assert all("推薦課號" not in str(e) for e in events)

    # 正常更正的回答:一般文字加 validation 事件,不是錯誤
    events, _ = _browser_events(_FakeBrain(_tool_events(retrieve_tool.name, RETRIEVE_OUT)
                                           + [_final(TABLE_HEAD + "| 機器學習 | 四234 | 王小明 |")]))
    assert not [e for e in events if "error" in e]
    assert any(e.get("type") == "validation" and e["status"] == "corrected" for e in events)

# ── 非串流 ──────────────────────────────────────────────────────────────────

class _FakeGraph:
    def __init__(self, messages):
        self.messages = messages

    def invoke(self, payload, config=None):
        return {"messages": self.messages}


def test_invoke_fabricated_course_id_replaced() -> None:
    msgs = [HumanMessage(content="q"), ToolMessage(content=RETRIEVE_OUT, name=retrieve_tool.name, tool_call_id="c1"),
            AIMessage(content="推薦 1151999999999")]
    g = object.__new__(CourseLangGraph)
    g.executor = SafeAgentExecutor(_FakeGraph(msgs))
    out = g.invoke("給我機器學習的課", thread_id="t-test")
    assert FALLBACK_HEADER in out and "1151999999999" not in out


def test_executor_returns_thread_and_turn_tool_outputs() -> None:
    msgs = [HumanMessage(content="q1"), ToolMessage(content="old", name="a_tool", tool_call_id="1"),
            AIMessage(content="a1"), HumanMessage(content="q2"),
            ToolMessage(content="new", name="b_tool", tool_call_id="2"), AIMessage(content="a2")]
    result = SafeAgentExecutor(_FakeGraph(msgs)).run("q2")
    assert result["tool_outputs"] == [("a_tool", "old"), ("b_tool", "new")]
    assert result["turn_tool_outputs"] == [("b_tool", "new")]


def test_tool_outputs_from_messages_handles_list_content() -> None:
    msgs = [HumanMessage(content="q"), ToolMessage(content=[{"type": "text", "text": "x"}], name="t", tool_call_id="1")]
    thread, turn = tool_outputs_from_messages(msgs)
    assert thread == [("t", "x")] and turn == [("t", "x")]


if __name__ == "__main__":
    run(globals())
