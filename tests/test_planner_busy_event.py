"""A planner that cannot answer ends the answer with a busy error, not a search on the raw sentence.

    uv run python -m tests.test_planner_busy_event

retrieve_tool raises PlannerBusy / PlannerUnavailable; LangGraph's ToolNode passes it on (its default
handler only catches invalid tool calls), SafeAgentExecutor turns it into AgentFailure with the error
code, and app.py sends the error event with the request id. A real create_react_agent graph runs here.
"""
from __future__ import annotations

from langchain_core.messages import AIMessage

from course_search.planner_gate import BUSY_MESSAGE, UNAVAILABLE_MESSAGE, PlannerBusy, PlannerUnavailable
from harness.agent_wrapper import describe_failure
from tests._runner import run
from tests.test_stream_validation import _call, _graph


def _planner_graph(exc: Exception, replies: list):
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.tools import tool
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.prebuilt import create_react_agent

    class _Model(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    state = {"raise": True}

    @tool("retrieve_tool")
    def fake_retrieve(query: str) -> str:
        """假的 retrieve_tool:第一次規劃器忙碌。"""
        if state["raise"]:
            state["raise"] = False
            raise exc
        return "1. 統計學｜course_id:1151703001001"

    from agents.brain_agent import _trim_history     # the production hook: it patches the failed tool call

    return create_react_agent(_Model(responses=replies), tools=[fake_retrieve], checkpointer=InMemorySaver(),
                              pre_model_hook=_trim_history)


def _browser_events(graph) -> tuple[list[dict], str]:
    import json

    from fastapi.testclient import TestClient

    import app as app_module

    original = app_module._agent
    app_module._agent = _graph(graph)
    try:
        r = TestClient(app_module.app, raise_server_exceptions=False).get(
            "/api/ask", params={"question": "週三下午的統計", "session_id": "s-busy"})
    finally:
        app_module._agent = original
    return [json.loads(x[6:]) for x in r.text.splitlines() if x.startswith("data: ")], r.headers.get("x-request-id", "")


def test_describe_failure_uses_the_planner_code():
    assert describe_failure(PlannerBusy("queue_full", 15.0)) == (BUSY_MESSAGE, "planner_busy")
    assert describe_failure(PlannerUnavailable("http_500", 0.1)) == (UNAVAILABLE_MESSAGE, "planner_unavailable")


def test_browser_gets_the_busy_code_and_request_id():
    events, rid = _browser_events(_planner_graph(PlannerBusy("timeout", 15.0), [_call("c1"), AIMessage(content="x")]))
    errors = [e for e in events if "error" in e]
    assert errors == [{"data": BUSY_MESSAGE, "error": "planner_busy", "request_id": rid}], events
    assert rid and events[-1] == {"data": "SPECIAL_END_TOKEN"}
    assert not [e for e in events if e.get("type") == "courses"]          # nothing searched


def test_browser_gets_the_unavailable_code():
    events, rid = _browser_events(_planner_graph(PlannerUnavailable("bad_json", 1.0),
                                                 [_call("c1"), AIMessage(content="x")]))
    assert [e for e in events if "error" in e] == [{"data": UNAVAILABLE_MESSAGE, "error": "planner_unavailable",
                                                    "request_id": rid}]


def test_the_next_question_in_the_same_session_still_works():
    """The failed tool call has no ToolMessage in the checkpoint; the next turn must not break on it."""
    graph = _planner_graph(PlannerBusy("queue_full", 15.0),
                           [_call("c1"), _call("c2"), AIMessage(content="有統計學 1151703001001")])
    g = _graph(graph)
    first = list(_collect_raw(g, "t-busy"))
    from harness import AgentFailure

    assert any(isinstance(x, AgentFailure) and x.code == "planner_busy" for x in first)
    second = [x for x in _collect_raw(g, "t-busy") if isinstance(x, str)]
    assert any("1151703001001" in x for x in second), second


def _collect_raw(g, thread_id):
    import asyncio

    async def go():
        return [x async for x in g.astream("週三下午的統計", thread_id=thread_id)]

    return asyncio.run(go())


def test_invoke_returns_the_busy_message():
    out = _graph(_planner_graph(PlannerBusy("timeout", 15.0), [_call("c1"), AIMessage(content="x")])).invoke(
        "週三下午的統計", thread_id="t-inv-busy")
    assert out == BUSY_MESSAGE, out


if __name__ == "__main__":
    run(globals())
