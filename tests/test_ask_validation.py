"""/api/ask without a question is rejected with 422 before anything calls the LLM.

    uv run python -m tests.test_ask_validation
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests._runner import run


class _Agent:
    """Stands in for CourseLangGraph and records every call that would reach the LLM."""

    def __init__(self):
        self.asked: list[str] = []

    async def astream(self, question, thread_id=None):
        self.asked.append(question)
        yield "ok"

    def invoke(self, question, thread_id=None):
        self.asked.append(question)
        return "ok"


def _get(params: dict) -> tuple[int, _Agent]:
    import app as app_module

    agent, original = _Agent(), app_module._agent
    app_module._agent = agent
    try:
        r = TestClient(app_module.app, raise_server_exceptions=False).get("/api/ask", params=params)
    finally:
        app_module._agent = original
    return r.status_code, agent


def _assert_rejected(params: dict) -> None:
    for stream in ("true", "false"):
        status, agent = _get({**params, "stream": stream})
        assert status == 422, (params, stream, status)
        assert agent.asked == [], (params, stream, agent.asked)


def test_missing_question_is_rejected():
    _assert_rejected({})
    _assert_rejected({"session_id": "s-empty"})


def test_empty_question_is_rejected():
    _assert_rejected({"question": ""})


def test_blank_question_is_rejected():
    _assert_rejected({"question": "  \n\t"})
    _assert_rejected({"question": "　"})           # full-width space


def test_a_question_still_reaches_the_agent():
    for question in ("你好", " 微積分 ", "A"):
        status, agent = _get({"question": question})
        assert status == 200 and agent.asked == [question], (question, status, agent.asked)


if __name__ == "__main__":
    run(globals())
