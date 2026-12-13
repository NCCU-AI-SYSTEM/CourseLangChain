"""BRAIN_REASONING_EFFORT: unset keeps the request as before; set adds reasoning_effort to the Brain's calls only.

    uv run python -m tests.test_brain_reasoning

No LLM: the agent is built in a child process (it is built at import time from the env) and only the
request payload is read, nothing is sent.
"""
import json
import os
import subprocess
import sys

from tests._runner import run

_SNIPPET = """
import dotenv
dotenv.load_dotenv = lambda *a, **k: False   # paths.py 會用 .env 蓋掉環境變數;本機 .env 不能影響結果
import json, sys, agents.brain_agent
from langchain_core.messages import HumanMessage
b = sys.modules["agents.brain_agent"]
payload = b._get_chat_llm()._get_request_payload([HumanMessage(content="hi")])
print(json.dumps({"brain": payload.get("reasoning_effort", "<absent>"), "payload": payload}, default=str))
"""


def _child(value: str | None) -> subprocess.CompletedProcess:
    env = {**os.environ, "OPENAI_API_KEY": "x", "OPENAI_MODEL": "m", "MOODLE_MCP_URL": ""}
    env.pop("BRAIN_REASONING_EFFORT", None)
    if value is not None:
        env["BRAIN_REASONING_EFFORT"] = value
    return subprocess.run([sys.executable, "-c", _SNIPPET], env=env, capture_output=True, text=True)


def _payload(value: str | None) -> dict:
    out = _child(value)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_unset_sends_no_reasoning_effort():
    got = _payload(None)
    assert got["brain"] == "<absent>", got


def test_blank_is_the_same_as_unset():
    assert _payload("  ")["brain"] == "<absent>"


def test_none_turns_thinking_off_on_the_agent_model():
    got = _payload("none")
    assert got["brain"] == "none", got


def test_none_only_adds_that_one_key():
    """unset 的請求跟加開關之前一樣;none 只多 reasoning_effort,溫度、模型、訊息都不變。"""
    unset, off = _payload(None)["payload"], _payload("none")["payload"]
    assert "reasoning_effort" not in unset
    assert {k: v for k, v in off.items() if k != "reasoning_effort"} == unset
    assert unset["temperature"] == 0.3 and unset["model"] == "m"


def test_the_agent_is_built_from_that_model():
    """build_brain_agent must take its model from _get_chat_llm, or the switch would not reach the graph."""
    import ast
    import inspect

    import importlib

    b = importlib.import_module("agents.brain_agent")   # agents/__init__ re-exports the graph under the same name
    tree = ast.parse(inspect.getsource(b.build_brain_agent))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.keyword) and n.arg == "model"]
    assert len(calls) == 1 and ast.unparse(calls[0].value) == "_get_chat_llm()"


def test_value_is_case_insensitive():
    assert _payload(" Low ")["brain"] == "low"


def test_typo_fails_at_start():
    out = _child("nope")
    assert out.returncode != 0
    assert "BRAIN_REASONING_EFFORT" in out.stderr


def test_planner_does_not_read_it():
    """The planner has its own client (course_search/llm.py); only the Brain is switched."""
    import inspect

    from course_search import llm as planner

    assert "BRAIN_REASONING_EFFORT" not in inspect.getsource(planner)
    assert "reasoning_effort" not in inspect.getsource(planner)


if __name__ == "__main__":
    run(globals())
