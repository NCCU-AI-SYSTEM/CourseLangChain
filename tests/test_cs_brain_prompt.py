"""SEARCH_BACKEND=v4 Brain Agent prompt: no text_to_sql_tool, no two-step flow, no sql_filter retry.

    uv run python -m tests.test_cs_brain_prompt
"""
import json
import os
import re
import subprocess
import sys

from tests._runner import run

_SNIPPET = """
import json, sys, agents.brain_agent
b = sys.modules["agents.brain_agent"]
print(json.dumps({"tools": sorted(b.brain_agent.nodes["tools"].bound.tools_by_name),
                  "v4": b.SYSTEM_PROMPT_V4, "legacy": b.SYSTEM_PROMPT}, ensure_ascii=False))
"""


def _agent(backend: str) -> dict:
    """Imported in a child process: the agent is built at import time from SEARCH_BACKEND and the LLM env."""
    env = {**os.environ, "SEARCH_BACKEND": backend, "OPENAI_API_KEY": "x", "OPENAI_MODEL": "m",
           "CAMPUS_WEB_MCP_URL": "", "MOODLE_MCP_URL": ""}
    out = subprocess.run([sys.executable, "-c", _SNIPPET], env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def _tools(backend: str) -> list[str]:
    return _agent(backend)["tools"]


def test_v4_prompt_has_no_text_to_sql_or_sql_filter():
    a = _agent("v4")
    p = a["v4"]
    for word in ("text_to_sql", "sql_filter", "keyword", "時間過濾條件無效"):
        assert word not in p, word
    assert "retrieve_tool(query: str, top_k: int=10)" in p and "星期四的機器學習" in p
    assert re.findall(r"^\d\. (\w+)\(", p, re.M)[:6] == [
        "retrieve_tool", "course_detail_tool", "schedule_tool", "my_schedule_tool", "preference_order_tool",
        "user_profile_tool"]
    assert "text_to_sql_tool" in a["legacy"]                         # the legacy prompt is unchanged


def test_tool_lists_per_backend():
    assert "text_to_sql_tool" not in _tools("v4")
    legacy = _tools("legacy")
    assert "text_to_sql_tool" in legacy and "retrieve_tool" in legacy


if __name__ == "__main__":
    run(globals())
