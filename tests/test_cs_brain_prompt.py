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
           "MOODLE_MCP_URL": ""}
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
        "retrieve_tool", "course_info_tool", "schedule_tool", "my_schedule_tool", "preference_order_tool",
        "user_profile_tool"]
    assert "text_to_sql_tool" in a["legacy"]                         # the legacy prompt is unchanged


def test_v4_prompt_forbids_retelling_the_parse():
    """pF 2026/12/07: the reply said 只識別到騰字. The tool's reading of the sentence stays internal."""
    p = _agent("v4")["v4"]
    assert "不要轉述檢索工具怎麼解讀句子" in p
    assert "老師名只有" not in p


def test_tool_lists_per_backend():
    assert "text_to_sql_tool" not in _tools("v4")
    legacy = _tools("legacy")
    assert "text_to_sql_tool" in legacy and "retrieve_tool" in legacy


def test_v4_prompt_searches_before_asking():
    """Course and teacher questions go to retrieve_tool first; the rule stays out of the legacy prompt and
    names the conversations it must not trigger (own timetable, Moodle, transcript)."""
    a = _agent("v4")
    p = a["v4"]
    rule = p[p.index("## B1."):p.index("## C.")]
    for word in ("個經", "哪個老師好", "retrieve_tool", "不要先反問", "補充", "vague", "不要列表格"):
        assert word in rule, word
    for word in ("my_schedule_tool", "Moodle", "user_profile_tool"):
        assert word in rule, word
    assert "## B1." not in a["legacy"]


def test_v4_prompt_maps_every_reason_code_to_an_action():
    """P0-1: retrieve_tool's status line replaces the blanket 抱歉 reply. Every code the tool can emit
    has one line saying how the reply opens; the 抱歉 sentence stays only for the other tools, so the
    E and Moodle sections that say they override it still point at something."""
    from course_search.status import ALL

    a = _agent("v4")
    p = a["v4"]
    rules = p[p.index("# 通用規則"):]
    assert "檢索狀態" in rules
    for code in ALL:
        assert code in rules, code
    for word in ("前提檢查", "條件檢查", "未符合", "不要只說抱歉"):
        assert word in rules, word
    # pY 2026/12/06: several codes at once need an order; no_candidates comes from the hard filters only,
    # so the reply names that limit instead of asking to relax a condition; premise courses carry only
    # name, id and time, so nothing else may be added to them.
    for word in ("先後", "course_info_tool", "不要叫學生放寬條件", "沒有課可以舉例", "稍後再試"):
        assert word in rules, word
    # The unavailable rule names retrieve_tool's own message: harness-v2 (#18) also writes tool results
    # that start with ERROR (an interrupted call: call the tool again), which must not read as unavailable.
    from agents.brain_agent import INTERRUPTED_TOOL_RESULT
    from tools.retrieve import UNAVAILABLE

    assert UNAVAILABLE.split("，")[0] in rules                       # ERROR: 課程檢索暫時無法使用
    assert INTERRUPTED_TOOL_RESULT.split("，")[0] not in rules and "ERROR 開頭" not in rules
    order = [rules.index(c) for c in ("named_teacher_missing", "no_candidates", "relaxed", "out_of_scope")]
    assert order == sorted(order)
    assert "retrieve_tool 以外" in rules and "抱歉,沒有找到符合條件的課程" in rules
    assert "檢索狀態" not in a["legacy"]                              # legacy prompt unchanged
    assert "直接回覆「抱歉,沒有找到符合條件的課程」" in a["legacy"]


def test_v4_prompt_reads_the_evidence_line_but_has_no_low_relevance_rule():
    """PR-B (lead p8, 2026/12/07): 命中依據 may be quoted as a reason. The low-relevance thresholds are not
    set (docs/RELEVANCE_THRESHOLDS.md), so no rule about 低相關: it would never fire, cost tokens and
    invite the model to call courses low on its own. Add it back with the thresholds."""
    from course_search.relevance import LOW_WORD, THRESHOLDS

    rules = (p := _agent("v4")["v4"])[p.index("# 通用規則"):]
    assert "命中依據" in rules
    if THRESHOLDS.rerank_prob is None and THRESHOLDS.dense_cos is None:
        assert LOW_WORD not in p
        from tools.retrieve import retrieve_tool

        assert LOW_WORD not in retrieve_tool.description


def test_v4_prompt_does_not_repeat_the_retrieve_tool_schema():
    """The retrieve_tool docstring reaches the model as the tool schema; the v4 prompt only points at it."""
    p = _agent("v4")["v4"]
    assert "某門課下一行開頭空兩格" not in p and "參數與回傳格式見工具說明" in p


def test_tool_docstrings_name_existing_tools():
    """query_courses_tool was renamed to retrieve_tool long ago; the schemas still named it."""
    from tools.course_info_tool import course_info_tool
    from tools.my_schedule import my_schedule_tool
    for t in (course_info_tool, my_schedule_tool):
        assert "query_courses_tool" not in t.description, t.name


def test_prompts_read_courses_with_course_info_only():
    """Search first, then read: course_info_tool takes course ids only; course names go through retrieve_tool.
    course_detail_tool (names allowed) and course_facts_tool (0e5b9e8, never merged) are gone."""
    a = _agent("v4")
    for name in ("v4", "legacy"):
        p = a[name]
        assert "course_detail_tool" not in p and "course_facts_tool" not in p, name
        assert "course_info_tool(course_ids: str, fields: str)" in p and "只收課號" in p, name
        c = p[p.index("## C."):p.index("## D2.")]
        by_name = c[c.index("只有課名"):]                      # a name alone: search first, then read
        assert by_name.index("retrieve_tool") < by_name.index("course_info_tool"), name
        assert "請使用者選" in c, name                        # same-name sections: ask, do not pick
        for field in ("objective", "content", "textbook", "evaluation", "note", "info", "aspects"):
            assert field in p, (name, field)
        assert "非本學期" in p, name
        assert "加簽可解" in c and "外系不能修" in c, name         # p16 MEDIUM-3: 限本系 is a warning
        assert "規定" in c and "資格" in c, name                  # p16 LOW-B: 硬性 means eligibility only
        assert "<<外部資料" in c, name                            # p16 LOW-5: do not copy the marker lines
    assert "course_info_tool" in a["tools"] and "course_detail_tool" not in a["tools"]



def test_prompts_compare_workload_with_all_three_fields():
    """Acceptance c1 (hopelab, PR-A): asked which course is lighter, the model requested aspects only;
    one course had no workload score and the model called it lighter. Comparing workload or difficulty
    asks for aspects, grading and weekly together, and a missing score is said, not inferred."""
    a = _agent("v4")
    for name in ("v4", "legacy"):
        c = a[name][a[name].index("## C."):a[name].index("## D2.")]
        rule = next(line for line in c.splitlines() if "負擔" in line and "難度" in line)
        for field in ("aspects", "grading", "weekly"):
            assert field in rule, (name, field)
        assert "沒有資料" in c and "不要推論" in c, name

if __name__ == "__main__":
    run(globals())
