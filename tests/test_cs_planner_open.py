"""course_search.planner_open: the open-field prompt and to_plan() (LLM fields + rule conditions).

    uv run python -m tests.test_cs_planner_open

From scheduling_test v5.0（2dd2834）.
"""
from tests._runner import run
from course_search.planner_open import OPEN_PROMPT, to_plan

UNITS = {"法律三", "會計二"}


def test_rules_supply_conditions_and_units_are_cleaned():
    d = {"need": "民法入門", "named_course": None, "named_teacher": None, "unit": ["法律", "外院"],
         "prefs": [{"aspect": "workload", "want": "low"}, {"aspect": "sweet", "want": "high"}], "intents": ["search"]}
    p = to_plan(d, "外院想修法律系開的民法入門，週三下午，不要早八，涼一點", UNITS, 0.2)   # 涼: workload evidence
    assert p.cond.must == {"weekday": [3], "slot": [{"weekday": [3], "hour_range": [13, 18], "fit": "overlap"}],
                           "unit": ["法律"]}
    assert p.cond.must_not == {"hour_range": [8, 9]}
    assert p.prefs == [{"aspect": "workload", "want": "low"}] and p.ok


def test_unparsable_reply_keeps_rule_conditions():
    p = to_plan(None, "週五晚上的通識", UNITS, 0.1)
    assert not p.ok and p.need == "週五晚上的通識"
    assert p.cond.must == {"weekday": [5], "slot": [{"weekday": [5], "hour_range": [18, 24], "fit": "overlap"}],
                           "kind_ge": ["通識"]}


def test_assessment_rules_still_apply():
    p = to_plan({"need": "統計", "unit": [], "prefs": [], "intents": []}, "統計學不要期中考", UNITS, 0.1)
    assert p.assess_not == ("期中考",)


def test_examples_parse_and_agree_with_unit_cleaning():
    import json

    from course_search.planner_open import EXAMPLES

    assert "{query}" in OPEN_PROMPT and OPEN_PROMPT.rstrip().endswith("查詢：{query}")
    for q, a in EXAMPLES:
        d = json.loads(a)
        p = to_plan(d, q, {"會計三", "政治二", "法律三"}, 0.0)
        assert p.cond.must.get("unit", []) == d["unit"], q   # an example must not teach a unit the cleaner drops


def test_interaction_needs_explicit_wording():
    """Same sentence as scheduling_test src/v5/planner_open.py (2026/11/30): 週三下午的英文授課通識
    came back as interaction low."""
    line = next(x for x in OPEN_PROMPT.splitlines() if "interaction（" in x)
    assert "只在學生明說" in line and "老師一直講" in line and "授課語言" in line


def test_interaction_pref_needs_the_words():
    """Same rule as scheduling_test: 週三下午的英文授課通識 drops interaction low."""
    d = {"need": "", "unit": [], "prefs": [{"aspect": "interaction", "want": "low"},
                                           {"aspect": "group_work", "want": "low"}], "intents": ["search"]}
    # since 2026/12/04 every aspect needs evidence, so group_work goes too: the sentence says nothing of 分組
    assert to_plan(d, "週三下午的英文授課通識", set(), 0.1).prefs == []
    for q in ("想找上課會討論的哲學課", "不要純講授的課", "不要老師一直講的"):
        assert {"aspect": "interaction", "want": "low"} in to_plan(d, q, set(), 0.1).prefs, q


if __name__ == "__main__":
    run(globals())
