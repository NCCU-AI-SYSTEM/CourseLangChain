"""2026/11/30 fixes: 只有 X in assessment rules, the interaction aspect, same-teacher review history.

    uv run python -m tests.test_cs_fixes_1130

From scheduling_test v5.0（2dd2834）.
"""

from tests._runner import run


from course_search.assessment import parse_query
from course_search.planner import ASPECTS
from course_search.planner_open import OPEN_PROMPT, to_plan


# ── 1. assessment rules: 只 and bare 不考 ─────────────────────────────────────

def test_only_reports_no_exams():
    must, must_not = parse_query("只交報告不考試")
    assert must == ("書面報告",)
    assert set(must_not) == {"期中考", "期末考", "小考"}


def test_bare_bu_kao():
    assert set(parse_query("想找不考試的通識")[1]) == {"期中考", "期末考", "小考"}


def test_only_final_rules_out_other_exams():
    must, must_not = parse_query("只有期末考的課")
    assert must == ("期末考",)
    assert set(must_not) == {"期中考", "小考"}


def test_only_exams_rules_out_graded_work():
    must, must_not = parse_query("只考試不用交報告的課")
    assert must == ()
    assert {"書面報告", "口頭報告"} <= set(must_not)
    assert "作業" not in must_not


def test_only_and_bu_do_not_overfire():
    assert parse_query("不考慮英文授課的課") == ((), ())
    assert parse_query("只想找週三的通識") == ((), ())
    assert parse_query("只要不點名就好") == ((), ())


def test_or_is_not_a_must():
    assert parse_query("不要純講授的，想要有討論或實作，最好英文授課") == ((), ())
    assert parse_query("要有期中或期末考") == ((), ())
    assert parse_query("不要期中或期末考") == ((), ("期中考", "期末考"))   # 不要 A 或 B excludes both


def test_existing_rules_unchanged():
    assert parse_query("不要期中考") == ((), ("期中考",))
    assert parse_query("想要有小考") == (("小考",), ())
    assert parse_query("不用上台報告") == ((), ("口頭報告",))
    assert parse_query("作業不要太多") == ((), ())


# ── 2. interaction aspect from the teaching-approach shares ───────────────────

def test_planner_knows_interaction():
    assert "interaction" in ASPECTS and "interaction" in OPEN_PROMPT
    d = {"need": "", "unit": [], "prefs": [{"aspect": "interaction", "want": "high"}], "intents": ["search"]}
    assert to_plan(d, "想要討論多一點的課", set(), 0.1).prefs == [{"aspect": "interaction", "want": "high"}]


# ── 3. review history: only reviews of the same teacher ───────────────────────


if __name__ == "__main__":
    run(globals())
