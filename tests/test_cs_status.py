"""retrieve_tool reason codes (P0-1): which failure the search ran into, decided by code, not the LLM.

    uv run python -m tests.test_cs_status

The Brain Agent picks its reply by these codes, so a code that fires on an ordinary search changes
the answer to a question that was fine. Each code has a case where it must not fire.
"""
from course_search.condition_result import ConditionResult
from course_search.planner import Plan
from course_search.status import (
    NAMED_COURSE_MISSING,
    NAMED_TEACHER_NOT_TEACHING,
    NO_CANDIDATES,
    OK,
    OUT_OF_SCOPE,
    PLANNER_FAILED,
    RELAXED,
    VAGUE,
    is_vague,
    parse_status,
    reason_codes,
    status_line,
)
from tests._runner import run


def _codes(plan=None, n_hits=5, relaxed=(), premise=(), planner_error=""):
    return reason_codes(plan or Plan(need="統計"), n_hits, list(relaxed), list(premise), planner_error)


def test_plain_search_is_ok():
    assert _codes() == [OK]


def test_relaxed_and_no_candidates():
    assert _codes(relaxed=["point"]) == [RELAXED]
    assert _codes(n_hits=0) == [NO_CANDIDATES]
    # everything relaxed and still nothing: the student needs to hear both
    assert _codes(n_hits=0, relaxed=["point", "weekday"]) == [NO_CANDIDATES, RELAXED]


def test_premise_codes_come_first_in_their_given_order():
    got = _codes(relaxed=["unit"], premise=[NAMED_TEACHER_NOT_TEACHING, NAMED_COURSE_MISSING])
    assert got == [NAMED_TEACHER_NOT_TEACHING, NAMED_COURSE_MISSING, RELAXED]


def test_vague_needs_every_field_empty():
    assert is_vague(Plan(intents=["search"]))
    assert not is_vague(Plan(need="哲學"))
    assert not is_vague(Plan(named_teacher="王小明"))
    assert not is_vague(Plan(named_course="統計學"))
    assert not is_vague(Plan(cond=ConditionResult(must={"weekday": [3]})))          # 週三下午的課
    assert not is_vague(Plan(cond=ConditionResult(must={"kind": ["通識"]}),
                             prefs=[{"aspect": "workload", "want": "low"}]))       # 涼的通識
    assert not is_vague(Plan(prefs=[{"aspect": "workload", "want": "low"}]))       # 有沒有涼課
    assert not is_vague(Plan(assess_not=("期中考",)))                              # 不要期中考的課
    assert _codes(Plan(intents=["search"])) == [VAGUE]


def test_out_of_scope_wins_over_vague():
    """這門要怎麼加簽 has no topic either; it is out of scope, not a request to narrow the search."""
    assert _codes(Plan(intents=["out_of_scope"])) == [OUT_OF_SCOPE]
    assert _codes(Plan(intents=["unsupported"])) == [OUT_OF_SCOPE]
    # a topic is something to search by: the out_of_scope tag no longer blocks it (P0 follow-up (2),
    # lead p8 2026/12/07; f223 2 學分的選修 was refused)
    assert _codes(Plan(need="統計", intents=["search", "out_of_scope"])) == [OK]


def test_textbook_questions_stay_out_of_scope():
    """課本 is a question about one course's materials (p15 planner comparison, r209): with the
    planner's out_of_scope tag it stays out_of_scope even when the planner filled a topic or a
    course name."""
    for q, plan in (("微積分要買課本嗎", Plan(named_course="微積分", intents=["out_of_scope"])),
                    ("這門課的課本可以用舊版的嗎", Plan(need="課本", intents=["out_of_scope"])),
                    ("教科書去哪裡買", Plan(need="教科書", intents=["out_of_scope"]))):
        assert reason_codes(plan, 5, [], [], query=q) == [OUT_OF_SCOPE], q


def test_courses_using_a_textbook_are_still_a_search():
    """Asking for courses that use a book is a search: the out_of_scope tag does not block it."""
    for q, plan in (("有用到 Campbell 課本的生物課", Plan(need="生物", intents=["out_of_scope"])),
                    ("有哪些課用原文課本", Plan(intents=["out_of_scope"])),
                    ("推薦不用買課本的通識", Plan(intents=["out_of_scope"])),
                    ("想修用中文教科書的統計", Plan(need="統計", intents=["out_of_scope"]))):
        assert OUT_OF_SCOPE not in reason_codes(plan, 5, [], [], query=q), q
    # without the tag nothing changes: the rule only reads sentences the planner called out_of_scope
    assert reason_codes(Plan(need="生物"), 5, [], [], query="用 Campbell 課本的生物課") == [OK]


def test_planner_failure_is_not_vague():
    """With the planner down the plan is the raw sentence and the rules; that is not a vague question."""
    assert _codes(Plan(ok=False), planner_error="HTTP 500") == [PLANNER_FAILED]


def test_status_line_round_trip():
    line = status_line([NAMED_TEACHER_NOT_TEACHING, RELAXED])
    assert line == "檢索狀態：named_teacher_not_teaching, relaxed"
    assert parse_status("規劃器解讀：主題=統計\n" + line + "\n1. 統計學｜course_id: x") == [
        NAMED_TEACHER_NOT_TEACHING, RELAXED]
    assert parse_status("找不到") == []


if __name__ == "__main__":
    run(globals())
