"""A full teacher name nobody has this term (production 84abc65, 2026/12/07).

    uv run python -m tests.test_cs_missing_teacher

周一騰老師的課: the qwen planner gave the full name 周一騰, so there was no one-character guess and #33's
no-search path (named_teacher_unclear) was not taken. The teacher filter matched nothing and was left
out, the whole sentence was searched, and 10 unrelated cards went out under 以下是為您找到的相關課程.
- Nothing but that teacher in the sentence: no search, no cards (named_teacher_missing, no_candidates).
- Anything else (topic, course, condition, preference, assessment item): search without the teacher
  filter, and the premise line says the listed courses are not that teacher's.
"""
from course_search.planner import Plan
from course_search.slots import extract
from course_search.status import NAMED_TEACHER_MISSING, NAMED_TEACHER_UNCLEAR, NO_CANDIDATES, VAGUE
from tests._runner import run
from tests.test_cs_p0_followups import _engine
from tools.retrieve import format_results, parse_formatted_docs

ROWS = [("1151000000001", "統計學", "周大明", 1, (9, 12), 2, ""),
        ("1151000000002", "會計學", "王小明", 2, (9, 12), 2, ""),
        ("1151000000003", "經濟學", "王大華", 3, (9, 12), 2, ""),
        ("1151000000004", "統計方法", "李大華", 4, (9, 12), 2, "")]
NOT_FOUND = "本學期沒有找到「周一騰」老師開的課"


def _no_search(eng):
    def boom(*a, **k):
        raise AssertionError("searched for a teacher who does not exist")

    eng.search_impl.search = boom
    return eng


def _ask(eng, q, **plan):
    return eng.query(q, planned=Plan(cond=extract(q), **plan))


def test_missing_teacher_alone_is_not_searched():
    eng = _no_search(_engine(ROWS))
    for q, named in (("周一騰老師的課", "周一騰"), ("周一騰老師開什麼課", "周一騰老師")):
        r = _ask(eng, q, named_teacher=named, intents=["search"])
        assert r.hits == [] and r.codes == [NAMED_TEACHER_MISSING, NO_CANDIDATES], r.codes
        text = format_results(r, eng, 10)
        assert parse_formatted_docs(text) == []                 # the courses event sends no card
        assert f"前提檢查：{NOT_FOUND}。請學生確認老師的名字" in text, text
        assert "以下" not in text and "條件檢查：" not in text


def test_several_missing_teachers_alone_are_not_searched():
    eng = _no_search(_engine(ROWS))
    r = _ask(eng, "周一騰老師跟陳不在老師的課", named_teacher="周一騰、陳不在")
    assert r.hits == [] and r.codes == [NAMED_TEACHER_MISSING, NO_CANDIDATES], r.codes
    text = format_results(r, eng, 10)
    assert NOT_FOUND in text and "本學期沒有找到「陳不在」老師開的課" in text


def test_missing_teacher_with_other_content_is_searched_without_the_teacher():
    eng = _engine(ROWS)
    for q, extra in (("周一騰老師的統計課", {"need": "統計"}),
                     ("周一騰老師的統計學", {"named_course": "統計學"}),
                     ("周一騰老師週四的課", {}),
                     ("周一騰老師涼的課", {"prefs": [{"aspect": "workload", "want": "low"}]}),
                     ("周一騰老師不要期中考的課", {"assess_not": ["期中考"]})):
        r = _ask(eng, q, named_teacher="周一騰", **extra)
        assert r.hits, q
        assert r.codes[0] == NAMED_TEACHER_MISSING and NO_CANDIDATES not in r.codes, (q, r.codes)
        text = format_results(r, eng, 10)
        assert NOT_FOUND in text and "以下列出的課沒有依老師過濾" in text, (q, text)
        assert "請學生確認老師的名字" not in text, q


def test_a_teacher_who_exists_is_searched_as_before():
    eng = _engine(ROWS)
    r = _ask(eng, "王小明老師的課", named_teacher="王小明")
    assert [h.course_id for h in r.hits] == ["1151000000002"] and NAMED_TEACHER_MISSING not in r.codes
    assert "沒有依老師過濾" not in format_results(r, eng, 10)
    r = _ask(eng, "周一騰跟王小明老師的課", named_teacher="周一騰、王小明")   # one of two exists
    assert [h.course_id for h in r.hits] == ["1151000000002"] and r.codes[0] == NAMED_TEACHER_MISSING
    text = format_results(r, eng, 10)
    assert NOT_FOUND in text and "沒有依老師過濾" not in text           # the list is 王小明's


def test_unclear_teacher_is_unchanged():
    eng = _no_search(_engine(ROWS))
    r = _ask(eng, "周一騰老師的課", named_teacher="騰")
    assert r.hits == [] and r.codes == [NAMED_TEACHER_UNCLEAR, NO_CANDIDATES] and VAGUE not in r.codes
    text = format_results(r, eng, 10)
    assert "前提檢查：本學期沒有找到「周一騰」老師開的課，請學生確認老師的名字" in text
    # several teachers share the surname: still listed, as since #33
    r = _ask(_engine(ROWS), "王老師的課", named_teacher="王老師")
    assert r.hits and r.codes[0] == NAMED_TEACHER_UNCLEAR


if __name__ == "__main__":
    run(globals())
