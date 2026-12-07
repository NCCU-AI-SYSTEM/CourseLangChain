"""A teacher's name is not a weekday or a time (pF on dbe3562, 2026/12/07).

    uv run python -m tests.test_cs_teacher_name

周一騰老師的課: 115-1 has no such teacher and the reply said so, but the courses event still sent 10
Monday courses, because the rules read 周一 in 周一騰老師 as Monday. And the premise line said 老師名
只有「騰」, which the model passed on to the student as 只識別到騰字.
- The characters of a name before 老師 / 教授 are not read as a weekday or a time. 周一 / 週一 followed by
  a character that is not a common surname and then the title is a name (周一騰老師); followed by a
  surname it is Monday (週一王老師).
- A teacher this term cannot be found and the sentence has nothing else to search by: no search, no
  cards. With a topic or a condition the search runs as usual, without the teacher filter.
- The premise line speaks to the student: 本學期沒有找到「周一騰」老師開的課.
"""
from course_search.planner import Plan
from course_search.slots import extract, written_teacher
from course_search.status import NAMED_TEACHER_GUESSED, NAMED_TEACHER_UNCLEAR, NO_CANDIDATES, VAGUE
from tests._runner import run
from tests.test_cs_p0_followups import _engine
from tools.retrieve import format_results


def test_name_is_not_a_weekday():
    for q in ("周一騰老師的課", "週一騰老師的課", "周一騰教授開什麼課", "我想修周一騰老師的課", "周一騰老師推薦嗎"):
        c = extract(q)
        assert (c.must, c.must_not) == ({}, {}), (q, c)
    assert extract("周一騰老師週三的課").must == {"weekday": [3]}


def test_weekday_next_to_a_teacher_still_counts():
    for q in ("周一的課", "週一王老師的課", "周一王老師的課", "星期一陳大文老師的統計"):
        assert extract(q).must == {"weekday": [1]}, q
    assert extract("下午王老師的課").must == {"hour_range": [13, 18]}
    assert extract("週三下午王小明老師的課").must == extract("週三下午的課").must
    assert extract("林晚霞老師晚上的課").must == {"hour_range": [18, 24]}


def test_written_teacher():
    assert written_teacher("周一騰老師開的課推薦嗎", "騰") == "周一騰"
    assert written_teacher("我想修周一騰老師的課", "騰") == "周一騰"
    assert written_teacher("王老師的課", "王") == "王"
    assert written_teacher("推薦統計課", "王") == ""


ROWS = [("1151000000001", "統計學", "周大明", 1, (9, 12), 2, ""),
        ("1151000000002", "會計學", "王小明", 2, (9, 12), 2, ""),
        ("1151000000003", "經濟學", "王大華", 3, (9, 12), 2, ""),
        ("1151000000004", "統計方法", "李大華", 4, (9, 12), 2, "")]


def test_unknown_teacher_alone_sends_no_cards():
    eng = _engine(ROWS)
    q = "周一騰老師的課"
    r = eng.query(q, planned=(Plan(named_teacher="騰", cond=extract(q)), ""))
    assert r.hits == [] and r.codes[0] == NAMED_TEACHER_UNCLEAR and NO_CANDIDATES in r.codes, r.codes
    assert VAGUE not in r.codes
    text = format_results(r, eng, 10)
    assert "前提檢查：本學期沒有找到「周一騰」老師開的課" in text
    assert "老師名只有" not in text and "識別" not in text


def test_unknown_teacher_with_a_topic_still_searches():
    eng = _engine(ROWS)
    q = "周一騰老師的統計課"
    r = eng.query(q, planned=(Plan(need="統計", named_teacher="騰", cond=extract(q)), ""))
    assert r.codes[0] == NAMED_TEACHER_UNCLEAR
    ids = {h.course_id for h in r.hits}
    assert "1151000000004" in ids            # a Thursday course: no Monday filter from the name


def test_premise_wording_speaks_to_the_student():
    eng = _engine(ROWS)
    r = eng.query("周老師的課", planned=(Plan(named_teacher="周老師"), ""))
    assert r.codes[0] == NAMED_TEACHER_GUESSED
    text = format_results(r, eng, 10)
    assert "前提檢查：以下是周大明老師的課（本學期姓「周」的老師只有這一位）" in text
    r = eng.query("王老師的課", planned=(Plan(named_teacher="王老師"), ""))
    text = format_results(r, eng, 10)
    assert "前提檢查：本學期姓「王」的老師有 王大華、王小明（共 2 位），請學生說是哪一位" in text
    assert "老師名只有" not in text


if __name__ == "__main__":
    run(globals())
