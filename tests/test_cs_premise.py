"""Premise check (P0-2): does the named teacher / course exist this semester, and what is offered instead.

    uv run python -m tests.test_cs_premise
    P0_PG_TEST=1 DATABASE_URL=... uv run python -m tests.test_cs_premise   # also the SQL against a v4 release

The judgement is a pure function over rows, tested here with made-up rows. The rows come from SQL
(course_struct.course, which also has cancelled courses) or, when the database cannot answer, from the catalogue
in memory, which has no cancelled courses. The SQL test runs only with P0_PG_TEST=1, so a plain run
never connects to a database.
"""
import os

from course_search import premise as P
from course_search.premise import Offered, judge, similar_names
from course_search.status import (
    NAMED_COURSE_CANCELLED,
    NAMED_COURSE_MISSING,
    NAMED_TEACHER_MISSING,
    NAMED_TEACHER_NOT_TEACHING,
)
from tests._runner import raises, run


def _o(cid, name, teacher, time_raw="三234", cancelled=False):
    return Offered(cid, name, teacher, time_raw, cancelled)


STATS = [_o("1151000000001", "統計學", "徐漢陽"), _o("1151000000002", "統計學(一)", "王小明"),
         _o("1151000000003", "統計學(二)", "李大華")]
HUANG = [_o("1151000000010", "法制史", "黃琴唐"), _o("1151000000011", "民法總則", "黃琴唐、陳一")]


def test_teacher_teaches_something_else():
    """統計學黃琴唐: 黃琴唐 teaches 法制史 this term, not 統計學."""
    p = judge("統計學", "黃琴唐", ["統計學"], None, {"黃琴唐": HUANG}, STATS)
    assert p.codes() == [NAMED_TEACHER_NOT_TEACHING]
    assert [o.name for o in p.teacher_courses["黃琴唐"]] == ["法制史", "民法總則"]
    assert {o.teacher for o in p.course_offerings} == {"徐漢陽", "王小明", "李大華"}


def test_teacher_with_no_course_this_term():
    p = judge("統計學", "張三", ["統計學"], None, {"張三": []}, STATS)
    assert p.codes() == [NAMED_TEACHER_MISSING]
    assert p.teacher_missing == ["張三"]


def test_teacher_only_cancelled_courses_counts_as_missing():
    p = judge(None, "張三", [], None, {"張三": [_o("1151000000020", "賽局", "張三", cancelled=True)]}, [])
    assert p.codes() == [NAMED_TEACHER_MISSING]


def test_teacher_alone_who_teaches_is_fine():
    p = judge(None, "黃琴唐", [], None, {"黃琴唐": HUANG}, [])
    assert p.codes() == [] and p.teacher_courses["黃琴唐"]


def test_teacher_who_teaches_the_course_is_fine():
    p = judge("統計學", "徐漢陽", ["統計學"], None, {"徐漢陽": STATS[:1]}, STATS)
    assert p.codes() == []


def test_two_teachers_one_of_them_wrong():
    p = judge("統計學", "黃琴唐、徐漢陽", ["統計學"], None, {"黃琴唐": HUANG, "徐漢陽": STATS[:1]}, STATS)
    assert p.codes() == [NAMED_TEACHER_NOT_TEACHING] and p.teacher_not_teaching == ["黃琴唐"]


def test_numbering_must_match():
    """統計學(二) asked, only (一) offered by 王小明: 王小明 does not teach (二)."""
    p = judge("統計學(二)", "王小明", ["統計學"], "二", {"王小明": STATS[1:2]}, STATS)
    assert p.codes() == [NAMED_TEACHER_NOT_TEACHING]
    assert [o.name for o in p.course_offerings] == ["統計學(二)"]


def test_course_missing_and_cancelled():
    p = judge("賽局理論", None, ["賽局理論"], None, {}, [])
    assert p.codes() == [NAMED_COURSE_MISSING]
    p = judge("賽局理論", None, ["賽局理論"], None, {}, [_o("1151000000030", "賽局理論", "張三", cancelled=True)])
    assert p.codes() == [NAMED_COURSE_CANCELLED]
    assert p.course_offerings == [] and p.course_cancelled


def test_missing_course_and_wrong_teacher_together():
    """The teacher has courses, the course does not exist: not_teaching would say nothing new."""
    p = judge("賽局理論", "黃琴唐", ["賽局理論"], None, {"黃琴唐": HUANG}, [])
    assert p.codes() == [NAMED_COURSE_MISSING]


def test_similar_names_for_a_missing_course():
    names = ["統計學", "統計學(一)", "應用統計", "機器學習", "會計學", "統計學"]
    assert similar_names("統計學習", names) == ["統計學", "統計學(一)"]   # 應用統計, 機器學習 share one pair of three
    assert similar_names("藏語", ["藏語文", "日語"]) == ["藏語文"]
    assert similar_names("量子力學", ["會計學"]) == []


def test_memory_rows_from_the_catalogue():
    from types import SimpleNamespace

    cat = [SimpleNamespace(course_id="1151000000001", course=SimpleNamespace(name="統計學", teacher="徐漢陽",
                                                                              time_raw="一234"))]
    teacher_rows, course_rows = P.rows_from_catalog(cat, ["徐漢陽", "黃琴唐"], ["統計學"])
    assert [o.name for o in teacher_rows["徐漢陽"]] == ["統計學"] and teacher_rows["黃琴唐"] == []
    assert [o.course_id for o in course_rows] == ["1151000000001"] and not course_rows[0].cancelled


def test_sql_failure_falls_back_to_memory():
    from types import SimpleNamespace

    cat = [SimpleNamespace(course_id="1151000000010", course=SimpleNamespace(name="法制史", teacher="黃琴唐",
                                                                              time_raw="一234"))]
    p = P.check(None, "黃琴唐", [], None, dsn="postgresql://nobody@127.0.0.1:1/none", catalog=cat)
    assert p.source == "memory" and p.codes() == []


def test_no_names_no_check():
    assert P.check(None, None, [], None, dsn=None, catalog=[]) is None


def _cat1(cid, name, teacher):
    from types import SimpleNamespace

    return SimpleNamespace(course_id=cid, course=SimpleNamespace(name=name, teacher=teacher, time_raw="一234"))


def test_honorifics_are_stripped_before_checking():
    """pY 2026/12/06: the planner keeps 蔡明峰老師 / 王教授 as the teacher name; strpos then finds nothing and
    the reply would claim the teacher has no course. A bare surname left after stripping is not checked."""
    assert P.clean_teacher("蔡明峰老師") == "蔡明峰" and P.clean_teacher("王小明教授") == "王小明"
    assert P.clean_teacher("蔡老師") == "" and P.clean_teacher("黃琴唐") == "黃琴唐"
    cat = [_cat1("1151000000001", "統計學", "蔡明峰")]
    p = P.check(None, "蔡明峰老師", [], None, dsn=None, catalog=cat)
    assert p.codes() == [] and [o.name for o in p.teacher_courses["蔡明峰"]] == ["統計學"]
    assert P.check(None, "蔡老師", [], None, dsn=None, catalog=cat) is None
    p = P.check("統計學", "蔡老師", ["統計學"], None, dsn=None, catalog=cat)
    assert p.codes() == [] and p.teachers == []                  # the course is still checked


def test_wrong_semester_in_the_database_falls_back_to_memory():
    """pY 2026/12/06: the SQL must read the contract's semester only. A database holding another semester
    (ops.deploy swapped it under a running app) is not trusted; the catalogue in memory answers."""
    calls = []

    def fake(dsn, teachers, forms, semester):
        calls.append(semester)
        raise LookupError("course_struct.meta semester 115-2, expected 115-1")

    old, P.rows_from_sql = P.rows_from_sql, fake
    P._db_down_until = 0.0
    try:
        p = P.check(None, "黃琴唐", [], None, dsn="postgresql://x", catalog=[_cat1("1151000000010", "法制史", "黃琴唐")],
                    semester="115-1")
        assert calls == ["115-1"] and p.source == "memory" and p.codes() == []
    finally:
        P.rows_from_sql = old
        P._db_down_until = 0.0


def test_database_failure_skips_sql_for_a_while():
    """pY LOW: with the database down every named request waited for the connect timeout. After one
    failure the SQL is skipped for DB_RETRY_SECONDS."""
    calls = []

    def fake(*a):
        calls.append(1)
        raise OSError("down")

    old, P.rows_from_sql = P.rows_from_sql, fake
    P._db_down_until = 0.0
    try:
        cat = [_cat1("1151000000010", "法制史", "黃琴唐")]
        for _ in range(3):
            assert P.check(None, "黃琴唐", [], None, dsn="postgresql://x", catalog=cat).source == "memory"
        assert len(calls) == 1
    finally:
        P.rows_from_sql = old
        P._db_down_until = 0.0


def _engine(rows):
    """A CourseSearch over a made-up catalogue, no database (the premise check falls back to memory)."""
    from types import SimpleNamespace

    from course_search.engine import CourseSearch
    from course_search.pipeline import V4Search

    cat = [SimpleNamespace(course_id=cid, course=SimpleNamespace(course_id=cid, name=name, teacher=teacher,
                                                                 time_raw="一234", unit="", evaluation="",
                                                                 note="", sub_num=cid[-9:]),
                           meta={"name": name, "sessions": [{"weekday": day, "start": 9, "end": 12}],
                                 "point": 3.0, "lang": "中文", "kind": 2, "lmt_kind": "", "unit": ""},
                           grading={}, restrictions=[]) for cid, name, teacher, day in rows]
    bundle = SimpleNamespace(catalog=cat, units=None, aspects={})
    search = V4Search(cat, doc_fn=lambda c: c.course.name)
    return CourseSearch(bundle, search, SimpleNamespace(rerank=False, device="cpu"), "m", dsn=None)


def test_engine_reports_codes_premise_and_ladder():
    from course_search.condition_result import ConditionResult
    from course_search.planner import Plan

    eng = _engine([("1151000000001", "統計學", "徐漢陽", 1), ("1151000000010", "法制史", "黃琴唐", 2)])
    r = eng.query("黃琴唐的統計學", planned=Plan(named_course="統計學", named_teacher="黃琴唐"))
    assert r.codes == [NAMED_TEACHER_NOT_TEACHING] and r.premise.source == "memory"
    assert [o.name for o in r.premise.teacher_courses["黃琴唐"]] == ["法制史"]
    plan = Plan(need="統計", cond=ConditionResult(must={"weekday": [5]}))
    r = eng.query("星期五的統計", planned=plan)
    assert r.codes == ["relaxed"] and r.premise is None and r.diag.steps == [("weekday", 2)]
    r = eng.query("推薦一門課", planned=Plan(intents=["search"]))
    assert r.codes == ["vague"]


def test_sql_against_a_release():
    if os.environ.get("P0_PG_TEST") != "1":
        return "skipped: set P0_PG_TEST=1 and DATABASE_URL to a v4 release"
    import psycopg2

    from paths import DATABASE_URL

    con = psycopg2.connect(DATABASE_URL)
    try:
        cur = con.cursor()
        cur.execute("SELECT name, teacher_raw FROM course_struct.course WHERE cancelled = 0 AND teacher_raw <> '' "
                    "ORDER BY course_id LIMIT 1")
        name, teachers = cur.fetchone()
    finally:
        con.close()
    teacher = teachers.split("、")[0]
    sem = P.release_semester(DATABASE_URL)
    teacher_rows, course_rows = P.rows_from_sql(DATABASE_URL, [teacher], [P.norm(name)], sem)
    assert any(o.name == name for o in teacher_rows[teacher])
    assert any(teacher in o.teacher for o in course_rows)
    assert judge(name, teacher, [P.norm(name)], None, teacher_rows, course_rows).codes() == []
    missing = P.rows_from_sql(DATABASE_URL, ["不存在的老師名字"], ["不存在的課名稱"], sem)
    assert missing == ({"不存在的老師名字": []}, [])
    with raises(LookupError, match="semester"):
        P.rows_from_sql(DATABASE_URL, [teacher], [], "999-9")


def test_sql_name_normalisation_matches_python():
    """pY LOW: the SQL prefilter strips brackets the way norm() does, for every course in the release;
    a course the SQL normalises differently could be filtered out before the Python check."""
    if os.environ.get("P0_PG_TEST") != "1":
        return "skipped: set P0_PG_TEST=1 and DATABASE_URL to a v4 release"
    import psycopg2

    from paths import DATABASE_URL

    con = psycopg2.connect(DATABASE_URL)
    try:
        cur = con.cursor()
        cur.execute(f"SELECT name, {P.SQL_NORM} FROM course_struct.course")
        bad = [(n, s) for n, s in cur.fetchall() if P.norm(n) != s]
    finally:
        con.close()
    assert not bad, bad[:5]


if __name__ == "__main__":
    run(globals())
