"""Which courses count as already taken, in every place that removes them.

    uv run python -m tests.test_cs_taken

One rule (course_search/taken.py) serves v4 retrieve (course_search/eligibility), legacy retrieve
(tools/session_profile.TakenCourses) and schedule_tool (also TakenCourses, both backends).

Decisions this file pins (user via p8, 2026/12/07, review p16 MEDIUM-1/2):
- 適應體育 (subject code 002009001) is never excluded, passed or enrolled: it keeps the same code every
  semester and PE takes four semesters. Other PE courses taken before stay excluded.
- v4 retrieve also excludes courses enrolled this semester (in progress), with the same code / name
  rule as TakenCourses.
"""
from pathlib import Path
from types import SimpleNamespace

from tests._runner import run

ADAPTIVE = ("002009001", "體育[男女合班]—適應體育")
TABLE_TENNIS = ("000351001", "體育[男女合班]—桌球初級")
ML = ("703901001", "機器學習概論")
ML_GRAD = ("753934001", "機器學習概論")          # another class, different code, same name
DB = ("703025001", "資料庫系統")                  # in progress this semester


def _profile_dict():
    return {
        "completed_courses": [{"code": ADAPTIVE[0], "name": ADAPTIVE[1]},
                              {"code": TABLE_TENNIS[0], "name": TABLE_TENNIS[1]},
                              {"code": ML[0], "name": ML[1]}],
        "in_progress_courses": [{"code": DB[0], "name": DB[1]}],
    }


def _cid(code):
    return "1151" + code


# ── the shared rule ─────────────────────────────────────────────────────────────

def test_adaptive_pe_is_the_only_exception():
    from course_search.taken import REPEATABLE_SUBJECT_CODES

    assert REPEATABLE_SUBJECT_CODES == frozenset({"002009001"})


def test_shared_rule():
    from course_search.taken import is_taken, norm_name

    codes = {ADAPTIVE[0], TABLE_TENNIS[0], ML[0]}
    names = {norm_name(n) for n in (ADAPTIVE[1], TABLE_TENNIS[1], ML[1])}
    assert not is_taken(ADAPTIVE[0], ADAPTIVE[1], codes, names), "適應體育 passed: still offered"
    assert is_taken(TABLE_TENNIS[0], TABLE_TENNIS[1], codes, names), "other PE passed: excluded"
    assert is_taken(ML_GRAD[0], ML_GRAD[1], codes, names), "same name, other code: excluded"
    assert is_taken("", " 機器學習 概論 ", codes, names), "name compare ignores spaces"
    assert not is_taken("703999001", "機器學習", codes, names), "contained name is not the same course"


def test_constant_defined_once():
    """The allow list lives in course_search/taken.py only; the other places import it."""
    root = Path(__file__).resolve().parents[1]
    hits = [p.relative_to(root).as_posix() for d in ("course_search", "tools", "harness", "agents")
            for p in (root / d).rglob("*.py") if ADAPTIVE[0] in p.read_text(encoding="utf-8")]
    assert hits == ["course_search/taken.py"], hits


# ── legacy retrieve + schedule_tool: TakenCourses ──────────────────────────────

def test_taken_courses_uses_shared_rule():
    from tools.session_profile import taken_courses

    t = taken_courses(_profile_dict())
    assert not t.matches(_cid(ADAPTIVE[0]), ADAPTIVE[1])
    assert t.matches(_cid(TABLE_TENNIS[0]), TABLE_TENNIS[1])
    assert t.matches(_cid(DB[0]), DB[1])


def test_schedule_tool_keeps_adaptive_pe():
    import tools.schedule_tool as st
    from tools.scheduler import make_course
    from tools.session_profile import taken_courses

    rows = {_cid(ADAPTIVE[0]): make_course(_cid(ADAPTIVE[0]), ADAPTIVE[1], 0, "二34", "甲"),
            _cid(TABLE_TENNIS[0]): make_course(_cid(TABLE_TENNIS[0]), TABLE_TENNIS[1], 0, "三34", "乙"),
            "1151703055001": make_course("1151703055001", "人機互動", 3, "四234", "丙")}
    saved = st._fetch_courses, st.taken_courses_for
    st._fetch_courses = lambda ids, *a, **k: ([rows[i] for i in ids if i in rows], [i for i in ids if i not in rows])
    st.taken_courses_for = lambda sid: taken_courses(_profile_dict()) if sid == "s1" else None
    try:
        out = st.schedule_tool.invoke({"course_ids": ",".join(rows), "min_credits": 0, "max_credits": 30},
                                      config={"configurable": {"thread_id": "s1"}})
    finally:
        st._fetch_courses, st.taken_courses_for = saved
    table = [line for line in out.splitlines() if line.startswith("|")]
    assert any("適應體育" in line for line in table), out
    assert not any("桌球初級" in line for line in table), out
    assert "已排除修過或本學期已選的課:" + TABLE_TENNIS[1] in out, out


def test_user_profile_says_adaptive_pe_can_repeat():
    """The profile lists passed courses as 勿重複推薦; 適應體育 gets its own line so the model does not
    hold back a course the tools still offer."""
    from tools.user_profile import _format_profile

    out = _format_profile(_profile_dict())
    assert any(ADAPTIVE[1] in line and "重複修" in line for line in out.splitlines()), out
    plain = _format_profile({"completed_courses": [{"code": ML[0], "name": ML[1]}]})
    assert "重複修" not in plain, plain


# ── v4 retrieve: eligibility ───────────────────────────────────────────────────

def _cat(code, name):
    course = SimpleNamespace(course_id=_cid(code), name=name, note="", sub_num=code)
    return SimpleNamespace(course=course, course_id=_cid(code), meta={"sessions": []}, restrictions=[])


def _kinds(code, name, profile):
    from course_search.eligibility import check

    return [f.kind for f in check(_cat(code, name), profile)]


def test_from_session_profile_keeps_in_progress_names():
    from course_search.profile import from_session_profile

    p = from_session_profile(_profile_dict())
    assert p.current == {DB[0]} and p.current_names == {DB[1]}


def test_eligibility_passed():
    from course_search.profile import from_session_profile

    p = from_session_profile(_profile_dict())
    assert "already_taken" not in _kinds(*ADAPTIVE, p)
    assert "already_taken" in _kinds(*TABLE_TENNIS, p)
    assert "already_taken" in _kinds(*ML_GRAD, p)


def test_eligibility_in_progress():
    from course_search.profile import from_session_profile

    p = from_session_profile(_profile_dict())
    assert "already_taken" in _kinds(*DB, p), "enrolled this semester, same code"
    assert "already_taken" in _kinds("753025001", DB[1], p), "enrolled this semester, same name"
    enrolled_pe = from_session_profile({"in_progress_courses": [{"code": ADAPTIVE[0], "name": ADAPTIVE[1]}]})
    assert "already_taken" not in _kinds(*ADAPTIVE, enrolled_pe)


def test_v4_search_drops_in_progress():
    from course_search.pipeline import Config, V4Search
    from course_search.planner import Plan
    from course_search.profile import from_session_profile

    rows = []
    for code, name in (DB, ADAPTIVE, ("703055001", "人機互動")):
        c = _cat(code, name)
        c.meta = {"name": name, "unit": "資訊科學系", "point": 3.0, "lang": "中文", "kind": 2, "lmt_kind": "",
                  "sessions": [{"weekday": 3, "start": 14, "end": 17}]}
        c.course.teacher, c.course.evaluation = "李大華", ""
        c.grading = {"items": []}
        rows.append(c)
    s = V4Search(rows, doc_fn=lambda c: c.course.name, assess={})
    hits = s.search(Plan(), "推薦課", 10, Config(rerank=False, relax_min=1, merge_offerings=False),
                    profile=from_session_profile(_profile_dict()))
    ids = {h.course_id for h in hits}
    assert _cid(DB[0]) not in ids and _cid(ADAPTIVE[0]) in ids, ids


if __name__ == "__main__":
    run(globals())
