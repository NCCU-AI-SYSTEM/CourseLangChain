"""2026/11/30 r193: a named teacher who does not teach the named course this term.

統計學黃琴唐跟徐漢陽選誰 returned the two teachers' own courses (法制史, 土耳其文史專題), because the
teacher filter ran before the course name was looked at. The student asked about 統計學: say the
teachers do not offer it and show who does.

    uv run python -m tests.test_cs_named_missing

From scheduling_test v5.0（2dd2834）.
"""

from tests._runner import run

from types import SimpleNamespace

from course_search.condition_result import ConditionResult
from course_search.catalog import offering_teachers
from course_search.pipeline import Config, V4Search
from course_search.planner import Plan

CFG = Config(rerank=False)


def _cat(rows):
    return [SimpleNamespace(course=SimpleNamespace(course_id=cid, name=name, teacher=teacher, evaluation=""),
                            course_id=cid, meta={}, grading={}) for cid, name, teacher in rows]


def _search(rows):
    return V4Search(_cat(rows), doc_fn=lambda c: c.course.name)


BASE = [("1", "統計學", "李大華"), ("2", "統計學(一)", "王小明"), ("3", "法制史", "黃琴唐"),
        ("4", "土耳其文史專題", "徐漢陽"), ("6", "經濟學", "陳一")]
PLAN = Plan(named_course="統計學", named_teacher="黃琴唐、徐漢陽", cond=ConditionResult())


# ── the shared rule, used by search and by the R-set scorer ──────────────────

def test_offering_teachers_keeps_query_order():
    assert offering_teachers("黃琴唐、徐漢陽", ["李大華", "徐漢陽、陳一"]) == (["徐漢陽"], ["黃琴唐"])
    assert offering_teachers("黃琴唐、徐漢陽", ["李大華"]) == ([], ["黃琴唐", "徐漢陽"])
    assert offering_teachers("王小明", ["王小明"]) == (["王小明"], [])


# ── search ────────────────────────────────────────────────────────────────────

def test_no_named_teacher_offers_the_course():
    s = _search(BASE)
    ids = [h.course_id for h in s.search(PLAN, "統計學黃琴唐跟徐漢陽選誰", cfg=CFG)]
    assert set(ids[:2]) == {"1", "2"}   # the five-course catalog fills the tail with zero-score rows
    assert s.last_notice == "黃琴唐、徐漢陽 這學期沒開統計學"


def test_notice_reaches_every_hit():
    hits = _search(BASE).search(PLAN, "統計學黃琴唐跟徐漢陽選誰", cfg=CFG)
    assert hits and all(any(f.kind == "named_teacher_missing" for f in h.flags) for h in hits)


def test_one_named_teacher_offers_the_course():
    s = _search(BASE + [("5", "統計學", "黃琴唐")])
    ids = [h.course_id for h in s.search(PLAN, "統計學黃琴唐跟徐漢陽選誰", cfg=CFG)]
    assert ids[0] == "5"
    assert "4" not in ids
    assert s.last_notice == "徐漢陽 這學期沒開統計學"


def test_every_named_teacher_offers_it_no_notice():
    s = _search(BASE + [("5", "統計學", "黃琴唐"), ("7", "統計學", "徐漢陽")])
    ids = [h.course_id for h in s.search(PLAN, "q", cfg=CFG)]
    assert set(ids[:2]) == {"5", "7"}
    assert s.last_notice == ""


def test_unknown_course_keeps_teacher_filter():
    """A named course the catalog does not have (planner noise) leaves the teacher lookup as before."""
    s = _search(BASE)
    plan = Plan(named_course="不存在的課", named_teacher="黃琴唐", cond=ConditionResult())
    assert [h.course_id for h in s.search(plan, "q", cfg=CFG)] == ["3"]
    assert s.last_notice == ""


def test_teacher_only_lookup_unchanged():
    s = _search(BASE)
    plan = Plan(named_teacher="徐漢陽", cond=ConditionResult())
    assert [h.course_id for h in s.search(plan, "q", cfg=CFG)] == ["4"]
    assert s.last_notice == ""


if __name__ == "__main__":
    run(globals())
