"""2026/11/30 round 2: credit gaps, relax order, 週五沒課 as a free day, two named teachers.

    uv run python -m tests.test_cs_fixes_1130b

From scheduling_test v5.0（2dd2834）.
"""

from tests._runner import run

from course_search.catalog import teacher_match, teacher_names
from course_search.pipeline import RELAX_ORDER
from course_search.slots import extract


# ── 1. 還差 N 學分 is a quota for the recommender, not a per-course credit condition ──

def test_credit_gap_is_not_a_point_condition():
    for q in ["中文通識還差 2 學分，有沒有寫作負擔小的", "我還差人文通識 2 學分，想要甜、不點名、晚上的",
              "大四最後一學期還差 3 學分自然通識，選什麼最保險", "我還差 4 學分社會通識，有推薦的嗎"]:
        assert "point" not in extract(q).must, q
    assert extract("中文通識還差 2 學分，有沒有寫作負擔小的").must["lmt_kind"] == ["中文通識"]


def test_plain_credit_count_is_still_a_condition():
    assert extract("週五沒課、loading 輕、自然通識 2 學分").must["point"] == 2.0
    assert extract("禮拜五晚上 2 學分的課").must["point"] == 2.0


# ── 2. relax credits before the general-education category ──────────────────

def test_relax_point_before_lmt_kind():
    assert RELAX_ORDER.index("point") < RELAX_ORDER.index("lmt_kind")


# ── 3. a clause that is only 週五沒課 describes the student's free day ───────

def test_free_day_clause_is_positive():
    r = extract("週五沒課、loading 輕、自然通識 2 學分")
    assert r.must["weekday"] == [5] and "weekday" not in r.must_not


def test_course_has_no_class_stays_negative():
    for q, day in [("想修程式設計的課哪門星期二沒課", 2), ("找政治學基礎的課 星期四沒課", 4),
                   ("有沒有財務金融、禮拜四沒課的課", 4)]:
        r = extract(q)
        assert r.must_not.get("weekday") == [day] and "weekday" not in r.must, q


# ── 4. two named teachers ─────────────────────────────────────────────────────

def test_teacher_names_split():
    assert teacher_names("黃琴唐、徐漢陽") == {"黃琴唐", "徐漢陽"}


def test_teacher_match_any_named_teacher():
    assert teacher_match("黃琴唐、徐漢陽", "徐漢陽")
    assert teacher_match("黃琴唐、徐漢陽", "紀耀凱、徐漢陽")
    assert not teacher_match("黃琴唐、徐漢陽", "李大華")
    assert teacher_match("王小明", "王小明、陳一")


if __name__ == "__main__":
    run(globals())
