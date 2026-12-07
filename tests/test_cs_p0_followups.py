"""P0 follow-ups (p7's P0_followups.md (2) (3) (4), plus (6) and the 打工 LOW; lead p8, 2026/12/07).

    uv run python -m tests.test_cs_p0_followups

- (2) The planner tagging out_of_scope no longer blocks a sentence that has something to search by
  (f223 2 學分的選修 was refused). 選修 / 通識 alone do not count: 外系選修算不算進畢業學分 stays
  out of scope.
- (3) A general-education category (lmt_kind, and kind 通識 as its own dimension kind_ge) is relaxed
  after the time of day and the weekday: a course outside the category does not count toward it,
  one on another day still can be taken. 體育 / 選修 / 必修 / 群修 keep their place.
- (4) A teacher name left with one character after the title is dropped (王老師, f012 騰): one
  teacher this term contains it -> taken as that teacher, code named_teacher_guessed; several or
  none -> named_teacher_unclear with the candidates; the teacher filter is not applied.
- (6) Every listed course misses the topic words while the catalogue has courses named with them:
  code topic_unmatched and a 主題檢查 line. Category words (通識) are not topic words here.
- LOW: 我週五沒課但下午要打工 excludes Friday afternoon only.
"""
from types import SimpleNamespace

from course_search.engine import CourseSearch
from course_search.named_check import resolve_teacher
from course_search.pipeline import RELAX_ORDER, V4Search
from course_search.planner import Plan
from course_search.slots import extract
from course_search.status import (ALL, NAMED_TEACHER_GUESSED, NAMED_TEACHER_UNCLEAR, OUT_OF_SCOPE, TOPIC_UNMATCHED,
                                  reason_codes)
from tools.retrieve import format_v4
from tests._runner import run


def S(days, lo, hi, fit="overlap"):
    return {"weekday": days, "hour_range": [lo, hi], "fit": fit}


def _cat(rows):
    """rows: (course_id, name, teacher, day, (start, end), kind, lmt_kind)"""
    return [SimpleNamespace(course_id=cid, topics=[],
                            course=SimpleNamespace(course_id=cid, name=name, teacher=teacher, time_raw=f"{day}",
                                                   unit="", evaluation="", note="", sub_num=cid[-9:], point=3.0),
                            meta={"name": name, "sessions": [{"weekday": day, "start": a, "end": b}], "point": 3.0,
                                  "lang": "中文", "kind": kind, "lmt_kind": lmt, "unit": ""},
                            grading={"items": []}, restrictions=[], cancelled=False)
            for cid, name, teacher, day, (a, b), kind, lmt in rows]


def _engine(rows):
    cat = _cat(rows)
    bundle = SimpleNamespace(catalog=cat, units=None, aspects={})
    return CourseSearch(bundle, V4Search(cat, doc_fn=lambda c: c.course.name),
                        SimpleNamespace(rerank=False, device="cpu"), "m", dsn=None)


# ── (2) out_of_scope ─────────────────────────────────────────────────────────
def test_out_of_scope_does_not_block_a_searchable_sentence():
    f223 = Plan(intents=["out_of_scope"], cond=extract("2 學分的選修"))
    assert OUT_OF_SCOPE not in reason_codes(f223, 10, [], [])
    assert OUT_OF_SCOPE not in reason_codes(Plan(need="統計", intents=["out_of_scope"]), 10, [], [])
    for q in ("外系選修算不算進畢業學分", "輔系要修的課可以跟本系選修重複認列嗎", "楊慧芳 加簽"):   # r123, r126, r242
        assert OUT_OF_SCOPE in reason_codes(Plan(intents=["out_of_scope"], cond=extract(q)), 10, [], []), q


# ── (3) general-education category after the time ───────────────────────────
def test_ge_category_is_relaxed_after_time():
    for later in ("lmt_kind", "kind_ge"):
        for earlier in ("slot", "hour_range", "weekday", "point"):
            assert RELAX_ORDER.index(earlier) < RELAX_ORDER.index(later), (earlier, later)
    assert RELAX_ORDER.index("kind") < RELAX_ORDER.index("slot")   # 體育 / 選修 keep their place


def test_kind_ge_is_its_own_dimension():
    assert extract("星期一的通識").must == {"weekday": [1], "kind_ge": ["通識"]}
    assert extract("晚上的體育課").must == {"hour_range": [18, 24], "kind": ["體育"]}
    assert extract("選修或通識").must == {"kind": ["選修"], "kind_ge": ["通識"]}
    assert extract("星期一的外文通識").must == {"weekday": [1], "lmt_kind": ["外文通識"]}


def test_monday_ge_keeps_the_category():
    """星期一的外文通識: no 外文通識 on Monday. Give up Monday, keep 外文通識."""
    eng = _engine([("1151000000001", "英文寫作", "李大華", 3, (9, 12), 0, "外文通識"),
                   ("1151000000002", "英國文學", "王小明", 1, (9, 12), 2, "")])
    # the two-course catalogue relaxes everything to reach relax_min; what matters is the order
    for q in ("星期一的外文通識", "星期一的通識"):
        r = eng.query(q, planned=(Plan(need="", cond=extract(q)), ""))
        assert r.diag.steps[0][0] == "weekday", (q, r.diag.steps)
        assert r.hits[0].course_id == "1151000000001" and r.hits[0].violated == ["must:weekday"], q


# ── (4) surname-only teacher ─────────────────────────────────────────────────
TEACHERS = {"周一騰", "王小明", "王大華", "李大華"}


def test_resolve_teacher():
    p, g = resolve_teacher(Plan(named_teacher="騰"), TEACHERS)
    assert p.named_teacher == "周一騰" and g.fragment == "騰" and g.chosen == "周一騰"
    p, g = resolve_teacher(Plan(named_teacher="王老師"), TEACHERS)
    assert p.named_teacher is None and g.chosen is None and g.candidates == ["王大華", "王小明"]
    p, g = resolve_teacher(Plan(named_teacher="張老師"), TEACHERS)
    assert p.named_teacher is None and g.candidates == []
    for full in ("王小明老師", "李大華"):     # a full name is left to the usual path
        p, g = resolve_teacher(Plan(named_teacher=full), TEACHERS)
        assert g is None and p.named_teacher == full


def test_guessed_teacher_is_said_first():
    eng = _engine([("1151000000001", "統計學", "周一騰", 1, (9, 12), 2, ""),
                   ("1151000000002", "會計學", "王小明", 2, (9, 12), 2, ""),
                   ("1151000000003", "經濟學", "王大華", 3, (9, 12), 2, "")])
    r = eng.query("周一騰老師開的課推薦嗎", planned=(Plan(named_teacher="騰"), ""))
    assert r.codes[0] == NAMED_TEACHER_GUESSED and [h.course_id for h in r.hits] == ["1151000000001"]
    text = format_v4(r, eng, 10)
    assert "前提檢查：老師名只有「騰」，以下是周一騰老師的課" in text
    r = eng.query("王老師的課", planned=(Plan(named_teacher="王老師"), ""))
    assert r.codes[0] == NAMED_TEACHER_UNCLEAR and len(r.hits) == 3     # no teacher filter
    assert "本學期名字含「王」的老師有 王大華、王小明（共 2 位）" in format_v4(r, eng, 10)


# ── (6) topic missed by every listed course ──────────────────────────────────
def test_topic_unmatched():
    rows = [("1151000000002", "統計學(一)", "王小明", 2, (13, 16), 2, "")]
    rows += [(f"11510000001{i:02d}", f"社會學{i}", "李大華", 1 + i % 5, (8, 10), 2, "") for i in range(12)]
    eng = _engine(rows)
    plan = Plan(need="統計", cond=extract("早上8點的課"))
    r = eng.query("早上8點的統計課", planned=(plan, ""))
    assert TOPIC_UNMATCHED in r.codes and "1151000000002" not in [h.course_id for h in r.hits]
    line = next(x for x in format_v4(r, eng, 10).splitlines() if x.startswith("主題檢查："))
    assert "「統計」" in line and "不看條件時，課名含這些字的有 1 門" in line and "統計學(一)" in line
    # a listed course with the topic: no code
    r = eng.query("統計", planned=(Plan(need="統計"), ""))
    assert TOPIC_UNMATCHED not in r.codes
    # no course in the catalogue has the words: wording, not a conflict with the conditions
    r = eng.query("早上的量子力學", planned=(Plan(need="量子力學", cond=extract("早上的課")), ""))
    assert TOPIC_UNMATCHED not in r.codes


def test_topic_unmatched_misfires_from_the_r_set():
    """114-2 run: 9 of 11 fires were wrong. A category word as the topic (r070 / r107 / r159 / r207 /
    r215 need=通識: the GE filter already handles it), and a catalogue course with the words only in a
    weekly topic (r038 性別議題 -> 性別教育, r187 公職 -> 基本權, r217 寫程式, r223 財金) while the
    listed courses were on the subject without the literal words."""
    rows = [("1151000000002", "改變世界通識講座", "王小明", 2, (13, 16), 0, "")]
    rows += [(f"11510000001{i:02d}", f"社會學{i}", "李大華", 1 + i % 5, (8, 10), 0, "") for i in range(12)]
    eng = _engine(rows)
    r = eng.query("早上8點的通識", planned=(Plan(need="通識", cond=extract("早上8點的通識")), ""))
    assert TOPIC_UNMATCHED not in r.codes
    eng.bundle.catalog[0].topics = ["性別議題與教育"]
    r = eng.query("早上8點講性別議題的課", planned=(Plan(need="性別議題", cond=extract("早上8點的課")), ""))
    assert TOPIC_UNMATCHED not in r.codes
    # a course named with the words, outside the conditions, still fires (r122 中級法文閱讀, r160)
    r = eng.query("早上8點的改變世界", planned=(Plan(need="改變世界 通識", cond=extract("早上8點的課")), ""))
    assert TOPIC_UNMATCHED in r.codes and r.topic.terms == ["改變世界"]


def test_new_codes_are_distinct():
    assert len(set(ALL)) == len(ALL)
    assert {NAMED_TEACHER_GUESSED, NAMED_TEACHER_UNCLEAR, TOPIC_UNMATCHED} <= set(ALL)


# ── LOW: the busy time is on the free day ────────────────────────────────────
def test_busy_time_after_a_free_day_is_on_that_day():
    c = extract("我週五沒課但下午要打工")
    assert (c.must, c.must_not) == ({"weekday": [5]}, {"slot": [S([5], 13, 18)]})
    c = extract("週五下午沒課但晚上要打工")
    assert (c.must, c.must_not) == ({"weekday": [5], "slot": [S([5], 13, 18, "within")]},
                                    {"slot": [S([5], 18, 24)]})
    c = extract("週二下午有課嗎不要早八")       # not free time: 早八 on every day, as before
    assert c.must_not == {"hour_range": [8, 9]}


if __name__ == "__main__":
    run(globals())
