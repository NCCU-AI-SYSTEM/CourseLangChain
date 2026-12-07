"""Relaxation ladder (P0-3): which condition gives way first, and what never does.

    uv run python -m tests.test_cs_relax_ladder

Decisions this file pins (user, 2026/12/06):
- The ladder counts the pool after the hard filters: courses the student can never take (identity
  exclusion, already passed, time clash), and the named teacher. Relaxing until 10 courses pass the
  conditions and then removing the blocked ones could leave nothing.
- Hard filters are never relaxed.
- The LLM-extracted filter (unit) goes first, then the rule-extracted conditions; the assessment
  item (不要期中考) goes before the time of day and the weekday, since a course with a midterm can
  still be attended and one at another time may not.
- Every course shown after relaxing carries the conditions it breaks.
"""
from types import SimpleNamespace

from course_search.assessment import profile_from
from course_search.condition_result import ConditionResult
from course_search.pipeline import RELAX_ORDER, Config, V4Search
from course_search.planner import Plan
from course_search.profile import StudentProfile
from tests._runner import run

MON, WED, FRI = 1, 3, 5
MORNING, AFTERNOON = (9, 12), (14, 17)


def _course(cid, name, teacher="李大華", day=WED, hours=AFTERNOON, point=3.0, unit="資訊科學系", kind=2,
            lmt_kind="", lang="中文", items=()):
    meta = {"name": name, "unit": unit, "point": point, "lang": lang, "kind": kind, "lmt_kind": lmt_kind,
            "sessions": [{"weekday": day, "start": hours[0], "end": hours[1]}]}
    course = SimpleNamespace(course_id=cid, name=name, teacher=teacher, evaluation="", note="", sub_num=cid[-9:])
    return SimpleNamespace(course=course, course_id=cid, meta=meta, grading={"items": [(i, None) for i in items]},
                           restrictions=[]), profile_from(list(items), "")


def _search(rows):
    cat = [c for c, _ in rows]
    return V4Search(cat, doc_fn=lambda c: c.course.name, assess={c.course_id: a for c, a in rows})


def _cfg(relax_min=1):
    return Config(rerank=False, relax_min=relax_min, merge_offerings=False)


def _ids(hits):
    return [h.course_id for h in hits]


def test_ladder_order():
    assert RELAX_ORDER == ["unit", "kind", "point", "assessment", "slot", "hour_range", "weekday", "lmt_kind",
                           "kind_ge", "course_lang"]


def test_named_teacher_is_applied_before_counting():
    """王小明週三的課: twelve other teachers teach on Wednesday, 王小明 only on Monday. Counting before the
    teacher filter kept 週三 and returned nothing; counting after it relaxes 週三 and shows his courses."""
    rows = [_course(f"11510000000{i:02d}", f"課{i}", day=WED) for i in range(12)]
    rows += [_course("1151000000100", "機器學習", teacher="王小明", day=MON),
             _course("1151000000101", "深度學習", teacher="王小明", day=MON)]
    s = _search(rows)
    plan = Plan(named_teacher="王小明", cond=ConditionResult(must={"weekday": [WED]}))
    hits = s.search(plan, "王小明週三的課", 10, _cfg(relax_min=10))
    assert sorted(_ids(hits)) == ["1151000000100", "1151000000101"]
    assert all(h.relaxed == ["weekday"] and h.violated == ["must:weekday"] for h in hits)
    assert s.last_diag.steps == [("weekday", 2)]
    assert s.last_diag.full == 0 and s.last_diag.after_hard == 2


def test_blocked_courses_never_come_back():
    """Already passed is a hard filter: relaxing every condition does not bring 統計學 back."""
    rows = [_course("1151000000001", "統計學", day=FRI), _course("1151000000002", "統計學", day=FRI),
            _course("1151000000003", "會計學", day=MON)]
    s = _search(rows)
    profile = StudentProfile(taken_names={"統計學"})
    plan = Plan(need="統計", cond=ConditionResult(must={"weekday": [FRI]}))
    hits = s.search(plan, "星期五的統計", 10, _cfg(), profile=profile)
    assert _ids(hits) == ["1151000000003"]
    assert hits[0].violated == ["must:weekday"]


def test_unit_goes_before_rule_conditions():
    rows = [_course("1151000000001", "資料庫", unit="資訊管理學系", point=2.0),
            _course("1151000000002", "資料庫", unit="資訊科學系", point=3.0)]
    s = _search(rows)
    plan = Plan(need="資料庫", cond=ConditionResult(must={"unit": ["資訊科學"], "point": 2.0}))
    hits = s.search(plan, "資科系 2 學分的資料庫", 10, _cfg())
    assert hits[0].relaxed == ["unit"]
    assert _ids(hits) == ["1151000000001"]           # relaxing unit was enough; point still holds
    assert hits[0].violated == ["must:unit"]


def test_assessment_goes_before_time_of_day():
    """下午、不要期中考: every afternoon course has a midterm. Drop 不要期中考 first and keep the afternoon."""
    rows = [_course("1151000000001", "哲學", hours=AFTERNOON, items=("期中考",)),
            _course("1151000000002", "哲學", hours=MORNING, items=("期末報告",))]
    s = _search(rows)
    plan = Plan(need="哲學", cond=ConditionResult(must={"hour_range": [13, 18]}), assess_not=("期中考",))
    hits = s.search(plan, "下午不要期中考的哲學", 10, _cfg())
    assert _ids(hits) == ["1151000000001"]
    assert hits[0].relaxed == ["assessment"] and hits[0].violated == ["assessment"]


def test_unstated_assessment_is_kept_and_not_a_violation():
    """大綱未註明 stays in the pool and ranks after the clear matches (user, 2026/10/19)."""
    rows = [_course("1151000000001", "哲學", items=()), _course("1151000000002", "哲學", items=("期末報告",))]
    s = _search(rows)
    plan = Plan(need="哲學", assess_not=("期中考",))
    hits = s.search(plan, "不要期中考的哲學", 10, _cfg())
    assert _ids(hits) == ["1151000000002", "1151000000001"]
    assert hits[0].relaxed == [] and all(h.violated == [] for h in hits)


def test_full_matches_rank_first_and_violations_are_per_course():
    """Relaxed to reach the pool size; the courses meeting every condition still come first, and each
    other course names only the conditions it breaks, not every relaxed dimension."""
    rows = [_course("1151000000001", "倫理學", day=FRI, point=2.0),
            _course("1151000000002", "倫理學", day=FRI, point=3.0),
            _course("1151000000003", "倫理學", day=MON, point=2.0)]
    s = _search(rows)
    plan = Plan(need="倫理", cond=ConditionResult(must={"weekday": [FRI], "point": 2.0}))
    hits = s.search(plan, "星期五 2 學分的倫理", 10, _cfg(relax_min=3))
    assert _ids(hits)[0] == "1151000000001" and hits[0].violated == []
    got = {h.course_id: h.violated for h in hits[1:]}
    assert got == {"1151000000002": ["must:point"], "1151000000003": ["must:weekday"]}
    assert s.last_diag.steps == [("point", 2), ("weekday", 3)]


def test_diagnostics_count_each_condition_alone():
    """星期五、英文授課: each alone has courses, together none. The counts tell the student which one to give up."""
    rows = [_course("1151000000001", "經濟學", day=FRI, lang="中文"),
            _course("1151000000002", "經濟學", day=FRI, lang="中文"),
            _course("1151000000003", "經濟學", day=MON, lang="英文")]
    s = _search(rows)
    plan = Plan(need="經濟", cond=ConditionResult(must={"weekday": [FRI], "course_lang": ["英文"]}))
    s.search(plan, "星期五英文授課的經濟", 10, _cfg())
    d = s.last_diag
    assert (d.total, d.after_hard, d.full) == (3, 3, 0)
    assert d.alone == {"weekday": 2, "course_lang": 1}
    assert d.steps == [("weekday", 1)]


def test_hard_filters_emptying_the_pool_skip_the_ladder():
    """pY 2026/12/06: the only course is already passed. Nothing was relaxed, so the reply must not blame
    星期五; the diagnostics say which hard filter emptied the pool."""
    rows = [_course("1151000000001", "統計學", day=FRI)]
    s = _search(rows)
    plan = Plan(need="統計", cond=ConditionResult(must={"weekday": [FRI], "point": 3.0}))
    hits = s.search(plan, "星期五 3 學分的統計", 10, _cfg(), profile=StudentProfile(taken_names={"統計學"}))
    assert hits == []
    d = s.last_diag
    assert d.after_hard == 0 and d.steps == [] and d.hard == [("eligibility", 0)]


def test_hard_breakdown_names_each_filter():
    rows = [_course("1151000000001", "統計學", teacher="王小明"), _course("1151000000002", "會計學", teacher="李大華")]
    s = _search(rows)
    s.search(Plan(named_teacher="王小明"), "王小明的課", 10, _cfg(), profile=StudentProfile(taken_names={"統計學"}))
    assert s.last_diag.hard == [("named_teacher", 1), ("eligibility", 0)]
    s.search(Plan(need="統計"), "統計", 10, _cfg())
    assert s.last_diag.hard == []                      # no hard filter applied, nothing to report


def test_named_teacher_does_not_relax_for_having_few_courses():
    """pY 2026/12/06: 王小明 has 3 courses, 1 on Wednesday. relax_min=10 can never be met by one teacher;
    the Wednesday course answers the question and nothing is relaxed."""
    rows = [_course("1151000000100", "機器學習", teacher="王小明", day=WED),
            _course("1151000000101", "深度學習", teacher="王小明", day=MON),
            _course("1151000000102", "統計學習", teacher="王小明", day=MON)]
    rows += [_course(f"11510000000{i:02d}", f"課{i}", day=WED) for i in range(12)]
    s = _search(rows)
    plan = Plan(named_teacher="王小明", cond=ConditionResult(must={"weekday": [WED]}))
    hits = s.search(plan, "王小明週三的課", 10, _cfg(relax_min=10))
    assert _ids(hits) == ["1151000000100"]
    assert hits[0].relaxed == [] and s.last_diag.steps == []


def test_named_teacher_title_is_stripped_in_the_search():
    """pY r2 2026/12/07: 王小明老師 matched no teacher field, so no teacher filter was applied and ten other
    teachers' courses came back as ok while the premise check (which strips titles) found him."""
    rows = [_course(f"11510000000{i:02d}", f"課{i}") for i in range(12)]
    rows += [_course("1151000000100", "機器學習", teacher="王小明"), _course("1151000000101", "深度學習", teacher="王小明")]
    s = _search(rows)
    hits = s.search(Plan(named_teacher="王小明老師"), "王小明老師的課", 10, _cfg())
    assert sorted(_ids(hits)) == ["1151000000100", "1151000000101"]
    assert s.last_diag.hard == [("named_teacher", 2)]
    s.search(Plan(named_teacher="王老師"), "王老師的課", 10, _cfg())           # a surname only names nobody
    assert s.last_diag.hard == []


def test_named_course_with_assessment_relaxed_is_reported():
    """pY 2026/12/06: 不要期中考的統計學 when every 統計學 has a midterm. The named course still comes back,
    and the relaxation is reported, not hidden as ok."""
    rows = [_course("1151000000001", "統計學", items=("期中考",)), _course("1151000000002", "統計學", items=("期中考",)),
            _course("1151000000003", "會計學", items=("期末報告",))]
    s = _search(rows)
    plan = Plan(named_course="統計學", assess_not=("期中考",))
    hits = {h.course_id: h for h in s.search(plan, "不要期中考的統計學", 10, _cfg(relax_min=10))}
    assert {"1151000000001", "1151000000002"} <= set(hits)
    assert hits["1151000000001"].relaxed == ["assessment"] and hits["1151000000001"].violated == ["assessment"]
    assert s.last_diag.steps == [("assessment", 2)]          # counted over the two 統計學 classes


def test_named_course_with_assessment_met_is_not_relaxed():
    rows = [_course("1151000000001", "統計學", items=("期中考",)), _course("1151000000002", "統計學", items=("期末報告",))]
    s = _search(rows)
    hits = s.search(Plan(named_course="統計學", assess_not=("期中考",)), "不要期中考的統計學", 10, _cfg(relax_min=10))
    assert _ids(hits)[0] == "1151000000002" and s.last_diag.steps == []


def test_named_course_skips_the_ladder_but_reports_violations():
    """A named course is looked up, not filtered (named_skips_conditions); its breaks are still shown."""
    rows = [_course("1151000000001", "統計學", day=MON), _course("1151000000002", "會計學", day=FRI)]
    s = _search(rows)
    plan = Plan(named_course="統計學", cond=ConditionResult(must={"weekday": [FRI]}))
    hits = {h.course_id: h for h in s.search(plan, "星期五的統計學", 10, _cfg())}
    named = hits["1151000000001"]
    assert named.relaxed == [] and named.violated == ["must:weekday"]
    assert s.last_diag.steps == []


def test_no_conditions_no_diagnostics_noise():
    rows = [_course("1151000000001", "統計學")]
    s = _search(rows)
    hits = s.search(Plan(need="統計"), "統計", 10, _cfg())
    assert _ids(hits) == ["1151000000001"] and hits[0].violated == [] and hits[0].relaxed == []
    assert s.last_diag.steps == [] and s.last_diag.alone == {}


# ── after a category is relaxed, courses that keep it rank first (MEDIUM-4, lead p8 2026/12/08) ──
# Without an encoder the candidates are the first 50 of the catalogue in catalogue order, so a
# category course put last is ranked last, or never a candidate, unless the search handles it.
def _cid(i):
    return f"1151{i:09d}"


def _others(n, **kw):
    return [_course(_cid(i), f"課{i}", kind=2, **kw) for i in range(1, n + 1)]


def _pe(i, **kw):
    return _course(_cid(i), f"體育{i}", kind=1, **kw)


def test_kept_category_ranks_first_after_the_category_is_relaxed():
    for must, kw in [
        ({"kind": ["體育"]}, None),
        ({"kind": ["必修"]}, {"kind": 1}),
        ({"kind": ["群修"]}, {"kind": 3}),
        ({"kind_ge": ["通識"]}, {"kind": 4}),
        ({"lmt_kind": ["社會通識"]}, {"kind": 4, "lmt_kind": "社會通識"}),
    ]:
        keep = _pe(900) if kw is None else _course(_cid(900), "哲學", **kw)
        s = _search(_others(5) + [keep])
        # no course has 2 credits, so the kept course breaks a condition too and is not a full match
        plan = Plan(cond=ConditionResult(must={**must, "point": 2.0}))
        hits = s.search(plan, "q", 10, _cfg(relax_min=3))
        assert _ids(hits)[0] == _cid(900), (must, _ids(hits))
        assert hits[0].violated == ["must:point"] and len(hits) == 6


def test_kept_category_outside_the_candidates_is_added():
    """選修 relaxed with another condition still broken: the two PE courses sit after 60 others."""
    s = _search(_others(60, point=3.0) + [_pe(900), _pe(901)])
    plan = Plan(cond=ConditionResult(must={"kind": ["體育"], "point": 2.0}))
    hits = s.search(plan, "2 學分的體育", 10, _cfg(relax_min=3))
    assert _ids(hits)[:2] == [_cid(900), _cid(901)], _ids(hits)
    assert hits[0].violated == ["must:point"] and hits[2].violated == ["must:kind", "must:point"]


def test_added_candidates_pass_every_condition_still_in_force():
    """The category course in another language, or already passed, never comes back."""
    rows = _others(60, lang="英文") + [_pe(900, lang="中文"), _pe(901, lang="英文"),
                                       _course(_cid(902), "體育游泳", kind=1, lang="英文")]
    s = _search(rows)
    plan = Plan(cond=ConditionResult(must={"kind": ["體育"], "course_lang": ["英文"]}))
    profile = StudentProfile(taken_names={"體育游泳"})
    hits = s.search(plan, "英文授課的體育", 10, _cfg(relax_min=3), profile=profile)
    assert s.last_diag.steps[0][0] == "kind" and "course_lang" not in hits[0].relaxed
    assert _ids(hits)[0] == _cid(901)
    assert _cid(900) not in _ids(hits) and _cid(902) not in _ids(hits)


def test_added_candidates_are_capped():
    s = _search(_others(60) + [_pe(900 + i) for i in range(30)])
    plan = Plan(cond=ConditionResult(must={"kind": ["體育"], "point": 2.0}))
    hits = s.search(plan, "2 學分的體育", 100, _cfg(relax_min=3))
    kept = [h for h in hits if "must:kind" not in h.violated]
    assert len(kept) == Config().category_extra == 10 and hits[:10] == kept
    assert len(hits) == 60                       # 50 candidates plus the 10 added


def test_unstated_assessment_still_ranks_after_a_clear_course_outside_the_category():
    """大綱未註明排最後 (user, 2026/10/19) outranks the category."""
    rows = _others(3, items=("期末報告",)) + [_pe(900, items=())]
    s = _search(rows)
    plan = Plan(cond=ConditionResult(must={"kind": ["體育"], "point": 2.0}), assess_not=("期中考",))
    hits = s.search(plan, "不要期中考的 2 學分體育", 10, _cfg(relax_min=3))
    assert _ids(hits)[-1] == _cid(900), _ids(hits)


def test_added_candidates_are_reranked_and_the_head_stays():
    seen = []

    class _Reranker:
        def score(self, text, docs):
            seen.extend(docs)
            return [0.5] * len(docs)

    s = _search(_others(60) + [_pe(900)])
    s.reranker = _Reranker()
    plan = Plan(need="運動", cond=ConditionResult(must={"kind": ["體育"], "point": 2.0}))
    hits = s.search(plan, "2 學分的運動", 10, Config(relax_min=3, merge_offerings=False))
    assert _ids(hits)[0] == _cid(900) and hits[0].rerank_prob == 0.5
    assert seen == [f"課{i}" for i in range(1, 21)] + ["體育900"]


def test_other_relaxations_add_nothing():
    """Only the weekday is given up: the candidates are the same 50 as before."""
    s = _search(_others(60, day=MON))
    hits = s.search(Plan(cond=ConditionResult(must={"weekday": [FRI]})), "星期五的課", 100, _cfg(relax_min=3))
    assert len(hits) == 50


if __name__ == "__main__":
    run(globals())
