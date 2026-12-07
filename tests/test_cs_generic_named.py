"""A subject plus 課 is a topic, not a named course (production, 2026/12/07).

    uv run python -m tests.test_cs_generic_named

早上8點的統計課 opened with 統計課本學期沒有開: e4b put 統計課 in named_course, so the premise check
reported named_course_missing and the named lookup skipped the time condition. Decided (lead p8):
- 統計課, 經濟的課, 一門程式課 and the like are need; so is a category word (這門通識).
- Only a full course name, a quoted name, or one equal to a catalogue name counts as named; 書法課
  with 書法 in the catalogue names 書法.
- The premise check runs only on a named course that holds, so a course the student really named
  and the term lacks still gets its correction (民法債編總論(一) 這學期哪個老師開).
"""
from types import SimpleNamespace

from course_search.condition_result import ConditionResult
from course_search.engine import CourseSearch
from course_search.named_check import vet_named
from course_search.pipeline import V4Search
from course_search.planner import Plan
from course_search.slots import extract
from course_search.status import NAMED_COURSE_MISSING
from tests._runner import run

CATALOG = [("1151000000001", "社會統計(二)", 3, (8, 12)), ("1151000000002", "統計學(一)", 2, (13, 16)),
           ("1151000000003", "統計學(二)", 4, (9, 12)), ("1151000000004", "書法", 5, (14, 16)),
           ("1151000000005", "民法債編總論(二)", 1, (9, 12)), ("1151000000006", "程式設計(一)", 2, (9, 12))]
NAMES = {"社會統計", "統計學", "書法", "民法債編總論", "程式設計"}


def _engine():
    cat = [SimpleNamespace(course_id=cid, course=SimpleNamespace(course_id=cid, name=name, teacher="李大華",
                                                                 time_raw="", unit="", evaluation="", note="",
                                                                 sub_num=cid[-9:]),
                           meta={"name": name, "sessions": [{"weekday": day, "start": a, "end": b}],
                                 "point": 3.0, "lang": "中文", "kind": 2, "lmt_kind": "", "unit": ""},
                           grading={}, restrictions=[]) for cid, name, day, (a, b) in CATALOG]
    bundle = SimpleNamespace(catalog=cat, units=None, aspects={})
    return CourseSearch(bundle, V4Search(cat, doc_fn=lambda c: c.course.name),
                        SimpleNamespace(rerank=False, device="cpu"), "m", dsn=None)


GENERIC = [   # (query, what e4b may put in named_course, need afterwards)
    ("早上8點的統計課", "統計課", "統計"),
    ("有沒有經濟的課", "經濟的課", "經濟"),
    ("想修一門程式課", "一門程式課", "程式"),
    ("心理學相關的課推薦", "心理學相關的課", "心理學"),
    ("這門通識好搶嗎", "通識", ""),     # a category word: the rules already read 通識 as a kind
]
NAMED = [   # (query, named_course, named_course afterwards)
    ("民法債編總論(一) 這學期哪個老師開", "民法債編總論(一)", "民法債編總論(一)"),
    ("統計學 哪個老師", "統計學", "統計學"),
    ("「人工智慧導論」有開嗎", "人工智慧導論", "人工智慧導論"),
    ("書法課有開嗎", "書法課", "書法"),
    ("電影配樂概論這堂值得修嗎", "電影配樂概論", "電影配樂概論"),
]


def test_a_subject_plus_course_is_a_topic():
    for q, named, need in GENERIC:
        p = vet_named(Plan(named_course=named), q, NAMES)
        assert p.named_course is None and p.need == need, (q, p.named_course, p.need)


def test_the_planners_own_topic_is_kept():
    p = vet_named(Plan(named_course="統計課", need="社會統計"), "早上8點的統計課", NAMES)
    assert p.named_course is None and p.need == "社會統計"


def test_real_course_names_stay_named():
    for q, named, after in NAMED:
        assert vet_named(Plan(named_course=named), q, NAMES).named_course == after, q


def test_no_premise_correction_for_a_subject():
    """The production question: no 統計課本學期沒有開, and the time condition applies again."""
    eng = _engine()
    plan = Plan(named_course="統計課", need="統計", cond=extract("早上8點的統計課"))
    r = eng.query("早上8點的統計課", planned=(plan, ""))
    assert r.plan.named_course is None and r.premise is None
    assert NAMED_COURSE_MISSING not in r.codes
    assert [h.course_id for h in r.hits][:1] == ["1151000000001"]
    assert all(h.course_id == "1151000000001" or h.relaxed for h in r.hits)


def test_a_named_course_the_term_lacks_still_gets_its_correction():
    eng = _engine()
    for q, named in [("民法債編總論(一) 這學期哪個老師開", "民法債編總論(一)"),
                     ("「人工智慧導論」有開嗎", "人工智慧導論"), ("電影配樂概論這堂值得修嗎", "電影配樂概論")]:
        r = eng.query(q, planned=(Plan(named_course=named, cond=ConditionResult()), ""))
        assert r.plan.named_course == named and NAMED_COURSE_MISSING in r.codes, (q, r.codes)
    r = eng.query("書法課有開嗎", planned=(Plan(named_course="書法課"), ""))
    assert r.plan.named_course == "書法" and NAMED_COURSE_MISSING not in r.codes


if __name__ == "__main__":
    run(globals())
