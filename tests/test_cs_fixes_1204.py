"""2026/12/04 MRR fixes (r211, r193).

- 考 inside 參考 / 思考 / 考古題 is not an exam: 有參考書的課 and 土地法(二)有考古題嗎 were read as
  要有考試. 不要考試 and 要有考試 still cover every exam; 備考 does not count (F1).
- A named teacher is checked against plan.need when the planner leaves named_course empty:
  統計學黃琴唐跟徐漢陽選誰 came back as need=統計學 with no named_course and returned 法制史.

    uv run python -m tests.test_cs_fixes_1204

Same change as scheduling_test fa37d5e.
"""

from tests._runner import run

from types import SimpleNamespace

from course_search.condition_result import ConditionResult
from course_search.assessment import parse_query
from course_search.pipeline import Config, V4Search
from course_search.planner import Plan


ALL = ("小考", "期中考", "期末考")


def test_kao_inside_other_words_is_not_an_exam():
    for q in ("有參考書的課", "要有參考資料", "需要思考的課", "土地法(二)有考古題嗎"):
        assert parse_query(q) == ((), ()), q


def test_exam_words_still_count():
    assert parse_query("不要考試") == ((), ALL)
    assert parse_query("要有考試") == (ALL, ())
    assert parse_query("有備考的課") == ((), ())   # 備考 is preparing, not the course having exams


CFG = Config(rerank=False)
R193 = "統計學黃琴唐跟徐漢陽選誰"


def _search(rows):
    cat = [SimpleNamespace(course=SimpleNamespace(course_id=cid, name=name, teacher=teacher, evaluation=""),
                           course_id=cid, meta={}, grading={}) for cid, name, teacher in rows]
    return V4Search(cat, doc_fn=lambda c: c.course.name)


BASE = [("1", "統計學", "李大華"), ("2", "法制史", "黃琴唐"), ("3", "土耳其文史專題", "徐漢陽"),
        ("4", "經濟學", "陳一")]
PLAN = Plan(need="統計學", named_teacher="黃琴唐, 徐漢陽", cond=ConditionResult())


def test_need_stands_in_for_named_course():
    s = _search(BASE)
    ids = [h.course_id for h in s.search(PLAN, R193, cfg=CFG)]
    assert ids[0] == "1"   # the teachers do not offer 統計學, so the filter is dropped
    assert s.last_notice == "黃琴唐、徐漢陽 這學期沒開統計學"


def test_need_keeps_the_teacher_who_offers_it():
    s = _search(BASE + [("5", "統計學", "黃琴唐")])
    ids = [h.course_id for h in s.search(PLAN, R193, cfg=CFG)]
    assert sorted(ids) == ["2", "5"]   # 黃琴唐 offers 統計學 and stays in the filter; 徐漢陽 leaves it
    assert s.last_notice == "徐漢陽 這學期沒開統計學"


def test_need_that_is_no_course_name_keeps_teacher_filter():
    s = _search(BASE)
    plan = Plan(need="人工智慧", named_teacher="徐漢陽", cond=ConditionResult())
    assert [h.course_id for h in s.search(plan, "q", cfg=CFG)] == ["3"]
    assert s.last_notice == ""


def test_named_exam_drops_the_bare_kao():
    """不想考期中 named one exam; the 考 in front of it must not add the other two (2026/12/04)."""
    assert parse_query("不想考期中") == ((), ("期中考",))
    assert parse_query("不要考期末") == ((), ("期末考",))
    assert parse_query("只考期末") == (("期末考",), ("小考", "期中考"))
    assert parse_query("要有小考") == (("小考",), ())


def test_bare_exam_words_still_mean_every_exam():
    assert parse_query("不要考試") == ((), ALL)
    assert parse_query("要有考試") == (ALL, ())
    assert parse_query("不要考試也不要報告") == ((), ALL + ("書面報告",))


# 2026/12/04 F1: 考 is an exam only as 考試 / 考卷 or as a bare 考 right after the trigger.
# 備考 does not count: 有備考時間的課 is about preparing, and 不用備考 would otherwise rule out every exam.
NO_EXAM = ["要有考察", "要有報考資格的課", "有報考限制嗎", "要有考核", "不要考核太嚴的課", "有考驗思考的課",
           "要有考生", "需要考證照的課", "不考慮遠的教室", "要考量出席", "有參考書的課", "要有參考資料",
           "需要思考的課", "土地法(二)有考古題嗎", "有參考試題嗎", "有備考時間的課"]
EXAM_CASES = {
    "不考": ((), ALL),
    "不用考的通識": ((), ALL),
    "要考的課": (ALL, ()),
    "需要考試的課": (ALL, ()),
    "不用考試": ((), ALL),
    "有考試的課": (ALL, ()),
    "沒有考試": ((), ALL),
    "要有考卷": (ALL, ()),
    "只考期末": (("期末考",), ("小考", "期中考")),
    "不想考期中": ((), ("期中考",)),
    "不要考期末": ((), ("期末考",)),
    "不要考試也不要報告": ((), ALL + ("書面報告",)),
    "要有小考": (("小考",), ()),
    "沒有期末考": ((), ("期末考",)),
}


def test_kao_whitelist_no_exam():
    for q in NO_EXAM:
        assert parse_query(q) == ((), ()), q


def test_kao_whitelist_exam():
    for q, want in EXAM_CASES.items():
        assert parse_query(q) == want, q


# ── F2 (2026/12/04): preferences need evidence; a need that is a full course name ───────────────

def _p(*aspects):
    return [{"aspect": a, "want": "low"} for a in aspects]


def test_prefs_without_evidence_are_dropped():
    from course_search.planner import grounded_prefs
    for aspect, q in [("workload", "不要早八，有沒有下午的體育課"), ("teaching", "不想修英文授課的，有中文班的國際金融嗎"),
                      ("group_work", "商事法要上台報告幾次"), ("grading", "有沒有跟音樂欣賞有關，期末不用考試的"),
                      ("interaction", "週三下午的英文授課通識"), ("grading", "想修電影相關的課，看片寫心得那種")]:
        assert grounded_prefs(_p(aspect), q) == [], (aspect, q)


def test_prefs_with_evidence_are_kept():
    from course_search.planner import grounded_prefs
    for aspect, q in [("workload", "求水課，這學期真的太累"), ("grading", "蔡莫妮很電嗎"), ("difficulty", "個經哪個老師比較不硬"),
                      ("attendance", "陳信木嚴禁遲到嗎"), ("group_work", "有沒有不用分組報告的通識"),
                      ("teaching", "邱淑怡是板書派還是 PPT 派"), ("usefulness", "對找實習有幫助的課有哪些"),
                      ("popularity", "想避開大家都在搶的熱門課"), ("interaction", "想練英文口說，有沒有討論很多的全英課")]:
        assert grounded_prefs(_p(aspect), q) == _p(aspect), (aspect, q)


def test_need_that_is_a_course_name_becomes_named_course():
    p = _search(BASE)._named_from_need(PLAN)
    assert p.named_course == "統計學" and p.need == "統計學"   # need kept, so the reranker still runs


def test_need_stays_a_topic_without_a_teacher_or_a_full_name():
    s = _search(BASE)
    topic = Plan(need="統計學", cond=ConditionResult())
    assert s._named_from_need(topic) is topic
    part = Plan(need="統計", named_teacher="黃琴唐", cond=ConditionResult())
    assert s._named_from_need(part).named_course is None


# 2026/12/04 G3 (r039): 期中 / 期末 right before a negative trigger names the exam.
TERM_CASES = {
    "期末不用考試的": ((), ("期末考",)),
    "期中不想考": ((), ("期中考",)),
    "期中不考": ((), ("期中考",)),
    "期末沒有考試的課": ((), ("期末考",)),
    "期末都不用考試": ((), ("期末考",)),
    "期中期末都不考": ((), ("期中考", "期末考")),
    "不想考試": ((), ALL),
    "期末要有報告": (("書面報告",), ()),
    "期末不用交報告": ((), ("書面報告",)),
    "期末，不想考試": ((), ALL),
}


def test_term_before_negative_trigger():
    for q, want in TERM_CASES.items():
        assert parse_query(q) == want, q


if __name__ == "__main__":
    run(globals())
