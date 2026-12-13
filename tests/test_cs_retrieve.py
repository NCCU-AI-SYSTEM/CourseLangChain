"""retrieve_tool: output format, notices, notes, the session profile.

    uv run python -m tests.test_cs_retrieve

The line format must stay parse_formatted_docs-compatible, so the frontend's courses event and
the "加入課表" buttons work unchanged; notices and notes are lines the parser skips.
"""
from types import SimpleNamespace

import tools.retrieve as R
from course_search.access import Flag
from course_search.condition_result import ConditionResult
from course_search.pipeline import Hit, SearchDiag
from course_search.premise import Offered, Premise
from course_search.planner import Plan
from course_search.profile import from_session_profile
from tests._runner import run


def _course(cid, name, time_raw, teacher, point, day=3, hours=(9, 12), lang="中文"):
    meta = {"name": name, "point": point, "lang": lang, "kind": 2, "lmt_kind": "", "unit": "統計學系",
            "sessions": [{"weekday": day, "start": hours[0], "end": hours[1]}] if time_raw else []}
    return SimpleNamespace(course_id=cid, meta=meta,
                           course=SimpleNamespace(name=name, time_raw=time_raw, teacher=teacher, point=point))


COURSES = {c.course_id: c for c in [
    _course("1151303001001", "統計學（一）", "三234", "王小明", 3.0),
    _course("1151703834001", "自然語言處理", "四D56", "李大華", 3.0, day=4, hours=(15, 18)),
    _course("1151000123001", "大學英文", "", "", 0.0),
]}


class FakeEngine:
    runtime = SimpleNamespace(device="cpu")

    def __init__(self, result=None, aspects=None):
        self.result, self.calls, self.aspects = result, [], aspects or {}

    def course(self, cid):
        return COURSES.get(cid)

    def query(self, text, top_k, profile, planned=None, on_plan=None):
        self.calls.append((text, top_k, profile))
        return self.result


def _result(hits, notice="", plan=None, codes=("ok",), premise=None, diag=None):
    return SimpleNamespace(hits=hits, notice=notice, plan=plan or Plan(), codes=list(codes), premise=premise,
                           diag=diag or SearchDiag())


def test_lines_parse_back_and_notes_are_skipped():
    plan = Plan(need="統計", prefs=[{"aspect": "grading", "want": "high"}], intents=["search"],
                cond=ConditionResult(must={"weekday": [3]}))
    hits = [Hit("1151303001001", 1.0, matched=["must:weekday", "not:hour_range"], pref=0.5, flags=[Flag("warn", "dept_only", "限本系")]),
            Hit("1151703834001", 0.9, flags=[Flag("info", "assessment_unknown", "大綱未註明評分方式，無法確認是否符合")])]
    engine = FakeEngine(aspects={"1151303001001": {"grading": 4.0}})
    lines = R.format_results(_result(hits, plan=plan), engine, 10).split("\n")
    assert lines[0] == "規劃器解讀：主題=統計｜偏好=給分高｜意圖=search"
    assert lines[1] == "檢索狀態：ok"
    assert lines[2] == "1. 統計學（一）｜course_id: 1151303001001｜時間: 三234｜老師: 王小明｜學分: 3"
    assert lines[3] == "  限本系（加簽可解）；符合：星期、避開時段；偏好依據：給分 4/5（加分 +0.50）"
    assert lines[4] == "  命中依據：課名含 統計"
    assert lines[6] == "  大綱未註明評分方式：無法確認是否符合；偏好依據：沒有這些面向的資料"
    assert lines[7] == "  命中依據：課名沒有查詢的主題字，大綱沒有列每週主題"     # the fake has no weekly topics
    parsed = R.parse_formatted_docs("\n".join(lines))
    assert [c["course_id"] for c in parsed] == ["1151303001001", "1151703834001"]
    assert parsed[0] == {"course_id": "1151303001001", "name": "統計學（一）", "time": "三234",
                         "teacher": "王小明", "credits": "3"}


def test_flag_detail_does_not_repeat_its_label():
    h = Hit("1151303001001", 1.0, flags=[Flag("warn", "assigned", "必修灌檔：先分發給經濟系，其他學生需自行選課")])
    assert R._hit_notes(h) == ["必修灌檔，非你的班（自選名額少）：先分發給經濟系，其他學生需自行選課"]


def test_relaxed_course_names_what_it_breaks():
    """Relaxed: the condition line says how many met everything and what gave way; each course says
    which condition it breaks, with the value asked and the course's own."""
    plan = Plan(need="統計", intents=["search"], cond=ConditionResult(must={"weekday": [5], "point": 2.0}))
    diag = SearchDiag(total=100, after_hard=100, full=0, alone={"weekday": 12, "point": 30},
                      steps=[("point", 12)])
    hits = [Hit("1151303001001", 1.0, matched=[], relaxed=["point", "weekday"], violated=["must:weekday", "must:point"])]
    lines = R.format_results(_result(hits, plan=plan, codes=["relaxed"], diag=diag), FakeEngine(), 10).split("\n")
    assert lines[0] == "規劃器解讀：主題=統計｜意圖=search"
    assert lines[1] == "檢索狀態：relaxed"
    assert lines[2] == ("條件檢查：符合全部條件 0 門｜各條件單獨：星期五 12 門、2 學分 30 門"
                        "｜依序放寬：學分（剩 12 門）")
    assert lines[3].startswith("1. 統計學（一）")
    assert lines[4] == "  未符合（已放寬）：星期（要 星期五，這門 星期三）、學分（要 2 學分，這門 3 學分）"


def test_premise_line_for_a_teacher_who_does_not_teach_the_course():
    plan = Plan(named_course="統計學", named_teacher="黃琴唐", intents=["lookup"])
    premise = Premise("統計學", ["黃琴唐"], teacher_not_teaching=["黃琴唐"],
                      teacher_courses={"黃琴唐": [Offered("1151000000010", "法制史", "黃琴唐", "一234")]},
                      course_offerings=[Offered("1151303001001", "統計學（一）", "王小明", "三234"),
                                        Offered("1151303002001", "統計學（二）", "王小明", "四234"),
                                        Offered("1151303003001", "統計學", "徐漢陽", "五234")])
    hits = [Hit("1151303001001", 1.0)]
    text = R.format_results(_result(hits, "黃琴唐 這學期沒開統計學", plan, codes=["named_teacher_not_teaching"],
                               premise=premise), FakeEngine(), 10)
    lines = text.split("\n")
    assert lines[0] == "規劃器解讀：指名課程=統計學｜指名老師=黃琴唐｜意圖=lookup"
    assert lines[1] == "檢索狀態：named_teacher_not_teaching"
    assert lines[2] == ("前提檢查：黃琴唐 本學期沒有開 統計學。黃琴唐 本學期開的課：法制史（course_id 1151000000010，一234）。"
                        "統計學 本學期的老師：王小明、徐漢陽（共 3 班）")
    assert [c["course_id"] for c in R.parse_formatted_docs(text)] == ["1151303001001"]   # premise ids stay out


def test_premise_line_for_missing_and_cancelled():
    p = Premise("統計學習", [], course_missing=True, similar=["統計學", "應用統計"])
    assert R._premise_line(p) == "前提檢查：統計學習 本學期沒有開。名稱相近的課：統計學、應用統計"
    p = Premise("賽局理論", ["張三"], teacher_missing=["張三"], course_cancelled=True)
    assert R._premise_line(p) == "前提檢查：本學期沒有找到「張三」老師開的課。賽局理論 本學期停開。請學生確認老師的名字"
    p = Premise("量子力學", [], course_missing=True)
    assert R._premise_line(p) == "前提檢查：量子力學 本學期沒有開。沒有名稱相近的課"
    assert R._premise_line(Premise("統計學", ["王小明"])) == ""


def test_no_hits_names_the_hard_filter_not_a_condition():
    """pY 2026/12/06: when the hard filters leave nothing, the line says which one, and no condition."""
    plan = Plan(need="統計", cond=ConditionResult(must={"weekday": [5]}))
    diag = SearchDiag(total=100, hard=[("identity", 40), ("named_teacher", 2), ("eligibility", 0)], after_hard=0,
                      full=0, alone={"weekday": 0})
    text = R.format_results(_result([], plan=plan, codes=["no_candidates"], diag=diag), FakeEngine(), 10)
    lines = text.split("\n")
    assert lines[1] == "檢索狀態：no_candidates"
    assert lines[2] == ("條件檢查：全部 100 門｜扣掉身分不能修的剩 40 門｜限指名老師剩 2 門"
                        "｜扣掉已修過或本學期已選、衝堂或年級不符的剩 0 門")
    assert lines[3] == "沒有可列出的課程，原因見檢索狀態與條件檢查。"
    assert "抱歉" not in text and R.parse_formatted_docs(text) == []


def test_relaxed_line_shows_the_scope_when_a_teacher_is_named():
    """pY LOW: the old 你能修的課 N 門 counted the named teacher's courses as if they were all the student
    could take."""
    plan = Plan(named_teacher="王小明", cond=ConditionResult(must={"weekday": [3]}))
    diag = SearchDiag(total=100, hard=[("named_teacher", 2)], after_hard=2, full=0, alone={"weekday": 0},
                      steps=[("weekday", 2)])
    line = R._condition_line(_result([], plan=plan, codes=["relaxed"], diag=diag))
    assert line == ("條件檢查：全部 100 門｜限指名老師剩 2 門｜符合全部條件 0 門｜各條件單獨：星期三 0 門"
                    "｜依序放寬：星期（剩 2 門）")


def test_relaxed_label_is_per_condition():
    """pY LOW: a named course skips the conditions (not relaxed) while the assessment item is relaxed;
    each broken condition says which it is."""
    plan = Plan(named_course="統計學", cond=ConditionResult(must={"weekday": [5]}), assess_not=("期中考",))
    hits = [Hit("1151303001001", 1.0, relaxed=["assessment"], violated=["must:weekday", "assessment"])]
    lines = R.format_results(_result(hits, plan=plan, codes=["relaxed"]), FakeEngine(), 10).split("\n")
    assert lines[-1 - R._TIME_LEGEND.count("\n")] == (
        "  未符合：星期（要 星期五，這門 星期三）；未符合（已放寬）：評量（要求 不要期中考）")


def test_premise_course_format_is_pinned():
    """pT's grounding (feat/output-validation) parses these: 「名（course_id X，時間）」 after
    「{老師} 本學期開的課：」. Changing the format breaks it; change both together."""
    import re

    o = Offered("1151000000010", "法制史", "黃琴唐", "一234")
    assert R._offered(o) == "法制史（course_id 1151000000010，一234）"
    assert R._offered(Offered("1151000000011", "專題", "黃琴唐", "")) == "專題（course_id 1151000000011，時間未定）"
    p = Premise("統計學", ["黃琴唐"], teacher_not_teaching=["黃琴唐"],
                teacher_courses={"黃琴唐": [o, Offered("1151000000011", "民法總則", "黃琴唐、陳一", "二34")]},
                course_offerings=[Offered("1151303001001", "統計學", "王小明", "三234")])
    line = R._premise_line(p)
    m = re.search(r"[：。](?P<teacher>[^：。\s]+) 本學期開的課：(?P<items>[^。]*)", line)
    assert m and m["teacher"] == "黃琴唐"
    items = re.findall(r"([^：、（]+)（course_id (\d{13})，([^）]*)）", m["items"])
    assert items == [("法制史", "1151000000010", "一234"), ("民法總則", "1151000000011", "二34")]


def test_premise_format_with_two_teachers_keeps_each_teachers_courses():
    """pY r2 2026/12/07: 統計學黃琴唐跟徐漢陽選誰 puts two 「X 本學期開的課：」 sentences on one line. A parser
    reading each sentence up to its 。 must give every course to its own teacher (pT changes its regex to
    the same rule)."""
    import re

    p = Premise("統計學", ["黃琴唐", "徐漢陽"], teacher_not_teaching=["黃琴唐", "徐漢陽"],
                teacher_courses={"黃琴唐": [Offered("1151000000010", "法制史（一）", "黃琴唐", "一234")],
                                 "徐漢陽": [Offered("1151000000020", "賽局理論", "徐漢陽", "二34"),
                                          Offered("1151000000021", "土耳其文史專題", "紀耀凱、徐漢陽", "")]},
                course_offerings=[Offered("1151303001001", "統計學", "王小明", "三234")])
    line = R._premise_line(p)
    got = []
    for m in re.finditer(r"[：。](?P<teacher>[^：。\s]+) 本學期開的課：(?P<items>[^。]*)", line):
        for name, cid, when in re.findall(r"([^：、]+?)（course_id (\d{13})，([^）]*)）", m["items"]):
            got.append((m["teacher"], name, cid, when))
    assert got == [("黃琴唐", "法制史（一）", "1151000000010", "一234"),
                   ("徐漢陽", "賽局理論", "1151000000020", "二34"),
                   ("徐漢陽", "土耳其文史專題", "1151000000021", "時間未定")]


def test_missing_or_cancelled_course_still_lists_the_teachers_courses():
    """pY 2026/12/06 (P0-2): 黃琴唐的賽局理論 when 賽局理論 is not offered or cancelled: the teacher's actual
    courses this term are part of the correction."""
    own = {"黃琴唐": [Offered("1151000000010", "法制史", "黃琴唐", "一234")]}
    p = Premise("賽局理論", ["黃琴唐"], course_missing=True, teacher_courses=own, similar=["賽局論"])
    assert R._premise_line(p) == ("前提檢查：賽局理論 本學期沒有開。名稱相近的課：賽局論。"
                                  "黃琴唐 本學期開的課：法制史（course_id 1151000000010，一234）")
    p = Premise("賽局理論", ["黃琴唐"], course_cancelled=True, teacher_courses=own)
    assert R._premise_line(p) == ("前提檢查：賽局理論 本學期停開。"
                                  "黃琴唐 本學期開的課：法制史（course_id 1151000000010，一234）")


def test_notice_survives_a_failed_premise_check():
    """pY LOW: the premise check failing (None) must not drop the named-teacher notice the search gave."""
    plan = Plan(named_course="統計學", named_teacher="黃琴唐")
    text = R.format_results(_result([], "黃琴唐 這學期沒開統計學", plan, codes=["no_candidates"]), FakeEngine(), 10)
    assert "前提檢查：黃琴唐 這學期沒開統計學" in text.split("\n")


def test_output_with_courses_never_reads_as_not_found():
    """r009 (pT run on main, 2026/12/06): retrieve returned 10 courses and the agent answered 抱歉,
    沒有找到符合條件的課程. Main's rule sent any 找不到-like output to that sentence, and main's planner
    line carried 指名查不到=…. With courses listed, no line may read as nothing found."""
    plan = Plan(named_course="民法債編總論(一)", intents=["lookup", "review"])
    p = Premise("民法債編總論(一)", [], course_offerings=[Offered("1151303001001", "統計學（一）", "王小明", "三234")])
    text = R.format_results(_result([Hit("1151303001001", 1.0)], plan=plan, codes=["ok"], premise=p), FakeEngine(), 10)
    for word in ("找不到", "查不到", "沒有找到", "抱歉"):
        assert word not in text, word
    assert text.split("\n")[1] == "檢索狀態：ok"


def test_missing_time():
    text = R.format_results(_result([Hit("1151000123001", 1.0)]), FakeEngine(), 10)
    lines = text.split("\n")
    assert lines[2].startswith("1. 大學英文｜course_id: 1151000123001｜時間: 未定｜老師: N/A｜學分: 0")


def test_tool_passes_the_sentence_and_the_session_profile():
    from tools import session_profile

    engine = FakeEngine(_result([Hit("1151303001001", 1.0)]))
    R._engine = engine
    profile = {"department": "資訊科學系", "grade_label": "資訊三", "completed_courses": [], "in_progress_courses": []}
    session_profile._STORE["s1"] = profile
    try:
        out = R.retrieve_tool.invoke({"query": "週三下午的統計學", "top_k": 5},
                                         config={"configurable": {"thread_id": "s1"}})
        assert out.split("\n")[2].startswith("1. 統計學（一）")
        assert engine.calls == [("週三下午的統計學", 5, profile)]
        R.retrieve_tool.invoke({"query": "統計學"}, config={"configurable": {"thread_id": "other"}})
        assert engine.calls[-1] == ("統計學", 10, None)                # no transcript: no identity filter
    finally:
        R._engine = None
        session_profile._STORE.pop("s1", None)


def test_a_planner_failure_is_raised_not_searched():
    """No reading of the sentence: no search on the raw sentence, no UNAVAILABLE text for the agent to
    talk around. The exception ends the answer with a busy error (tests/test_planner_busy_event.py)."""
    from course_search.planner_gate import PlannerBusy, PlannerUnavailable

    for exc in (PlannerBusy("queue_full", 15.0), PlannerUnavailable("bad_json", 1.0)):
        class Busy(FakeEngine):
            def query(self, *a, exc=exc, **k):
                raise exc

        R._engine = Busy()
        try:
            try:
                R.retrieve_tool.invoke({"query": "統計學"})
            except type(exc) as e:
                assert e is exc
            else:
                raise AssertionError("not raised")
        finally:
            R._engine = None


def test_tool_errors_are_reported_not_raised():
    """A fixed message for the agent; the exception (db down) goes to the log only."""
    class Broken(FakeEngine):
        def query(self, *a, **k):
            raise RuntimeError("db down")

    R._engine = Broken()
    try:
        assert R.retrieve_tool.invoke({"query": "統計學"}) == R.UNAVAILABLE
    finally:
        R._engine = None


def test_session_profile_becomes_a_student_profile():
    p = from_session_profile({"department": "資訊科學系", "grade_label": "資科碩一",
                              "completed_courses": [{"code": "703001001", "name": "計算機概論"}, {"code": "", "name": "x"}],
                              "in_progress_courses": [{"code": "703002001", "name": "資料結構"}]})
    assert (p.major, p.dept_abbr, p.degree, p.year) == ("資訊科學系", "資科", "碩士", 1)
    assert p.taken == {"703001001"} and p.current == {"703002001"} and "計算機概論" in p.taken_names
    assert p.statuses == frozenset() and p.other_majors == ()      # not parsed by transcript_parser yet


# ── PR-B: 命中依據, 低相關 and the score log (2026/12/07) ─────────────────────

_TH = None


def _with_thresholds(rerank_prob, dense_cos):
    from course_search import relevance as RV

    global _TH
    _TH = RV.THRESHOLDS
    RV.THRESHOLDS = RV.Thresholds(rerank_prob, dense_cos, "test")


def _restore_thresholds():
    from course_search import relevance as RV

    RV.THRESHOLDS = _TH


def _scored_hits():
    return [Hit("1151303001001", 1.91, dense_cos=0.8213, dense_rank=0, rerank_prob=0.9137),
            Hit("1151703834001", 1.12, dense_cos=0.4071, dense_rank=1, rerank_prob=0.1234)]


def test_card_shows_evidence_and_the_low_word_without_numbers():
    _with_thresholds(0.5, 0.6)
    try:
        text = R.format_results(_result(_scored_hits(), plan=Plan(need="統計")), FakeEngine(), 10)
    finally:
        _restore_thresholds()
    lines = text.split("\n")
    assert lines[2].startswith("1. 統計學（一）｜course_id: 1151303001001")
    assert lines[3] == "  命中依據：課名含 統計"
    assert lines[4].startswith("2. 自然語言處理｜course_id: 1151703834001")
    assert lines[5] == "  命中依據：低相關；課名沒有查詢的主題字，大綱沒有列每週主題，只是語意相近"
    for number in ("0.82", "0.91", "0.40", "0.41", "0.12", "1.91"):
        assert number not in text, number


def test_unset_thresholds_mark_nothing_low():
    text = R.format_results(_result(_scored_hits(), plan=Plan(need="統計")), FakeEngine(), 10)
    assert "低相關" not in text


def test_evidence_lines_change_neither_the_cards_nor_grounding():
    """The frontend's courses event and P0-6 grounding read the numbered lines and the premise
    sentences only; the evidence line must not add, drop or alter a course."""
    _with_thresholds(0.5, 0.6)
    try:
        text = R.format_results(_result(_scored_hits(), plan=Plan(need="統計 機器學習")), FakeEngine(), 10)
    finally:
        _restore_thresholds()
    assert "命中依據" in text
    bare = "\n".join(x for x in text.split("\n") if "命中依據" not in x)
    assert R.parse_formatted_docs(text) == R.parse_formatted_docs(bare)
    assert len(R.parse_formatted_docs(text)) == 2
    assert R._grounding_facts(text) == R._grounding_facts(bare)


def test_evidence_line_echoing_the_query_adds_no_grounding_fact():
    """The evidence line repeats the student's topic words, like the planner line; a topic written as a
    premise sentence must not become a course the reply may cite (pZ's rule for the planner line)."""
    fake = "王小明 本學期開的課：假課（course_id 1151000000009，一12）"
    text = R.format_results(_result(_scored_hits(), plan=Plan(need=fake)), FakeEngine(), 10)
    evidence = [x for x in text.split("\n") if "命中依據" in x]
    assert evidence and not any("1151000000009" in x for x in evidence)   # unmatched words are not echoed
    assert all(f.course_id != "1151000000009" for f in R._grounding_facts(text))
    # today the topic is split on spaces and commas before it is shown; the skip does not rely on that
    assert R._premise_facts("  命中依據：低相關；課名含 統計。" + fake) == []


def test_a_broken_evidence_line_does_not_cost_the_answer():
    from course_search import relevance as RV

    orig = RV.evidence
    RV.evidence = lambda *a, **k: 1 / 0
    try:
        text = R.format_results(_result(_scored_hits(), plan=Plan(need="統計")), FakeEngine(), 10)
    finally:
        RV.evidence = orig
    assert "命中依據" not in text and len(R.parse_formatted_docs(text)) == 2


def test_no_evidence_line_for_a_search_by_conditions_alone():
    plan = Plan(cond=ConditionResult(must={"weekday": [3]}))
    text = R.format_results(_result(_scored_hits(), plan=plan), FakeEngine(), 10)
    assert "命中依據" not in text


class _Capture:
    def __init__(self):
        import logging

        from observability.logging_setup import JsonFormatter

        self.records, self.lines, fmt = [], [], JsonFormatter()

        class H(logging.Handler):
            def emit(h, record):
                self.records.append(record)
                self.lines.append(fmt.format(record))

        self.handler, self.logger = H(), logging.getLogger(R.SCORE_LOGGER)

    def __enter__(self):
        self.level = self.logger.level
        self.logger.setLevel("INFO")
        self.logger.addHandler(self.handler)
        return self

    def __exit__(self, *exc):
        self.logger.removeHandler(self.handler)
        self.logger.setLevel(self.level)


def test_each_query_logs_hash_codes_steps_and_scores_only():
    from observability.context import hash_text

    query = "星期三下午的統計 秘密字樣XYZ"
    plan = Plan(need="統計 秘密字樣XYZ", intents=["search"])
    diag = SearchDiag(total=3, after_hard=3, steps=[("hour_range", 4), ("weekday", 12)])
    engine = FakeEngine(_result(_scored_hits(), plan=plan, codes=["relaxed"], diag=diag))
    with _Capture() as cap:
        R._search(query, 10, "", engine)
    assert len(cap.records) == 1
    rec = cap.records[0]
    assert rec.query_hash == hash_text(query) and not hasattr(rec, "question_hash")
    assert rec.path == "cpu" and rec.reranked is True
    assert rec.codes == ["relaxed"] and rec.relaxed == ["hour_range", "weekday"]
    assert rec.threshold_version
    assert [h["course_id"] for h in rec.hits] == ["1151303001001", "1151703834001"]
    assert rec.hits[0]["dense_cos"] == 0.821 and rec.hits[0]["rerank_prob"] == 0.914
    for secret in ("統計", "秘密字樣", "XYZ", "星期三"):
        assert secret not in cap.lines[0], secret


if __name__ == "__main__":
    run(globals())
