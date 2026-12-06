"""SEARCH_BACKEND=v4 retrieve_tool: output format, notices, notes, the session profile.

    uv run python -m tests.test_cs_retrieve

The line format must stay parse_formatted_docs-compatible, so the frontend's courses event and
the "加入課表" buttons work unchanged; notices and notes are lines the parser skips.
"""
from types import SimpleNamespace

import tools.retrieve as R
from course_search.access import Flag
from course_search.condition_result import ConditionResult
from course_search.pipeline import Hit
from course_search.planner import Plan
from course_search.profile import from_session_profile
from tests._runner import run


def _course(cid, name, time_raw, teacher, point):
    return SimpleNamespace(course_id=cid, course=SimpleNamespace(name=name, time_raw=time_raw, teacher=teacher,
                                                                  point=point))


COURSES = {c.course_id: c for c in [
    _course("1151303001001", "統計學（一）", "三234", "王小明", 3.0),
    _course("1151703834001", "自然語言處理", "四D56", "李大華", 3.0),
    _course("1151000123001", "大學英文", "", "", 0.0),
]}


class FakeEngine:
    runtime = SimpleNamespace(device="cpu")

    def __init__(self, result=None, aspects=None):
        self.result, self.calls, self.aspects = result, [], aspects or {}

    def course(self, cid):
        return COURSES.get(cid)

    def query(self, text, top_k, profile, planned=None):
        self.calls.append((text, top_k, profile))
        return self.result


def _result(hits, notice="", plan=None, planner_error=""):
    return SimpleNamespace(hits=hits, notice=notice, plan=plan or Plan(), planner_error=planner_error)


def test_lines_parse_back_and_notes_are_skipped():
    plan = Plan(need="統計", prefs=[{"aspect": "grading", "want": "high"}], intents=["search"],
                cond=ConditionResult(must={"weekday": [3]}))
    hits = [Hit("1151303001001", 1.0, matched=["must:weekday", "not:hour_range"], pref=0.5, flags=[Flag("warn", "dept_only", "限本系")]),
            Hit("1151703834001", 0.9, flags=[Flag("info", "assessment_unknown", "大綱未註明評分方式，無法確認是否符合")])]
    engine = FakeEngine(aspects={"1151303001001": {"grading": 4.0}})
    lines = R.format_v4(_result(hits, plan=plan), engine, 10).split("\n")
    assert lines[0] == "規劃器解讀：主題=統計｜偏好=給分高｜意圖=search"
    assert lines[1] == "1. 統計學（一）｜course_id: 1151303001001｜時間: 三234｜老師: 王小明｜學分: 3"
    assert lines[2] == "  限本系（加簽可解）；符合：星期、避開時段；偏好依據：給分 4/5（加分 +0.50）"
    assert lines[4] == "  大綱未註明評分方式：無法確認是否符合；偏好依據：沒有這些面向的資料"
    parsed = R.parse_formatted_docs("\n".join(lines))
    assert [c["course_id"] for c in parsed] == ["1151303001001", "1151703834001"]
    assert parsed[0] == {"course_id": "1151303001001", "name": "統計學（一）", "time": "三234",
                         "teacher": "王小明", "credits": "3"}


def test_flag_detail_does_not_repeat_its_label():
    h = Hit("1151303001001", 1.0, flags=[Flag("warn", "assigned", "必修灌檔：先分發給經濟系，其他學生需自行選課")])
    assert R._hit_notes(h) == ["必修灌檔，非你的班（自選名額少）：先分發給經濟系，其他學生需自行選課"]


def test_plan_line_carries_names_relaxation_and_the_missing_teacher():
    notice = "黃琴唐、徐漢陽 這學期沒開統計學"
    plan = Plan(named_course="統計學", named_teacher="黃琴唐、徐漢陽", intents=["lookup", "compare"])
    hits = [Hit("1151303001001", 1.0, matched=["must:weekday", "must:hour_range"], relaxed=["point", "hour_range"],
                flags=[Flag("info", "named_teacher_missing", notice)])]
    lines = R.format_v4(_result(hits, notice, plan), FakeEngine(), 10).split("\n")
    assert lines[0] == ("規劃器解讀：指名課程=統計學｜指名老師=黃琴唐、徐漢陽｜意圖=lookup、compare"
                        "｜放寬=學分、時段（符合全部條件的課不夠）｜指名查不到=黃琴唐、徐漢陽 這學期沒開統計學")
    assert lines[1].startswith("1. 統計學（一）")
    assert lines[2] == "  符合：星期、時段；未符合（已放寬）：學分"
    assert len(lines) == 3 + R._TIME_LEGEND.count("\n")


def test_no_hits_planner_failure_and_missing_time():
    assert R.format_v4(_result([]), FakeEngine(), 10) == "規劃器解讀：無特定條件\n找不到符合條件的課程。"
    text = R.format_v4(_result([Hit("1151000123001", 1.0)], planner_error="HTTP 500"), FakeEngine(), 10)
    lines = text.split("\n")
    assert lines[0] == "規劃器解讀：規劃器沒有回應，只用原句與規則搜尋"
    assert lines[1].startswith("1. 大學英文｜course_id: 1151000123001｜時間: 未定｜老師: N/A｜學分: 0")


def test_tool_passes_the_sentence_and_the_session_profile():
    from tools import session_profile

    engine = FakeEngine(_result([Hit("1151303001001", 1.0)]))
    R._engine = engine
    profile = {"department": "資訊科學系", "grade_label": "資訊三", "completed_courses": [], "in_progress_courses": []}
    session_profile._STORE["s1"] = profile
    try:
        out = R._retrieve_tool_v4.invoke({"query": "週三下午的統計學", "top_k": 5},
                                         config={"configurable": {"thread_id": "s1"}})
        assert out.split("\n")[1].startswith("1. 統計學（一）")
        assert engine.calls == [("週三下午的統計學", 5, profile)]
        R._retrieve_tool_v4.invoke({"query": "統計學"}, config={"configurable": {"thread_id": "other"}})
        assert engine.calls[-1] == ("統計學", 10, None)                # no transcript: no identity filter
    finally:
        R._engine = None
        session_profile._STORE.pop("s1", None)


def test_tool_errors_are_reported_not_raised():
    """A fixed message for the agent; the exception (db down) goes to the log only."""
    class Broken(FakeEngine):
        def query(self, *a, **k):
            raise RuntimeError("db down")

    R._engine = Broken()
    try:
        assert R._retrieve_tool_v4.invoke({"query": "統計學"}) == R.UNAVAILABLE
    finally:
        R._engine = None


def test_session_profile_becomes_a_student_profile():
    p = from_session_profile({"department": "資訊科學系", "grade_label": "資科碩一",
                              "completed_courses": [{"code": "703001001", "name": "計算機概論"}, {"code": "", "name": "x"}],
                              "in_progress_courses": [{"code": "703002001", "name": "資料結構"}]})
    assert (p.major, p.dept_abbr, p.degree, p.year) == ("資訊科學系", "資科", "碩士", 1)
    assert p.taken == {"703001001"} and p.current == {"703002001"} and "計算機概論" in p.taken_names
    assert p.statuses == frozenset() and p.other_majors == ()      # not parsed by transcript_parser yet


if __name__ == "__main__":
    run(globals())
