"""像人在工作的進度句:模板把工具參數與規劃器欄位翻成一句話,不呼叫 LLM。

跑:`uv run python -m tests.test_progress_phrases`(在 CourseLangChain/ 下)
條件由規則(course_search.slots.extract)從句子抽出,和正式流程一樣,才抓得到 slot 與 weekday 重複這類問題。
"""
from __future__ import annotations

import re

from agents import progress_phrases as say
from course_search.condition_result import ConditionResult
from course_search.planner import Plan, with_assessment
from course_search.slots import extract
from tests._runner import run
from tools.retrieve import _dim_want

# 不能出現在學生畫面上的東西:工具名、英文詞、13 碼課號
LEAK = re.compile(r"[A-Za-z_]{3,}|\d{9,}")
# 讀不通的串接
CLUMSY = ("的課的", "的的", "的和", "老師老師", "開的課的", "星期星期", "  ")


def _ok(line: str) -> str:
    assert line and not LEAK.search(line), line
    assert line.endswith("…"), line
    assert not any(x in line for x in CLUMSY), line
    assert not re.search(r"避開 \D|避開\d", line), line   # 避開星期五, 避開 8–9 點
    days = re.findall(r"星期[一二三四五六日、]+", line)
    assert len(days) == len(set(days)), line   # the same weekday is not said twice
    return line


def _plan(query: str, need: str = "", teacher: str | None = None, unit: list[str] | None = None) -> Plan:
    r = extract(query)
    must = dict(r.must) | ({"unit": unit} if unit else {})
    return with_assessment(Plan(need=need, named_teacher=teacher, cond=ConditionResult(must=must, must_not=dict(r.must_not))),
                           query)


QUERIES = ["週三下午英文授課的機器學習", "不要早八的通識", "星期五以外的課", "星期五沒課，想找 3 學分的人文通識", "不要期中考的統計",
           "禮拜一或禮拜二晚上", "星期三 13-15 點有空的課", "英文授課 2 學分 星期四上午 社會通識 不要期末考",
           "週三下午有空", "自然通識不要星期五", "星期一到星期五早上"]


def test_plan_sentences_from_rule_conditions_read_well():
    for q in QUERIES:
        for need in ("", "機器學習"):
            for teacher in (None, "王小明", "王小明老師"):
                _ok(say.plan_sentence(_plan(q, need, teacher), _dim_want))


def test_weekday_bound_time_is_said_once():
    line = _ok(say.plan_sentence(_plan("週三下午英文授課的機器學習", "機器學習"), _dim_want))
    assert line.count("星期三") == 1 and ("英語授課" in line or "英文授課" in line)
    assert "機器學習" in line


def test_department_and_teacher_titles():
    line = _ok(say.plan_sentence(_plan("法律系開的民法", "民法", unit=["法律"]), _dim_want))
    assert "法律系開的民法" in line
    assert "資訊科學系開的" in say.plan_sentence(_plan("", "資料庫", unit=["資訊科學系"]), _dim_want)
    assert "王小明老師開的" in _ok(say.plan_sentence(_plan("", "統計", "王小明教授"), _dim_want))
    assert "王小明老師、李大華老師" in _ok(say.plan_sentence(Plan(named_teacher="王小明、李大華老師"), _dim_want))


def test_named_course_and_nothing():
    line = _ok(say.plan_sentence(Plan(named_course="統計學", named_teacher="黃琴唐"), _dim_want))
    assert "「統計學」（黃琴唐老師）" in line
    assert say.plan_sentence(Plan(), _dim_want) == "正在依你的條件找課…"
    assert say.plan_sentence(None, _dim_want) == "正在依你的條件找課…"
    assert "「" not in say.plan_sentence(Plan(named_course="1151703001001"), _dim_want)   # an id is not a name


def test_rules_line_before_the_planner():
    """The planner takes seconds: the first line already says what the rules read (no LLM)."""
    line = _ok(say.retrieve_start(0, "週三下午英文授課的機器學習", _dim_want))
    assert line.startswith("先抓到你要星期三 13–18 點、") and line.count("星期三") == 1
    for i in range(3):
        _ok(say.retrieve_start(i, "不要早八、不要期中考的通識", _dim_want))
    assert say.retrieve_start(0, "推薦好課", _dim_want) == say.READING[0]          # nothing read: general line
    assert _ok(say.retrieve_start(0, "要有小考的課", _dim_want)) == "先抓到你要有小考的課，正在讀懂其他需求…"
    assert "你不要期中考的課" in _ok(say.retrieve_start(0, "不要期中考的統計", _dim_want))
    assert "這個條件" in _ok(say.retrieve_start(1, "要有小考的課", _dim_want))
    assert "這些條件" in _ok(say.retrieve_start(1, "週三下午英文授課", _dim_want))
    assert say.retrieve_start(1, "", _dim_want) == say.READING[1]
    assert say.retrieve_start(2, "週三下午", None) == say.READING[2]


def test_wordings_rotate():
    assert len({say.retrieve_start(i) for i in range(3)}) == 3
    args = {"course_ids": "1,2,3", "min_credits": 15, "max_credits": 18, "avoid_weekdays": "週五"}
    lines = {_ok(say.schedule(args, i)) for i in range(3)}
    assert len(lines) == 3
    assert all(" 3 門候選課" in x and "15–18 學分" in x and "避開星期五" in x for x in lines)


def test_schedule_arguments_are_cleaned():
    assert "避開星期一、五" in _ok(say.schedule({"avoid_weekdays": "Fri, 星期一, 5"}, 0))
    assert "避開" not in _ok(say.schedule({"avoid_weekdays": "Fri"}, 0))
    assert "剛好 15 學分" in _ok(say.schedule({"min_credits": 15, "max_credits": 15}, 0))
    _ok(say.schedule({"min_credits": "很多", "max_credits": float("inf")}, 0))


def test_course_info_names():
    names = {"1151703001001": "統計學", "1151703002001": "會計學", "1151703003001": "統計學"}
    one = _ok(say.course_info({"course_ids": "1151703001001", "fields": "grading,weekly"}, names, 0))
    assert "「統計學」" in one and "評分方式、每週主題" in one
    two = _ok(say.course_info({"course_ids": "1151703001001;1151703002001"}, names, 0))
    assert "「統計學」、「會計學」" in two and "等" not in two
    same = _ok(say.course_info({"course_ids": "1151703001001,1151703003001"}, names, 0))
    assert "等 2 門課" in same                                  # two classes of one course: not 「統計學」 alone
    half = _ok(say.course_info({"course_ids": "1151703001001,1151703009001"}, names, 0))
    assert "等 2 門課" in half
    many = _ok(say.course_info({"course_ids": ",".join(f"11517030{i:02d}001" for i in range(15))}, {}, 0))
    assert " 10 門課" in many                                     # the tool reads at most 10
    assert "這門課" in _ok(say.course_info({"course_ids": "1151703009001"}, {}, 1))


def test_my_schedule_preference_profile():
    names = {"1151703001001": "統計學"}
    assert "「統計學」" in _ok(say.my_schedule({"action": "add", "course_id": "1151703001001"}, names, 0))
    _ok(say.my_schedule({"action": "remove", "course_id": "x"}, names, 0))
    _ok(say.my_schedule({}, names, 0))
    rank = _ok(say.preference({"course_name": "羽球", "teacher": "李大華老師", "rank": 3}, names, 0))
    assert "第 3 志願" in rank and "「羽球」（李大華老師）" in rank
    assert "「統計學」" in _ok(say.preference({"course_name": "1151703001001", "course_id": "1151703001001"}, names, 1))
    assert "第" not in _ok(say.preference({"course_name": "羽球", "rank": float("inf")}, names, 0)).replace("第幾", "")
    _ok(say.preference({"rank": "第三"}, {}, 0))
    _ok(say.profile(0))


if __name__ == "__main__":
    run(globals())
