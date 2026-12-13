"""像人在工作的進度句:模板把工具參數與規劃器欄位翻成一句話,不呼叫 LLM。

跑:`uv run python -m tests.test_progress_phrases`(在 CourseLangChain/ 下)
"""
from __future__ import annotations

import re

from agents import progress_phrases as say
from course_search.condition_result import ConditionResult
from course_search.planner import Plan
from tests._runner import run
from tools.retrieve import _dim_want

# 不能出現在學生畫面上的東西:工具名、英文詞、13 碼課號
LEAK = re.compile(r"[A-Za-z_]{3,}|\d{9,}")


def _ok(line: str) -> None:
    assert line and not LEAK.search(line), line
    assert line.endswith("…"), line


def test_plan_sentence_topic_and_conditions():
    plan = Plan(need="機器學習", cond=ConditionResult(must={"weekday": [3], "course_lang": ["英語"]}))
    line = say.plan_sentence(plan, _dim_want)
    _ok(line)
    assert "機器學習" in line and "星期三" in line and "英語授課" in line
    assert line.index("星期三") < line.index("英語授課")   # time first, as students say it


def test_plan_sentence_named_course_and_teacher():
    line = say.plan_sentence(Plan(named_course="統計學", named_teacher="黃琴唐"), _dim_want)
    _ok(line)
    assert "「統計學」（黃琴唐老師）" in line
    line = say.plan_sentence(Plan(named_teacher="王小明"), _dim_want)
    assert "王小明老師" in line
    _ok(line)


def test_plan_sentence_conditions_only_and_nothing():
    _ok(say.plan_sentence(Plan(cond=ConditionResult(must={"weekday": [5]})), _dim_want))
    assert say.plan_sentence(Plan(), _dim_want) == "正在依你的條件找課…"
    assert say.plan_sentence(None, _dim_want) == "正在依你的條件找課…"


def test_wordings_rotate():
    a = {say.retrieve_start(i) for i in range(3)}
    assert len(a) == 3
    args = {"course_ids": "1,2,3", "min_credits": 15, "max_credits": 18, "avoid_weekdays": "五"}
    lines = {say.schedule(args, i) for i in range(3)}
    assert len(lines) == 3
    for line in lines:
        _ok(line)
        assert "3 門候選課" in line and "15–18 學分" in line and "避開星期五" in line


def test_course_info_uses_known_names_and_fields():
    names = {"1151703001001": "統計學", "1151703002001": "會計學"}
    one = say.course_info({"course_ids": "1151703001001", "fields": "grading,weekly"}, names, 0)
    _ok(one)
    assert "「統計學」" in one and "評分方式、每週主題" in one
    many = say.course_info({"course_ids": "1151703001001,1151703002001,1151703003001"}, names, 0)
    _ok(many)
    assert "「統計學」、「會計學」等 3 門課" in many and "細節" in many
    unknown = say.course_info({"course_ids": "1151703009001"}, {}, 1)
    _ok(unknown)
    assert "這門課" in unknown


def test_my_schedule_preference_profile():
    names = {"1151703001001": "統計學"}
    _ok(add := say.my_schedule({"action": "add", "course_id": "1151703001001"}, names, 0))
    assert "「統計學」" in add
    _ok(say.my_schedule({"action": "remove", "course_id": "x"}, names, 0))
    _ok(say.my_schedule({}, names, 0))
    _ok(rank := say.preference({"course_name": "羽球", "teacher": "李大華", "rank": 3}, 0))
    assert "第 3 志願" in rank and "「羽球」（李大華老師）" in rank
    _ok(say.preference({"course_name": "羽球"}, 1))
    _ok(say.profile(0))


def test_bad_arguments_do_not_raise():
    _ok(say.schedule({"min_credits": "很多"}, 0))
    _ok(say.preference({"rank": "第三"}, 0))
    _ok(say.course_info({}, {}, 0))


if __name__ == "__main__":
    run(globals())
