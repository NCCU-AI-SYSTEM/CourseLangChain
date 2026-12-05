"""The search plan a student's sentence becomes, and the assessment rules merged into it.

From scheduling_test v5.0（2dd2834） src/v4/planner.py: Plan, ASPECTS and with_assessment.
The v4 all-in-one planner prompt is not ported; the v5 open-field planner
(course_search.planner_open) fills Plan, with rules for the closed fields (course_search.slots).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from course_search.assessment import CONDITION_ITEMS, parse_query as parse_assessment
from course_search.condition_result import ConditionResult
from course_search.condition_result import sanitize

ASPECTS = {"workload", "grading", "difficulty", "attendance", "group_work", "teaching", "usefulness", "popularity",
           "interaction"}

# A planner preference is kept only when the sentence has a word for its aspect. interaction came
# first (2026/11/30: 週三下午的英文授課通識 read as interaction low); on the R-set e4b also added
# workload to 不要早八 / 連三節, teaching to 英文授課, group_work to 上台報告 and grading to
# 期末不用考試 (2026/12/04). Only the aspect is checked; the planner still picks low or high.
PREF_EVIDENCE = {
    "workload": r"涼|輕鬆|水課|營養|loading|作業|功課|報告|心得|閱讀|文獻|負擔|累|課外時間|塞學分|聽聽就好|不用碰|寫作|佛",
    "grading": r"甜|給分|分數|拿\s*A|A\+|A-|A\s*以上|GPA|平均|好過|給過|歐趴|pass|當人|被當|當掉|大刀|"
               r"電(?![影腦子視機])|調分|佛|成績|評分|紮實|雷|B\+|嚴格",
    "difficulty": r"難|硬|簡單|入門|零基礎|沒碰過|沒學過|聽不懂|魔王|挑戰|基礎|底子|好懂|跟得上|推公式|文組|紮實",
    "attendance": r"點名|出席|遲到|缺課|翹課|線上|實體|點人",
    "group_work": r"分組|組員|小組|團體|團隊",
    "teaching": r"講課|講解|教學|教法|上課方式|板書|PPT|投影片|離題|無聊|有趣|業師|助教|代課|外籍|清楚|人好|"
                r"回答問題|office hour",
    "usefulness": r"實用|有用|用得到|學到|學得到|收穫|幫助|工作|實習|就業|職場|推甄|研究所|技能",
    "popularity": r"熱門|冷門|搶|爆滿|好選|好上|選上|難選|名額|一階|二階|排序|排第|初選|擠|志願",
    "interaction": r"討論|互動|講授|一直講|單向",
}
assert set(PREF_EVIDENCE) == ASPECTS
_PREF_RE = {k: re.compile(v, re.I) for k, v in PREF_EVIDENCE.items()}


def grounded_prefs(prefs: list[dict], query: str) -> list[dict]:
    """Drop a preference whose aspect has no evidence word in the query."""
    q = query or ""
    return [p for p in prefs if (r := _PREF_RE.get(p.get("aspect"))) is not None and r.search(q)]


def _assessment(clauses) -> tuple[str, ...]:
    """Assessment items from a must / must_not object; sanitize() drops this key, so read it first."""
    raw = clauses.get("assessment") if isinstance(clauses, dict) else None
    vals = raw if isinstance(raw, list) else [raw] if raw else []
    return tuple(dict.fromkeys(str(v).strip() for v in vals if str(v).strip() in CONDITION_ITEMS))


@dataclass
class Plan:
    need: str = ""
    named_course: str | None = None
    named_teacher: str | None = None
    cond: ConditionResult = field(default_factory=ConditionResult)
    prefs: list[dict] = field(default_factory=list)
    intents: list[str] = field(default_factory=list)
    assess_must: tuple[str, ...] = ()
    assess_not: tuple[str, ...] = ()
    seconds: float = 0.0
    ok: bool = True

    @classmethod
    def from_dict(cls, d: dict, seconds: float = 0.0, ok: bool = True) -> "Plan":
        prefs = [p for p in d.get("prefs") or [] if isinstance(p, dict) and p.get("aspect") in ASPECTS
                 and p.get("want") in ("low", "high")]
        return cls(need=(d.get("need") or "").strip(), named_course=d.get("named_course") or None,
                   named_teacher=d.get("named_teacher") or None,
                   cond=ConditionResult(must=sanitize(d.get("must")), must_not=sanitize(d.get("must_not")),
                                        should=sanitize(d.get("should"))),
                   prefs=prefs, intents=[i for i in d.get("intents") or [] if isinstance(i, str)],
                   assess_must=_assessment(d.get("must")), assess_not=_assessment(d.get("must_not")),
                   seconds=seconds, ok=ok)


def with_assessment(p: Plan, query: str) -> Plan:
    """Assessment conditions come from rules on the raw query, merged with any the LLM gave."""
    must, must_not = parse_assessment(query)
    return replace(p, assess_must=tuple(dict.fromkeys(p.assess_must + must)),
                   assess_not=tuple(dict.fromkeys(p.assess_not + must_not)))
