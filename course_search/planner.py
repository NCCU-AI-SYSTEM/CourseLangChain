"""The search plan a student's sentence becomes, and the assessment rules merged into it.

From scheduling_test v5.0（2dd2834） src/v4/planner.py: Plan, ASPECTS and with_assessment.
The v4 all-in-one planner prompt is not ported; the v5 open-field planner
(course_search.planner_open) fills Plan, with rules for the closed fields (course_search.slots).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from course_search.assessment import CONDITION_ITEMS, parse_query as parse_assessment
from course_search.condition_result import ConditionResult
from course_search.condition_result import sanitize

ASPECTS = {"workload", "grading", "difficulty", "attendance", "group_work", "teaching", "usefulness", "popularity",
           "interaction"}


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
