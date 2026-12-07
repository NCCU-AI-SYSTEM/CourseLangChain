"""Reason codes for one search (P0-1): what kept the search from answering the sentence as asked.

Decided by code from the plan, the relaxation ladder and the premise check, never by the LLM, so
the Brain Agent can pick its reply by code instead of guessing from the hit list. Several codes
can hold at once; OK only when none does.

retrieve_tool writes them as one line, `檢索狀態：code, code`, between the planner line and the
numbered courses. The line does not start with a number, so parse_formatted_docs (the frontend's
courses event) skips it.
"""

from __future__ import annotations

import re

from course_search.planner import Plan

OK = "ok"
RELAXED = "relaxed"
NO_CANDIDATES = "no_candidates"
NAMED_TEACHER_MISSING = "named_teacher_missing"
NAMED_TEACHER_NOT_TEACHING = "named_teacher_not_teaching"
NAMED_COURSE_MISSING = "named_course_missing"
NAMED_COURSE_CANCELLED = "named_course_cancelled"
# 騰 / 王老師: the title stripped leaves one character (P0 follow-up (4)). guessed: one teacher this
# term contains it and is searched as named; unclear: several or none, so no teacher filter.
NAMED_TEACHER_GUESSED = "named_teacher_guessed"
NAMED_TEACHER_UNCLEAR = "named_teacher_unclear"
# no listed course has the topic words in its name or weekly topics, while the catalogue has some:
# the conditions left only courses off the topic (P0 follow-up (6))
TOPIC_UNMATCHED = "topic_unmatched"
OUT_OF_SCOPE = "out_of_scope"
VAGUE = "vague"
PLANNER_FAILED = "planner_failed"

ALL = (OK, RELAXED, NO_CANDIDATES, NAMED_TEACHER_MISSING, NAMED_TEACHER_NOT_TEACHING, NAMED_COURSE_MISSING,
       NAMED_COURSE_CANCELLED, NAMED_TEACHER_GUESSED, NAMED_TEACHER_UNCLEAR, TOPIC_UNMATCHED, OUT_OF_SCOPE, VAGUE,
       PLANNER_FAILED)

_OUT_OF_SCOPE_INTENTS = {"out_of_scope", "unsupported"}

PREFIX = "檢索狀態："
_LINE = re.compile(rf"^{PREFIX}([a-z_]+(?:, [a-z_]+)*)\s*$", re.M)


def is_vague(plan: Plan) -> bool:
    """Nothing to search by: no topic, no named course or teacher, no condition, no preference and no
    assessment item (推薦一門課, 有什麼好課). A broad sentence with any of these is not vague."""
    return not (plan.need or plan.named_course or plan.named_teacher or plan.cond.has_any_condition()
                or plan.prefs or plan.assess_must or plan.assess_not)


# kind and GE words show up in questions about rules too (外系選修算不算進畢業學分, r123), so they
# alone do not make a sentence searchable
_NOT_SEARCHABLE_DIMS = {"kind", "kind_ge", "lmt_kind"}


def is_searchable(plan: Plan) -> bool:
    """Something to search by besides kind / GE words: a topic, a named course, another condition or
    an assessment item. The planner tagging out_of_scope does not block such a sentence (P0 follow-up
    (2): f223 2 學分的選修 was refused)."""
    conds = [d for side in (plan.cond.must, plan.cond.must_not) for d, v in side.items()
             if d not in _NOT_SEARCHABLE_DIMS and v not in (None, [])]
    return bool(plan.need or plan.named_course or conds or plan.assess_must or plan.assess_not)


def reason_codes(plan: Plan, n_hits: int, relaxed: list[str], premise: list[str],
                 planner_error: str = "", topic_unmatched: bool = False) -> list[str]:
    """premise: codes from the premise check (and the teacher-name guess), in its order. They come
    first: a wrong premise is what the reply has to open with."""
    codes = list(premise)
    if n_hits == 0:
        codes.append(NO_CANDIDATES)
    if relaxed:
        codes.append(RELAXED)
    if topic_unmatched and n_hits:
        codes.append(TOPIC_UNMATCHED)
    if planner_error:
        codes.append(PLANNER_FAILED)
    elif _OUT_OF_SCOPE_INTENTS & set(plan.intents) and not is_searchable(plan):
        codes.append(OUT_OF_SCOPE)
    elif is_vague(plan):
        codes.append(VAGUE)
    return codes or [OK]


def status_line(codes: list[str]) -> str:
    return PREFIX + ", ".join(codes)


def parse_status(text: str) -> list[str]:
    """The codes in a retrieve_tool output; [] when it has no status line."""
    m = _LINE.search(text or "")
    return m.group(1).split(", ") if m else []
