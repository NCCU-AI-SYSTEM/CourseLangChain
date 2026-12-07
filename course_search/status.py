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
from dataclasses import replace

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

ALL = (OK, RELAXED, NO_CANDIDATES, NAMED_TEACHER_MISSING, NAMED_TEACHER_NOT_TEACHING, NAMED_COURSE_MISSING,
       NAMED_COURSE_CANCELLED, NAMED_TEACHER_GUESSED, NAMED_TEACHER_UNCLEAR, TOPIC_UNMATCHED, OUT_OF_SCOPE, VAGUE)

_OUT_OF_SCOPE_INTENTS = {"out_of_scope", "unsupported"}

PREFIX = "檢索狀態："
_LINE = re.compile(rf"^{PREFIX}([a-z_]+(?:, [a-z_]+)*)\s*$", re.M)


def is_vague(plan: Plan) -> bool:
    """Nothing to search by: no topic, no named course or teacher, no condition, no preference and no
    assessment item (推薦一門課, 有什麼好課). A broad sentence with any of these is not vague."""
    return not (plan.need or plan.named_course or plan.named_teacher or plan.cond.has_any_condition()
                or plan.prefs or plan.assess_must or plan.assess_not)


def nothing_but_the_teacher(plan: Plan) -> bool:
    """The sentence has nothing to search by apart from a teacher. When that teacher does not exist
    (named_teacher_unclear with no one of that surname, or named_teacher_missing) nothing is searched:
    the list would be of arbitrary courses."""
    return is_vague(replace(plan, named_teacher=None))


# A question about a rule or a procedure keeps out_of_scope whatever it mentions: 早八的課可以停修嗎
# has a time, 3學分的課要繳多少學分費 a credit count (p16 review of #32, MEDIUM-1).
_PROCEDURE = re.compile(r"加退選|加選|退選|選課|停修|抵免|加簽|重修|學分費|繳|畢業|門檻|算不算|認列|申請|"
                        r"獎學金|教務處|雙主修|輔系|抽籤|請假|課表在哪|幾學分")
# Asking for courses: 有什麼課, 推薦, 找…課, 想修, or a noun phrase ending in a course or kind word
# (2 學分的選修, f223). A condition word alone (星期一早上, 英文授課, 2學分) is not enough.
_SEEK = re.compile(r"有(?:什麼|哪些|沒有|啥)[^，,。？?！!]{0,8}(?:課|通識|選修|必修|群修|體育)|推薦|"
                   r"找[^，,。？?！!]{0,10}課|想(?:修|上|找)|"
                   r"(?:課程?|通識|選修|必修|群修|體育課?)$")
_TAIL = re.compile(r"[\s，,。.？?！!～~]+$")
# A course's books are a question about that course (要買課本嗎, r209 in the p15 planner comparison),
# unless the sentence asks for courses (有用到 Campbell 課本的生物課): then it is a search like any other.
_MATERIALS = re.compile(r"課本|教科書|用書")


def is_searchable(plan: Plan, query: str = "") -> bool:
    """The planner tagged out_of_scope; is there a course search in the sentence anyway (P0
    follow-up (2): f223 2 學分的選修 was refused)? A topic or a named course is one, a sentence that
    asks for courses is one; a rule or procedure question never is."""
    if _PROCEDURE.search(query or ""):
        return False
    seeks = bool(_SEEK.search(_TAIL.sub("", query or "")))
    if _MATERIALS.search(query or "") and not seeks:
        return False
    return bool(plan.need or plan.named_course) or seeks


def reason_codes(plan: Plan, n_hits: int, relaxed: list[str], premise: list[str],
                 topic_unmatched: bool = False, query: str = "") -> list[str]:
    """premise: codes from the premise check (and the teacher-name guess), in its order. They come
    first: a wrong premise is what the reply has to open with."""
    codes = list(premise)
    if n_hits == 0:
        codes.append(NO_CANDIDATES)
    if relaxed:
        codes.append(RELAXED)
    if topic_unmatched and n_hits:
        codes.append(TOPIC_UNMATCHED)
    if _OUT_OF_SCOPE_INTENTS & set(plan.intents) and not is_searchable(plan, query):
        codes.append(OUT_OF_SCOPE)
    elif is_vague(plan) and NAMED_TEACHER_UNCLEAR not in premise:   # the student did name a teacher
        codes.append(VAGUE)
    return codes or [OK]


def status_line(codes: list[str]) -> str:
    return PREFIX + ", ".join(codes)


def parse_status(text: str) -> list[str]:
    """The codes in a retrieve_tool output; [] when it has no status line."""
    m = _LINE.search(text or "")
    return m.group(1).split(", ") if m else []
