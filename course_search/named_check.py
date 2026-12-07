"""Whether the planner's named_course is a course the student named.

e4b fills named_course from the sentence (course_search.planner_open); the rules and sanitize never
touch it. It also puts a subject plus 課 there: 早上8點的統計課 became named 統計課, so the premise
check said 統計課本學期沒有開 and the named lookup dropped the time condition (production 07145d0,
2026/12/07). In R-set plans it named 通識 (r166) the same way.

Decided (lead p8, 2026/12/07): a subject plus 課 (統計課, 經濟的課, 一門程式課, 心理學相關的課) and a
category word (通識, 選修) are need, not a named course. A quoted name, a catalogue name, or any other
name the planner gave stays named, so a course the term lacks still gets its premise correction
(民法債編總論(一) 這學期哪個老師開). 書法課 with 書法 in the catalogue names 書法.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from course_search.catalog import _TITLE, _teacher_list, clean_teachers
from course_search.planner import Plan

# kind and general-education words the rules read as conditions (course_search.slots)
CATEGORY = frozenset({"通識", "選修", "必修", "群修", "體育"} |
                     {f"{k}通識" for k in ("人文", "社會", "自然", "中文", "外文", "資訊", "書院", "跨領域")})
_GENERIC = re.compile(r"(?:一門|一堂|幾門|這門|那門|這堂|有沒有)?(?P<core>.+?)"
                      r"(?:相關的|有關的|方面的|類的|相關|的)?(?:課程|課)")
_QUOTED = re.compile(r"「([^」]+)」|『([^』]+)』|“([^”]+)”|\"([^\"]+)\"")
_PARENS_SPACE = re.compile(r"[（(].*?[)）]|\s")


def key(name: str) -> str:
    """The form names are compared in: numbering in brackets and spaces dropped (as pipeline._norm)."""
    return _PARENS_SPACE.sub("", name or "")


def is_category(word: str) -> bool:
    """A kind or general-education word (通識, 通識課, 體育課): a condition, not a subject."""
    k = key(word)
    m = _GENERIC.fullmatch(k)
    return k in CATEGORY or (m is not None and m.group("core") in CATEGORY)


def _quoted(name: str, query: str) -> bool:
    k = key(name)
    return any(k and k in key(next(g for g in m.groups() if g)) for m in _QUOTED.finditer(query or ""))


def vet_named(plan: Plan, query: str, names: set[str]) -> Plan:
    """plan with named_course cleared (or narrowed to the catalogue name) when it is a subject or a
    category, not a course. names: catalogue names and alias keys, already key()ed."""
    named = (plan.named_course or "").strip()
    k = key(named)
    if not k or k in names or _quoted(named, query):
        return plan
    if k in CATEGORY:
        return replace(plan, named_course=None)
    m = _GENERIC.fullmatch(k)
    if m is None:
        return plan
    core = m.group("core")
    if core in names:              # 書法課: the catalogue has 書法
        return replace(plan, named_course=core)
    if core in CATEGORY:           # 通識課, 體育課
        return replace(plan, named_course=None)
    return replace(plan, named_course=None, need=plan.need or core)


# ── a teacher name left with one character (P0 follow-up (4)) ─────────────────
@dataclass(frozen=True)
class TeacherGuess:
    """王老師, or e4b's 騰 for 周一騰老師 (f012): the title stripped leaves one character, which
    clean_teacher drops. chosen: the one teacher this term whose name contains it (searched as
    named); otherwise None and candidates lists who contains it (all of them, sorted)."""
    fragment: str
    candidates: list[str] = field(default_factory=list)
    chosen: str | None = None


def resolve_teacher(plan: Plan, teachers: set[str]) -> tuple[Plan, TeacherGuess | None]:
    """(plan, guess). A name clean_teachers keeps, or no named teacher, leaves the plan alone."""
    named = (plan.named_teacher or "").strip()
    if not named or clean_teachers(named):
        return plan, None
    frags = [f for f in (_TITLE.sub("", t).strip() for t in _teacher_list(named)) if f]
    if len(frags) != 1:            # nothing left at all, or several fragments: no guess
        return plan, None
    frag = frags[0]
    candidates = sorted(t for t in teachers if frag in t)
    if len(candidates) == 1:
        return replace(plan, named_teacher=candidates[0]), TeacherGuess(frag, candidates, candidates[0])
    return replace(plan, named_teacher=None), TeacherGuess(frag, candidates)
