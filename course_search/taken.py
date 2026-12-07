"""Which courses the student has already taken: one rule for every place that removes them.

Used by v4 retrieve (course_search.eligibility, already_taken), legacy retrieve and schedule_tool
(tools/session_profile.TakenCourses). Kept free of other imports so tools/ can load it cheaply.

A course counts as taken when its 9-digit subject code (the last 9 of the 13-digit course_id, equal
to subNum in 115-1 data, 3660/3660 rows) is among the student's codes, or its name equals one of
theirs after NFKC and removing whitespace. The name rule catches the same course opened by another
unit under another code (機器學習概論 is 703901001, 753934001 and 971879001 in 115-1).
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection

# Subject codes that are never treated as taken, passed or enrolled.
# 002009001 = 體育[男女合班]—適應體育, the PE class for students with special physical conditions.
# It keeps the same code and name every semester (111-2 to 114-2 in the crawl) and PE takes four
# semesters, so the code and name rule would hide it after the first one (p16 review MEDIUM-1).
# The user decided (2026/12/07) to let only this one through; other PE courses taken before stay
# excluded until someone confirms NCCU's rule on repeating the same PE item.
REPEATABLE_SUBJECT_CODES = frozenset({"002009001"})

_SPACE = re.compile(r"\s+")


def norm_name(name: str | None) -> str:
    """Course names compare after NFKC (（一） = (一)) with all whitespace removed."""
    return _SPACE.sub("", unicodedata.normalize("NFKC", name or ""))


def is_taken(subject_code: str | None, name: str | None,
             codes: Collection[str], names: Collection[str]) -> bool:
    """subject_code: the candidate's 9-digit code. codes: the student's 9-digit codes.
    names: the student's course names, already passed through norm_name."""
    code = (subject_code or "").strip()
    if code in REPEATABLE_SUBJECT_CODES:
        return False
    if code and code in codes:
        return True
    n = norm_name(name)
    return bool(n) and n in names
