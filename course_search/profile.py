"""Student profile for course search: major, year, courses passed and in progress.

From scheduling_test v5.0（2dd2834） src/v4/profile.py. The raw 全人 reader (load_profile) is
not ported: CourseLangChain never keeps the raw transcript (tools/session_profile.py), so
from_session_profile builds this from the de-identified profile instead.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

_YEAR = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7}


@dataclass
class StudentProfile:
    major: str = ""                # e.g. 資訊科學系
    dept_abbr: str = ""            # e.g. 資科
    double_major: str = ""
    degree: str = "學士"
    year: int = 0
    taken: set[str] = field(default_factory=set)        # passed subNum (9 digits)
    taken_names: set[str] = field(default_factory=set)
    current: set[str] = field(default_factory=set)      # subNum enrolled this semester
    current_names: set[str] = field(default_factory=set)
    current_semester: str = ""
    other_majors: tuple[str, ...] = ()                   # double major / minor names (may carry a code)
    statuses: frozenset = frozenset()                    # 僑生 / 外籍生 / 陸生 / 交換生 from 身分別
    english_exempt: bool = False                         # 大英免修


def _n(s: str) -> str:
    return re.sub(r"\s", "", unicodedata.normalize("NFKC", s or ""))


def parse_statuses(student_identity: str) -> frozenset:
    """全人 身分別 text -> the statuses course notes restrict on. 港澳 counts as 僑生 (notes say 僑生（含港澳生）)."""
    s = _n(student_identity)
    out = set()
    if "僑" in s or "港澳" in s:
        out.add("僑生")
    if "外籍" in s or "外國" in s:
        out.add("外籍生")
    if "陸" in s:
        out.add("陸生")
    if "交換" in s:
        out.add("交換生")
    return frozenset(out)


def parse_exempt(text: str) -> bool:
    """大英免修 field: 免修 -> True; 未免修 / 不免修 / 否 / empty -> False."""
    s = _n(text)
    return "免" in s and not re.search(r"[未不非無否]", s)


def _grade_token(token: str) -> tuple[str, str, int]:
    """'資訊三' -> ('資訊', '學士', 3); '資科碩一' -> ('資科', '碩士', 1)."""
    m = re.match(r"(.+?)(碩|博)?([一二三四五六七])$", token or "")
    if not m:
        return token, "學士", 0
    degree = {"碩": "碩士", "博": "博士"}.get(m.group(2) or "", "學士")
    return m.group(1), degree, _YEAR[m.group(3)]


def from_session_profile(p: dict) -> StudentProfile:
    """CourseLangChain's de-identified profile (tools/transcript_parser.parse_transcript) ->
    StudentProfile. It carries the same two 全人 fields load_profile read (registerMajor,
    departmentProgramGrade) and the passed / in-progress course codes; double major, minor,
    身分別 and 大英免修 are not parsed there yet, so they stay empty here."""
    abbr, degree, year = _grade_token(p.get("grade_label", ""))
    return StudentProfile(
        major=p.get("department", ""), dept_abbr=abbr, degree=degree, year=year,
        taken={c["code"] for c in p.get("completed_courses") or [] if c.get("code")},
        taken_names={c["name"] for c in p.get("completed_courses") or [] if c.get("name")},
        current={c["code"] for c in p.get("in_progress_courses") or [] if c.get("code")},
        current_names={c["name"] for c in p.get("in_progress_courses") or [] if c.get("name")})
