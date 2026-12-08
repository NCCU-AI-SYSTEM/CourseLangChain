"""The catalogue record of one course and the teacher-name helpers the search uses.

From scheduling_test v5.0（2dd2834） src/v4/catalog.py. The SQLite catalogue builder
(load_catalog, review history, enrollment) is build-time code in CourseDataPrep prep.struct;
at runtime course_search.store builds these records from the course_struct schema.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from course_search.course import Course


def _norm_name(name: str) -> str:
    return re.sub(r"[（(].*?[)）]|\s", "", name or "")


@dataclass
class CatalogCourse:
    course: Course
    meta: dict
    cancelled: bool
    categories: set[str]
    dept_code: str
    topics: list[str]
    schedule_clean: str
    textbook_clean: str
    teaching: dict[str, int]
    grading: dict
    restrictions: list[str]
    family: tuple[str, str]
    past_ids: list[str] = field(default_factory=list)
    reviews: list[str] = field(default_factory=list)
    enrollment: dict = field(default_factory=dict)

    @property
    def course_id(self) -> str:
        return self.course.course_id


def _teacher_list(field: str | None) -> list[str]:
    return list(dict.fromkeys(t.strip() for t in re.split(r"[、,，/]", field or "") if t.strip()))


# 蔡明峰老師, 王教授: the planner keeps the title. Longest first so 助理教授 is not left as 助理.
_TITLE = re.compile(r"(?:副教授|助理教授|教授|老師|老师|助教|講師|博士|先生|小姐|女士)+$")


def clean_teacher(name: str) -> str:
    """Drop a trailing title; '' when only a surname is left (蔡老師), which names nobody for sure.
    Used by the search's teacher filter and by the premise check (pY 2026/12/06, r2 2026/12/07)."""
    s = _TITLE.sub("", (name or "").strip())
    return s if len(s) >= 2 else ""


def clean_teachers(named: str | None) -> str:
    """黃琴唐、王小明老師 -> 黃琴唐、王小明; names left empty by clean_teacher are dropped."""
    return "、".join(dict.fromkeys(t for t in (clean_teacher(x) for x in _teacher_list(named)) if t))


def teacher_names(field: str | None) -> set[str]:
    """李嘉綺、林昱錡 -> {李嘉綺, 林昱錡}: co-taught courses list every teacher in one field."""
    return set(_teacher_list(field))


def offering_teachers(named: str, teachers_of_course: list[str]) -> tuple[list[str], list[str]]:
    """(named teachers who teach the named course, those who do not), in the order the student
    named them. teachers_of_course holds the teacher field of every offering of that course.
    統計學黃琴唐跟徐漢陽選誰 names two teachers who teach no 統計學 (r193, 2026/11/30)."""
    names = _teacher_list(named)
    have = [n for n in names if any(n in (t or "") for t in teachers_of_course)]
    return have, [n for n in names if n not in have]


def teacher_match(named: str, course_teacher: str) -> bool:
    """黃琴唐、徐漢陽 names two teachers; a course matches when any of them appears in its teacher
    field. Substring, as before 2026/11/30, so one name still matches a co-taught course."""
    return any(n in (course_teacher or "") for n in teacher_names(named))
