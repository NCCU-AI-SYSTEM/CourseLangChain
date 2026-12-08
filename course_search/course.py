"""The Course record the search's catalogue is built from.

From scheduling_test v5.0（2dd2834） src/loader/courses.py, the dataclass only: the SQLite
loader is build-time code (CourseDataPrep prep.struct); at runtime course_search.store fills
these from the course_struct schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from course_search.time_parser import Session


@dataclass(slots=True)
class Course:
    course_id: str  # e.g. 1142000348021
    year: str
    semester: str
    sub_num: str
    name: str
    name_en: str
    teacher: str
    teacher_en: str
    kind: int  # 1 必修(體育課也是 1) 2 選修 3 群修 4 通識 0 跨領域通識;見 conditions.course_categories
    lmt_kind: str
    core: int
    lang: str
    point: float
    classroom: str
    classroom_id: str
    unit: str
    cross_listed: list[tuple[str, str, str]]  # (dp1, dp2, dp3)
    time_raw: str
    sessions: list[Session]
    info: str
    note: str
    syllabus: str
    objective: str
    schedule: str
    evaluation: str
    textbook: str
    teaching_approach: str
    ai_policy: str
    weekly_topics: list[str] = field(default_factory=list)
