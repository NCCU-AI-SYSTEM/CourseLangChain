"""Premise check (P0-2): is the named teacher / course offered this semester, and what is offered instead.

A wrong premise (黃琴唐的統計學 when 黃琴唐 does not teach 統計學) needs a correction from facts, not a
search result: the teacher's own courses this term and who teaches the course. Both come from
course_struct.course, the release's semester only, with fixed parameterised SQL on a read-only connection.
course_struct.course also holds cancelled courses, which the catalogue in memory leaves out, so only SQL can
tell 本學期停開 from 本學期沒開. When the database does not answer, the catalogue in memory answers
instead (no cancelled courses); the check never stops a search.

Matching follows the search (course_search.pipeline): a course matches when its name without
brackets and spaces contains one of the named forms (the name plus alias expansions) and, if the
named course has a number like (二), the same number; a teacher matches by substring of
teacher_raw, which is what the catalogue's Course.teacher holds.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field

from course_search import SCHEMA
from course_search.catalog import _teacher_list, clean_teacher, offering_teachers
from course_search.status import (
    NAMED_COURSE_CANCELLED,
    NAMED_COURSE_MISSING,
    NAMED_TEACHER_MISSING,
    NAMED_TEACHER_NOT_TEACHING,
)

logger = logging.getLogger(__name__)

MAX_TEACHERS = 3
STATEMENT_TIMEOUT_MS = 2000
CONNECT_TIMEOUT_S = 3
DB_RETRY_SECONDS = 60.0    # after a database failure, the catalogue answers for this long
SIMILAR_LIMIT = 5

# The same normalisation as norm(): bracketed parts and whitespace removed. [^)）]* instead of .*?:
# in a PostgreSQL regex with | the whole expression is greedy, so .*? would swallow the text between
# two bracket pairs (pY 2026/12/06). tests.test_cs_premise compares it with norm() on a release.
SQL_NORM = r"regexp_replace(name, '[（(][^)）]*[)）]|[[:space:]]', '', 'g')"
_SEMESTER_SQL = f"SELECT value FROM {SCHEMA}.meta WHERE key = 'semester'"
# No LIMIT: course_struct.course has a few thousand rows, and a limit applied before the numbering check could
# cut off the class asked for and report the course as not offered.
_TEACHER_SQL = f"""
SELECT course_id, name, teacher_raw, time_raw, cancelled
FROM {SCHEMA}.course
WHERE strpos(teacher_raw, %s) > 0
ORDER BY cancelled, name, course_id
"""
_COURSE_SQL = f"""
SELECT course_id, name, teacher_raw, time_raw, cancelled
FROM {SCHEMA}.course
WHERE EXISTS (SELECT 1 FROM unnest(%s::text[]) AS f WHERE strpos({SQL_NORM}, f) > 0)
ORDER BY cancelled, name, course_id
"""
_db_down_until = 0.0

_NUM = re.compile(r"[（(]\s*([一二三四五六七八九十]+|\d+|[上下])\s*[)）]")


def _teachers(named_teacher: str | None) -> list[str]:
    out = [clean_teacher(t) for t in _teacher_list(named_teacher)]
    return list(dict.fromkeys(t for t in out if t))[:MAX_TEACHERS]


def norm(name: str) -> str:
    return re.sub(r"[（(].*?[)）]|\s", "", name or "")


def numbering(name: str | None) -> str | None:
    m = _NUM.search(name or "")
    return m.group(1) if m else None


@dataclass(frozen=True)
class Offered:
    course_id: str
    name: str
    teacher: str
    time_raw: str
    cancelled: bool = False


@dataclass
class Premise:
    named_course: str | None
    teachers: list[str]
    teacher_missing: list[str] = field(default_factory=list)       # no course this term
    teacher_not_teaching: list[str] = field(default_factory=list)  # teaches, but not the named course
    course_missing: bool = False
    course_cancelled: bool = False
    teacher_courses: dict[str, list[Offered]] = field(default_factory=dict)  # not cancelled
    course_offerings: list[Offered] = field(default_factory=list)            # not cancelled
    similar: list[str] = field(default_factory=list)   # course names close to a missing course
    source: str = "sql"

    @property
    def all_teachers_missing(self) -> bool:
        """Every named teacher has no course this term."""
        return bool(self.teachers) and len(self.teacher_missing) == len(self.teachers)

    def codes(self) -> list[str]:
        out = []
        if self.teacher_missing:
            out.append(NAMED_TEACHER_MISSING)
        if self.teacher_not_teaching:
            out.append(NAMED_TEACHER_NOT_TEACHING)
        if self.course_missing:
            out.append(NAMED_COURSE_MISSING)
        if self.course_cancelled:
            out.append(NAMED_COURSE_CANCELLED)
        return out


def _is_named(o: Offered, forms: list[str], num: str | None) -> bool:
    n = norm(o.name)
    return any(f and f in n for f in forms) and (num is None or numbering(o.name) == num)


def judge(named_course: str | None, named_teacher: str | None, forms: list[str], num: str | None,
          teacher_rows: dict[str, list[Offered]], course_rows: list[Offered]) -> Premise:
    """Pure: the rows are every course_struct.course row matching each teacher, and every row whose name may be
    the named course (before the numbering check)."""
    teachers = _teachers(named_teacher)
    p = Premise(named_course, teachers)
    for t in teachers:
        active = [o for o in teacher_rows.get(t, []) if not o.cancelled]
        p.teacher_courses[t] = active
        if not active:
            p.teacher_missing.append(t)
    if named_course:
        matched = [o for o in course_rows if _is_named(o, forms, num)]
        p.course_offerings = [o for o in matched if not o.cancelled]
        p.course_missing = not matched
        p.course_cancelled = bool(matched) and not p.course_offerings
        if p.course_offerings and teachers:
            _, missing = offering_teachers("、".join(teachers), [o.teacher for o in p.course_offerings])
            p.teacher_not_teaching = [t for t in missing if t not in p.teacher_missing]
    return p


def _pairs(s: str) -> set[str]:
    return {s[i:i + 2] for i in range(len(s) - 1)} or ({s} if s else set())


def similar_names(name: str, names: list[str], limit: int = SIMILAR_LIMIT) -> list[str]:
    """Course names sharing at least half of the asked name's character pairs, best first: what the
    student may have meant when the asked course is not offered."""
    want = _pairs(norm(name))
    if not want:
        return []
    scored: dict[str, float] = {}
    for n in names:
        s = len(want & _pairs(norm(n))) / len(want)
        if s >= 0.5 and n not in scored:
            scored[n] = s
    return sorted(scored, key=lambda n: (-scored[n], abs(len(norm(n)) - len(norm(name)))))[:limit]


def release_semester(dsn: str) -> str:
    """The semester v4 holds, e.g. 115-1 (for tests; the app passes the contract's)."""
    import psycopg2

    con = psycopg2.connect(dsn, connect_timeout=CONNECT_TIMEOUT_S)
    try:
        cur = con.cursor()
        cur.execute(_SEMESTER_SQL)
        return cur.fetchone()[0]
    finally:
        con.close()


def rows_from_sql(dsn: str, teachers: list[str], forms: list[str],
                  semester: str | None) -> tuple[dict[str, list[Offered]], list[Offered]]:
    """semester: contract.yaml's, e.g. 115-1. course_struct.course has no semester column; course_struct.meta says which
    semester the release holds, and another one raises LookupError (pY 2026/12/06)."""
    import psycopg2

    con = psycopg2.connect(dsn, connect_timeout=CONNECT_TIMEOUT_S)
    try:
        con.set_session(readonly=True)
        cur = con.cursor()
        cur.execute("SET statement_timeout = %s", (STATEMENT_TIMEOUT_MS,))
        cur.execute(_SEMESTER_SQL)
        row = cur.fetchone()
        if semester and (row is None or row[0] != semester):
            raise LookupError(f"course_struct.meta semester {row[0] if row else None!r}, expected {semester!r}")
        teacher_rows = {}
        for t in teachers:
            cur.execute(_TEACHER_SQL, (t,))
            teacher_rows[t] = [Offered(r[0], r[1] or "", r[2] or "", r[3] or "", bool(r[4])) for r in cur.fetchall()]
        course_rows: list[Offered] = []
        if forms:
            cur.execute(_COURSE_SQL, (list(forms),))
            course_rows = [Offered(r[0], r[1] or "", r[2] or "", r[3] or "", bool(r[4])) for r in cur.fetchall()]
        return teacher_rows, course_rows
    finally:
        con.close()


def rows_from_catalog(catalog, teachers: list[str], forms: list[str]) -> tuple[dict[str, list[Offered]], list[Offered]]:
    """The same rows from the catalogue in memory, which has no cancelled courses."""
    offered = [Offered(c.course_id, c.course.name or "", c.course.teacher or "", c.course.time_raw or "")
               for c in catalog]
    teacher_rows = {t: [o for o in offered if t in o.teacher] for t in teachers}
    course_rows = [o for o in offered if any(f and f in norm(o.name) for f in forms)]
    return teacher_rows, course_rows


def check(named_course: str | None, named_teacher: str | None, forms: list[str], num: str | None,
          dsn: str | None, catalog, semester: str | None = None) -> Premise | None:
    """None when there is nothing to check: no named course and no teacher name left after
    clean_teacher. forms and num as the search uses them (V4Search.named_target); semester is
    contract.yaml's."""
    global _db_down_until
    teachers = _teachers(named_teacher)
    if not named_course and not teachers:
        return None
    forms = forms if named_course else []
    source = "sql" if dsn and time.monotonic() >= _db_down_until else "memory"
    try:
        if source == "sql":
            teacher_rows, course_rows = rows_from_sql(dsn, teachers, forms, semester)
    except Exception as e:  # noqa: BLE001 - the check must not stop the search
        _db_down_until = time.monotonic() + DB_RETRY_SECONDS
        logger.warning("premise check: database did not answer (%s: %s); using the catalogue in memory "
                       "for %gs", type(e).__name__, str(e)[:200], DB_RETRY_SECONDS)
        source = "memory"
    if source == "memory":
        teacher_rows, course_rows = rows_from_catalog(catalog, teachers, forms)
    p = judge(named_course, "、".join(teachers), forms, num, teacher_rows, course_rows)
    p.source = source
    if p.course_missing:
        p.similar = similar_names(named_course, [c.course.name for c in catalog])
    return p
