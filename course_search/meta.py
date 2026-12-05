"""The course metadata dict that conditions and the search read.

From scheduling_test v5.0（2dd2834） src/doc_builders/__init__.py (_course_metadata only).
"""

from __future__ import annotations

from course_search.course import Course


def _course_metadata(c: Course) -> dict:
    return {
        "course_id": c.course_id,
        "name": c.name,
        "teacher": c.teacher,
        "lang": c.lang,
        "kind": c.kind,
        "lmt_kind": c.lmt_kind,
        "core": c.core,
        "point": c.point,
        "unit": c.unit,
        "time_raw": c.time_raw,
        "sessions": [
            {"weekday": s.weekday, "start": s.start_hour, "end": s.end_hour}
            for s in c.sessions
        ],
    }
