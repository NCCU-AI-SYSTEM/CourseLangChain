"""A semester label: '115-1', '1151' or '115 1' -> Semester('115', '1').

From scheduling_test v5.0（2dd2834） src/v4/semester.py, without the build-time environment
defaults: at runtime the semester comes from the course_struct schema's meta table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Semester:
    year: str      # ROC academic year, '114'
    term: str      # '1' fall, '2' spring, '3' summer

    @property
    def ys(self) -> str:
        """'1142': the form COURSE ids, RATE ids and RESULT.yearsem use."""
        return self.year + self.term

    @property
    def label(self) -> str:
        return f"{self.year}-{self.term}"

    @property
    def academic_year(self) -> int:
        return int(self.year)


def parse(s: str) -> Semester:
    """'114-2', '1142' or '114 2' -> Semester('114', '2')."""
    m = re.fullmatch(r"\s*(\d{2,3})\s*[-/ ]?\s*([123])\s*", s or "")
    if not m:
        raise ValueError(f"學期格式應為 114-2 或 1142，收到 {s!r}")
    return Semester(m.group(1), m.group(2))
