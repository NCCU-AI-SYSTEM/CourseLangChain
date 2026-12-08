"""Who is asking: one StudentIdentity from the best source available (user, 2026/11/02).

  1. 全人 export   current major and grade (via the de-identified session profile)
  2. form input    department (code or name), level, year, self-declared statuses
  3. student number  entry year + department code only; a last resort, not collected here

Department names become codes through the course system's unit tree, which CourseDataPrep
merges into the `unit` table of the course_struct schema; UnitTable.from_rows reads it at startup.
From scheduling_test v5.0（2dd2834） src/v4/identity.py without the build-time file reader.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace

from course_search.access import StudentIdentity, from_student_id
from course_search.offering import Dept
from course_search.profile import StudentProfile

_LEVEL_SUFFIX = re.compile(r"(學士班|碩士班|博士班)$")


@dataclass(frozen=True)
class Unit:
    code: str
    name: str
    college: str
    level: str


def _n(s: str) -> str:
    return re.sub(r"\s", "", unicodedata.normalize("NFKC", s or ""))


class UnitTable:
    def __init__(self, units: list[Unit], names: dict[str, str]):
        self.units = list(dict.fromkeys(units))
        self.by_code = {}
        for u in self.units:
            self.by_code.setdefault(u.code, u)
        self.by_name = {(_n(u.name), u.level): u for u in self.units}
        self.names = names                      # school unit list: code -> name, every unit
        self.by_listed_name = {_n(n): c for c, n in names.items()}

    def rows(self) -> list[tuple[str, str, str, str, str]]:
        """(code, name, college, level, source) for the `unit` table in course_struct.db.
        unit.json rows carry a level; the school's unit list is kept whole with level ''."""
        tree = [(u.code, u.name, u.college, u.level, "unit.json") for u in self.units]
        listing = [(code, name, "", "", "nccu_units") for code, name in sorted(self.names.items())]
        return tree + listing

    @classmethod
    def from_rows(cls, rows) -> "UnitTable":
        rows = list(rows)   # a DB cursor can only be read once
        units = [Unit(code, name, college, level) for code, name, college, level, src in rows if src == "unit.json"]
        names = {code: name for code, name, _c, _l, src in rows if src == "nccu_units"}
        return cls(units, names)

    def code_for(self, name: str, level: str) -> str | None:
        """資訊科學系 + 碩士 -> 753; 資訊科學系碩士班 -> 753; a 3-character code passes through."""
        s = _n(name)
        if re.fullmatch(r"[0-9A-Z]{3}", s):
            return s
        m = re.search(r"[（(]([0-9A-Z]{3})[)）]", s)       # 全人 doubleMajor carries the code
        if m:
            return m.group(1)
        base = _LEVEL_SUFFIX.sub("", s)
        for key in ((s, level), (base, level)):
            if key in self.by_name:
                return self.by_name[key].code
        hits = {u.code for (nm, lv), u in self.by_name.items() if lv == level and (base in nm or nm in base)}
        if len(hits) == 1:
            return hits.pop()
        # 在職專班 and programs missing from the tree: the school unit list has their exact name
        return self.by_listed_name.get(s) if level != "學士" or s in self.by_listed_name else None

    def dept(self, code: str, level: str | None = None) -> Dept | None:
        u = self.by_code.get(code)
        if u is None:
            return None
        if level and (_n(u.name), level) in self.by_name:
            u = self.by_name[(_n(u.name), level)]
        return Dept(u.code, u.college, u.level)


def from_profile(p: StudentProfile, units: UnitTable) -> StudentIdentity:
    code = units.code_for(p.major, p.degree)
    if code is None:
        raise ValueError(f"全人資料的主修 {p.major!r} 對不到系所代碼")
    d = units.dept(code, p.degree)
    others = {c for c in (units.code_for(n, "學士") for n in p.other_majors) if c}
    return StudentIdentity(dept_code=code, college=d.college if d else "", level=p.degree, year=p.year,
                           statuses=p.statuses, other_depts=frozenset(others), english_exempt=p.english_exempt,
                           source="全人")


@dataclass(frozen=True)
class FormInput:
    dept: str                      # code (703) or name (資訊科學系)
    level: str = "學士"
    year: int = 1
    statuses: tuple[str, ...] = ()
    other_depts: tuple[str, ...] = ()   # double major / minor, code or name
    english_exempt: bool = False


def from_form(f: FormInput, units: UnitTable) -> StudentIdentity:
    if f.level not in ("學士", "碩士", "博士"):
        raise ValueError("學制應為 學士、碩士 或 博士")
    if not 1 <= f.year <= 7:
        raise ValueError("年級應為 1 到 7")
    code = units.code_for(f.dept, f.level)
    d = units.dept(code, f.level) if code else None
    if d is None:
        raise ValueError(f"找不到系所 {f.dept!r}")
    others = {c for c in (units.code_for(x, "學士") for x in f.other_depts) if c}
    return StudentIdentity(dept_code=d.code, college=d.college, level=f.level, year=f.year,
                           statuses=frozenset(f.statuses), other_depts=frozenset(others),
                           english_exempt=f.english_exempt, source="自行輸入")


def resolve(units: UnitTable, depts: dict[str, Dept], profile: StudentProfile | None = None,
            form: FormInput | None = None, student_id: str | None = None,
            academic_year: int = 114) -> StudentIdentity | None:
    """First source that works wins; self-declared statuses from the form are added to any source.
    academic_year (the DB's semester) turns a student number's entry year into a grade."""
    ident = None
    if profile is not None:
        ident = from_profile(profile, units)
    elif form is not None:
        ident = from_form(form, units)
    elif student_id:
        ident = replace(from_student_id(student_id, depts, academic_year), source="學號")
    if ident is not None and form is not None and ident.source != "自行輸入":
        ident = replace(ident, statuses=ident.statuses | frozenset(form.statuses))
    return ident
