"""Rule extraction for the closed-vocabulary conditions: weekday, time, language, credits,
course kind and general-education category.

The same lesson as the assessment rules (v4 LAB_NOTEBOOK 2026/10/19 10:00): every rule added
to the planner prompt costs the other fields, and these words form a closed set. The planner
keeps the open parts (topic, named course and teacher, department, preferences).

Negation is decided per clause (split on punctuation, not on spaces, so 早八 不要 體育 stays
one clause) and applies only to weekday, time and language; 不要分組 is a preference, and
nobody says 不要通識 when asking for a course.

From scheduling_test v5.0（2dd2834） src/v5/slots.py.
"""

from __future__ import annotations

import re

from course_search.time_parser import PERIOD_CHARS, _end_hour, _start_hour
from course_search.condition_result import ConditionResult

# from scheduling_test v5.0 src/v5/plan_diff.py (the research diff tool itself is not ported)
CLOSED_DIMS: tuple[str, ...] = ("weekday", "hour_range", "course_lang", "point", "kind", "lmt_kind")
OPEN_KINDS = frozenset({"必修", "群修"})   # kind values rules do not produce (ROADMAP B1)

DAYS = "一二三四五六日"
TIME_WORDS = [("早八", (8, 9)), ("早上", (8, 12)), ("中午", (12, 13)), ("下午", (13, 18)), ("晚上", (18, 24))]
LMT = ("人文", "社會", "自然", "中文", "外文", "資訊", "書院")
NEGATIVE = re.compile(r"不要|不想|避開|除了|以外|不在|不是|沒課|放假|滿了")
_CLAUSE = re.compile(r"[，,。；;、？?！!]")
_CODE = r"[1-8A-HCD]{1,5}"
_DAY_WORD = re.compile(rf"(?:週|周|星期|禮拜)([{DAYS}天])(?:(?:到|至|~|-)(?:週|周|星期|禮拜)?([{DAYS}天]))?")
_NOT_CREDIT = r"(?!\d)(?!\s*學分)"   # 週五 2 學分 is a credit count, not period 2
_DAY_CODE = re.compile(rf"(?<![大第])([{DAYS}])\s?({_CODE}){_NOT_CREDIT}")
_WORD_CODE = re.compile(rf"(?:早上|中午|下午|晚上)\s?({_CODE}){_NOT_CREDIT}")
_LETTERS = re.compile(r"(?<![A-Za-z])([A-H]{2,})(?![A-Za-z])")
_NODE = re.compile(rf"({_CODE})\s?節")
_POINT = re.compile(r"(?<![\d.])([1-3一二三])\s*學分")
# 還差 2 學分 / 缺 3 學分 / 湊到 18 學分 is how many credits the student still needs, met by a 2 + 2 or
# a single 3-credit course alike; the recommender builds combinations, search must not filter (user, 2026/11/29)
_CREDIT_GAP = re.compile(r"差|缺|剩|補|湊")
# a clause that is only a day plus 沒課 (週五沒課、loading 輕…) is the student's free day, so it asks for
# that day (user, 2026/11/30, r218); 哪門星期二沒課 / 星期四沒課的課 describe the course and stay negative
_FREE_DAY = re.compile(rf"\s*我?\s*{_DAY_WORD.pattern}\s*(?:都|整天)?\s*沒課\s*")
_ZH = re.compile(r"中文(班|授課|上課|的(?!通識))")
_EN = re.compile(r"英文授課|英語授課|全英|EMI")


def _day(ch: str) -> int:
    return 7 if ch == "天" else DAYS.index(ch) + 1


def _code_range(code: str) -> tuple[int, int] | None:
    idx = [PERIOD_CHARS.index(c) for c in code if c in PERIOD_CHARS]
    return (min(_start_hour(i) for i in idx), max(_end_hour(i) for i in idx)) if idx else None


# A negation word belongs to the time mention right after it (不要早八, 不排在週五), else to the one
# right before it (週五不要有課, 早八 不要). Clause-wide negation turned 週二下午…不要早八 into "not
# Tuesday afternoon" on T1 (2026/11/02 04:50); the gap allowed is two characters (請別排早八, 週五想放假).
_CUE = re.compile(r"不要有課|不要上課|別上課|不上課|不排在|沒有課|不要|不想|不是|避開|除了|以外|除外|不在|沒課|放假|"
                  r"滿了|請別|(?<![性特類分區級個告差辨識])別|免|不")   # 性別議題 is not 別
_GAP = 2


def _mentions(text: str) -> list[tuple[int, int, dict]]:
    """(start, end, slots) for every weekday or time expression in a clause."""
    out: list[tuple[int, int, dict]] = []
    for m in _DAY_WORD.finditer(text):
        a = _day(m.group(1))
        b = _day(m.group(2)) if m.group(2) else a
        out.append((m.start(), m.end(), {"weekday": list(range(min(a, b), max(a, b) + 1))}))
    coded: list[tuple[int, int]] = []
    for pat, day_group, code_group in ((_DAY_CODE, 1, 2), (_WORD_CODE, None, 1), (_LETTERS, None, 1),
                                       (_NODE, None, 1)):
        for m in pat.finditer(text):
            rng = _code_range(m.group(code_group))
            if rng is None:
                continue
            slots = {"hour_range": list(rng)}
            if day_group:
                slots["weekday"] = [_day(m.group(day_group))]
            out.append((m.start(), m.end(), slots))
            coded.append((m.start(), m.end()))
    taken = list(coded)
    for word, rng in TIME_WORDS:   # 早八 before 早上; a word inside a coded span (中午 56) is not read twice
        for m in re.finditer(word, text):
            if not any(s <= m.start() < e for s, e in taken):
                out.append((m.start(), m.end(), {"hour_range": list(rng)}))
                taken.append((m.start(), m.end()))
    return sorted(out, key=lambda x: x[0])


def _clause_slots(text: str) -> tuple[dict, dict]:
    """(must, must_not) for weekday, hour range and language in one clause."""
    ments = _mentions(text)
    negated: set[int] = set()
    cues = [] if _FREE_DAY.fullmatch(text) else _CUE.finditer(text)
    for c in cues:
        after = [i for i, (s, _, _) in enumerate(ments) if 0 <= s - c.end() <= _GAP]
        before = [i for i, (_, e, _) in enumerate(ments) if 0 <= c.start() - e <= _GAP]
        if after:
            negated.add(after[0])
        elif before:
            negated.add(before[-1])
    pos: dict = {}
    neg: dict = {}
    for i, (_, _, slots) in enumerate(ments):
        _union(neg if i in negated else pos, slots)
    if _EN.search(text):   # language keeps the clause rule: 不想修英文授課的 has the cue far from the word
        (neg if NEGATIVE.search(text) else pos)["course_lang"] = ["英文"]
    return pos, neg


def _union(dst: dict, src: dict) -> None:
    for dim, v in src.items():
        if dim == "weekday":
            dst[dim] = sorted(set(dst.get(dim, [])) | set(v))
        elif dim == "hour_range" and dim in dst:
            dst[dim] = [min(dst[dim][0], v[0]), max(dst[dim][1], v[1])]
        else:
            dst[dim] = v


def _clause_before(q: str, pos: int) -> str:
    """The part of the clause holding position pos that comes before it."""
    starts = [m.end() for m in _CLAUSE.finditer(q, 0, pos)]
    return q[(starts[-1] if starts else 0):pos]


def extract(query: str) -> ConditionResult:
    q = query or ""
    must: dict = {}
    must_not: dict = {}
    for clause in _CLAUSE.split(q):
        pos, neg = _clause_slots(clause)
        _union(must, pos)
        _union(must_not, neg)
    if _ZH.search(q):   # 不想修英文授課，有中文班的… asks for Chinese, not for "no English"
        must["course_lang"] = ["中文"]
        must_not.pop("course_lang", None)
    pts = {int("一二三".index(m.group(1)) + 1) if m.group(1) in "一二三" else int(m.group(1))
           for m in _POINT.finditer(q) if not _CREDIT_GAP.search(_clause_before(q, m.start()))}
    if len(pts) == 1:
        must["point"] = float(pts.pop())
    lmt = [f"{k}通識" for k in LMT if f"{k}通識" in q]
    rest = q
    for name in lmt:
        rest = rest.replace(name, " ")
    if lmt:
        must["lmt_kind"] = lmt
    kinds = [k for k in ("通識", "選修", "體育") if k in rest]
    if kinds:
        must["kind"] = kinds
    return ConditionResult(must=must, must_not=must_not)


# 外院 / 非法律系 / 數學系以外 / 本系 / 文組 describe who the student is, not which department
# should teach the course: 25 of gemma4:12b's 56 condition errors on the R-set (2026/11/02)
_SELF = re.compile(r"外|非|以外|本系|本院|本班|文組|理組|研究所|大學部|學士班|碩士班|博士班")
_AFTER_SELF = ("以外", "外", "系以外", "系外", "院外", "的人", "系的人", "生")


def clean_units(values: list[str], query: str, units: set[str]) -> list[str]:
    """Keep a planner unit only if the query names it, it is not phrased as the student's own
    standing (非法律系, 中文系以外的人), and some course's unit string contains it."""
    out = []
    for raw in values:
        v = re.sub(r"[系所院]$", "", raw.strip()) or raw.strip()
        i = query.find(v)
        if not v or i < 0 or _SELF.search(raw):
            continue
        before, after = query[max(0, i - 1):i], query[i + len(v):]
        if before in ("非", "外") or after.startswith(_AFTER_SELF):
            continue
        # the department must be named as one (法律系, 會計所); 政治學基礎, 心理學相關, 社會通識 are
        # topics the open planner copied into unit on T1 (2026/11/02 07:05)
        if not after.startswith(("系", "所", "學系")):
            continue
        if any(v in u for u in units):
            out.append(v)
    return out


def merge_conditions(llm: ConditionResult, rules: ConditionResult, policy: str) -> ConditionResult:
    """rules: closed dimensions come only from rules; fill: rules win where they speak, the planner
    fills dimensions the rules found nothing for. Open dimensions and 必修 / 群修 always come from
    the planner."""
    if policy not in ("rules", "fill"):
        raise ValueError(f"unknown policy {policy!r}")

    def side(lm: dict, rl: dict) -> dict:
        if policy == "fill":
            out = dict(lm)
        else:
            out = {d: v for d, v in lm.items() if d not in CLOSED_DIMS}
            open_kind = [k for k in lm.get("kind", []) if k in OPEN_KINDS]
            if open_kind:
                out["kind"] = open_kind
        for d, v in rl.items():
            if d == "kind" and policy == "rules" and "kind" in out:
                out["kind"] = list(dict.fromkeys(out["kind"] + v))
            else:
                out[d] = v
        return out

    return ConditionResult(must=side(llm.must, rules.must), must_not=side(llm.must_not, rules.must_not),
                           should=dict(llm.should))
