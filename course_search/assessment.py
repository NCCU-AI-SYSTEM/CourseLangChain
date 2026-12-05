"""Assessment format as a search condition: 不要期中考, 要有小考.

A syllabus that names no assessment item says nothing either way: 8% of 114-2 syllabi
name none, and "not written" does not mean "not done". The user's rule (2026/10/19):
  violate  the syllabus clearly contradicts the condition -> excluded
  unknown  the syllabus does not say -> kept, ranked after every clear match, tagged 大綱未註明
  ok       the syllabus clearly matches
A generic 考試 / 期中 / 期末 mention without the exam type counts as unknown for exam items.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

FORMAT_KEYS = [
    # 期中評量 / 期末評量 are exams (user, 2026/11/01)
    ("期中考", r"期中(考|測驗|評量|筆試)|midterm"),
    ("期末考", r"期末(考|測驗|評量|筆試)|final\s*exam"),
    ("小考", r"小考|quiz|隨堂測驗"),
    ("作業", r"作業|homework|assignment|習題"),
    ("口頭報告", r"口頭|簡報|presentation|發表"),
    ("書面報告", r"報告|paper|essay|寫作|論文"),
    ("分組", r"分組|小組|group|team"),
    ("專題實作", r"專題|project|實作"),
    ("出席參與", r"出席|參與|participation|attendance|點名"),
]
# items the planner may put in an assessment condition; 分組 and 出席 stay preferences
# (group_work, attendance) so the two mechanisms do not compete for the same words
CONDITION_ITEMS = ("期中考", "期末考", "小考", "作業", "口頭報告", "書面報告", "專題實作")
EXAM_ITEMS = {"期中考", "期末考", "小考"}
# 期中／期末 alone may be an exam; 期末報告, 期中作業, 期末專題 ... are not
_GENERIC_EXAM = re.compile(r"考試|exam|測驗|\btest|期中(?![報作專書提呈發])|期末(?![報作專書提呈發])", re.I)


@dataclass(frozen=True)
class AssessmentProfile:
    items: frozenset
    generic_exam: bool

    @property
    def stated(self) -> bool:
        return bool(self.items) or self.generic_exam


def profile_from(labels: list[str], text: str) -> AssessmentProfile:
    """Items named in the parsed grading labels or anywhere in the evaluation text."""
    blob = " ".join(labels) + " " + (text or "")
    items = frozenset(k for k, pat in FORMAT_KEYS if re.search(pat, blob, re.I))
    return AssessmentProfile(items, bool(_GENERIC_EXAM.search(blob)) and not items & EXAM_ITEMS)


# ── query side ───────────────────────────────────────────────────────────────
# Rules, not the planner: adding this to the planner prompt cost 0.048 condition overlap
# on the R-set (0.741 -> 0.693), and the wording is a closed vocabulary.
_QUERY_ITEMS = [  # longest first; 上台報告 must win over 報告
    ("SKIP", r"分組報告|小組報告|團體報告"),   # group work is a preference (group_work), not an assessment item
    ("口頭報告", r"上台報告|口頭報告|上台|簡報|presentation"),
    ("書面報告", r"書面報告|期末報告|寫報告|報告"),
    ("期中考", r"期中考|期中測驗|期中評量|期中(?![報作專])"),
    ("期末考", r"期末考|期末測驗|期末評量|期末(?![報作專])"),
    ("小考", r"小考|隨堂考|quiz"),
    # 考 means every exam only as 考試 / 考卷, or as a bare 考 right after the trigger (不考, 要考,
    # 不想考期中; ^ is the window start, and the exam items above are already blanked out). Any
    # other 考 is part of another word: 考察, 考核, 報考, 參考書, 考古題 (r211), 備考 (2026/12/04).
    ("ALL_EXAMS", r"(?<!參)考[試卷]|^考(?![\u4e00-\u9fff])"),
    ("作業", r"作業|功課"),
    ("專題實作", r"專題|實作"),
]
# groups: 1 negation, 2 exclusive (只), 3 positive. 不 alone counts only before an exam word
# (不考試), not before 考慮 / 考量 (2026/11/30)
_TRIGGER = re.compile(r"(不要|不用|不需要|不必|沒有|免|避開|不想|別|無|不(?=考(?![慮量究古])))"
                      r"|(只有|只要|只交|只)|(要有|需要有|想要有|包含|有|需要(?=考)|要(?=考))")
_STOP = re.compile(r"[，,。；;！!？?的課]|也|但")
_NEG_AHEAD = re.compile(r"不|沒|免|別|無")   # 只交報告不考試: the 只 clause ends where the negation starts
_QUANT = re.compile(r"太多|很多|多|少|一點")
# what 只考試 rules out: graded written / oral / project work. 作業 is left alone because
# almost every course has some, and students saying 只考試 rarely mean no homework.
_GRADED_WORK = ("書面報告", "口頭報告", "專題實作")
# 期末不用考試的 (r039), 期中不想考, 期中期末都不考: 期中 / 期末 right before a negative trigger,
# at most one character apart, is outside the window but says which exam the bare 考試 / 考
# means (2026/12/04). Only that word is narrowed: 期末不用交報告 is untouched.
_TERM_BEFORE = re.compile(r"((?:期中|期末)(?:[和跟與及、]?(?:期中|期末))?)[^，,。；;！!？?\s]?$")
_TERM_EXAM = {"期中": "期中考", "期末": "期末考"}


def _window_items(window: str) -> list[str]:
    """Items named in a clause, in order; ALL_EXAMS is kept unexpanded."""
    found, rest = [], window
    for item, pat in _QUERY_ITEMS:
        for hit in re.finditer(pat, rest, re.I):
            found.append((hit.start(), item))
        rest = re.sub(pat, lambda x: " " * len(x.group()), rest, flags=re.I)
    return [it for _, it in sorted(found) if it != "SKIP"]


def _exclusive(items: list[str]) -> tuple[list[str], list[str]]:
    """只 + items -> (must, must_not). 只有期末考 rules out the other exams; 只交報告 rules out
    every exam; 只考試 means some exam is the whole grade, so graded work is ruled out instead."""
    named = [i for i in items if i != "ALL_EXAMS"]
    if "ALL_EXAMS" in items and not set(named) & EXAM_ITEMS:
        return named, list(_GRADED_WORK)
    return named, sorted(EXAM_ITEMS - set(named))


def parse_query(query: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """不要期中考 -> ((), ('期中考',)); 要有期中期末考 -> (('期中考','期末考'), ());
    只有期末考 -> (('期末考',), ('小考', '期中考')).
    Amount words (作業不要太多, 少一點報告) are workload preferences, not conditions."""
    # 有 inside these words is not 要有: 跟資料分析有關 must not read as 要有 (2026/11/02)
    q = re.sub(r"有沒有|有無|有些|有點|有趣|有用|有關|有興趣|有名|具有|擁有|所有|沒有很", "  ", query or "")
    must: list[str] = []
    must_not: list[str] = []
    for m in _TRIGGER.finditer(q):
        stop = _STOP.search(q, m.end())
        window = q[m.end():stop.start() if stop else len(q)][:12]
        if m.group(2) and (neg := _NEG_AHEAD.search(window)):
            window = window[:neg.start()]
        if _QUANT.search(window):
            continue
        raw = _window_items(window)
        if set(raw) & EXAM_ITEMS:   # 不想考期中: the 考 before 期中 is not every exam (2026/12/04)
            raw = [it for it in raw if it != "ALL_EXAMS"]
        if m.group(1) and "ALL_EXAMS" in raw and (term := _TERM_BEFORE.search(q, 0, m.start())):
            named = [_TERM_EXAM[t] for t in re.findall("期中|期末", term.group(1))]
            raw = [x for it in raw for x in (named if it == "ALL_EXAMS" else [it])]
        if m.group(2):
            if raw:
                yes, no = _exclusive(raw)
                must.extend(yes)
                must_not.extend(no)
            continue
        if m.group(3) and re.search(r"或|還是", window):
            continue   # 要有討論或實作 is an OR; must is an AND over items, so it would drop discussion-only courses
        items = [x for it in raw for x in (sorted(EXAM_ITEMS) if it == "ALL_EXAMS" else [it])]
        (must_not if m.group(1) else must).extend(items)
    return tuple(dict.fromkeys(must)), tuple(dict.fromkeys(i for i in must_not if i not in must))


def _one(item: str, p: AssessmentProfile) -> str:
    """Does the course have this item: yes / no / unknown."""
    if item in p.items:
        return "yes"
    if not p.stated or (item in EXAM_ITEMS and p.generic_exam):
        return "unknown"
    return "no"


def verdict(p: AssessmentProfile, must: tuple[str, ...], must_not: tuple[str, ...]) -> str:
    answers = [("yes", _one(i, p)) for i in must] + [("no", _one(i, p)) for i in must_not]
    if any(got not in (want, "unknown") for want, got in answers):
        return "violate"
    if any(got == "unknown" for _, got in answers):
        return "unknown"
    return "ok"
