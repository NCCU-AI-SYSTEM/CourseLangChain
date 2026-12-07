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
CLOSED_DIMS: tuple[str, ...] = ("weekday", "hour_range", "slot", "course_lang", "point", "kind", "kind_ge",
                                "lmt_kind")
OPEN_KINDS = frozenset({"必修", "群修"})   # kind values rules do not produce (ROADMAP B1)

DAYS = "一二三四五六日"
TIME_WORDS = [("早八", (8, 9)), ("早上", (8, 12)), ("上午", (8, 12)), ("中午", (12, 13)), ("下午", (13, 18)),
              ("晚上", (18, 24))]
ALL_DAY = (0, 24)
LMT = ("人文", "社會", "自然", "中文", "外文", "資訊", "書院")
NEGATIVE = re.compile(r"不要|不想|避開|除了|以外|不在|不是|沒課|放假|滿了")
_CLAUSE = re.compile(r"[，,。；;、？?！!]")
_CODE = r"[1-8A-HCD]{1,5}"
# 週一三五 is three days (p16 LOW-2); in 週三四點 the 四 is the hour
_DAY_WORD = re.compile(rf"(?:週|周|星期|禮拜)([{DAYS}天](?:[{DAYS}](?!\s*[點時:：]))*)"
                       rf"(?:(?:到|至|~|-)(?:週|周|星期|禮拜)?([{DAYS}天]))?")
_NOT_CREDIT = r"(?!\d)(?!\s*學分)"   # 週五 2 學分 is a credit count, not period 2
_NOT_CLOCK = r"(?!\s*[點時:：])"     # 星期一8點, 早上8點 are clock hours, not period 8 (2026/12/07)
_DAY_CODE = re.compile(rf"(?<![大第])([{DAYS}])\s?({_CODE}){_NOT_CREDIT}{_NOT_CLOCK}")
_WORD_CODE = re.compile(rf"(?:早上|中午|下午|晚上)\s?({_CODE}){_NOT_CREDIT}{_NOT_CLOCK}")
# Clock hours: 早上8點, 下午3點半, 晚上七點, 8:30, 8點到10點, 下午3到5點, 3點以後. A number before 節
# stays a period (第8節). 第1點 / 差1點 / 2點學分 / 3時數 / 8點檔 / 點名 are not times (p16, 2026/12/07).
_PART = r"早上|上午|中午|下午|傍晚|晚上"
# A Chinese hour is 一-九, 兩, 十, 十一, 十二, not inside a longer numeral (二十點, 三四點), except right
# after a weekday: in 週三四點 the hour is 四.
_ZH_START = r"(?:(?<![一二兩三四五六七八九十])|(?<=[週周期拜][一二三四五六日天]))"
_NUM = (rf"(?<![\d.])\d{{1,2}}|{_ZH_START}十[一二]?(?![一二兩三四五六七八九十])"
        rf"|{_ZH_START}[一二兩三四五六七八九](?![一二兩三四五六七八九十])")
_LINK = r"\s?(?:到|至|~|～|-|－)\s?"
_AFTER = ("以後", "之後", "後")
_BEFORE = ("以前", "之前", "前")
# 前面 / 後面 / 後來 / 後悔 are not 以前 / 以後 (p16 round 2 MEDIUM-A); 3點前後 is about 3 (round 3 LOW-C)
_REL = r"以後|之後|以前|之前|後(?!面|來|悔|方|天)|前(?!面|方|天|幾|後)"


def _time(n: int, unit_required: bool) -> str:
    unit = rf"(?:[點時](?P<half{n}>半)?(?!檔|名|數|學分)|[:：](?P<min{n}>[0-5]\d))"
    return (rf"(?:(?P<part{n}>{_PART})\s?)?(?<![第差缺剩])(?P<h{n}>{_NUM})\s?"
            rf"{unit}{'' if unit_required else '?'}")


# 下午3到5點, 3-5點: in a range only the end needs 點 (p16 HIGH-1)
_CLOCK_RANGE = re.compile(_time(1, False) + _LINK + _time(2, True))
_CLOCK_ONE = re.compile(_time(1, True) + rf"(?P<rel>{_REL})?")
_FIRST_HOUR, _LAST_HOUR = 6, 22    # period A starts 06, H ends 22 (course_search.time_parser)
_ZH_NUM = {**{c: i for i, c in enumerate("一二三四五六七八九", 1)}, "兩": 2}
_LETTERS = re.compile(r"(?<![A-Za-z])([A-H]{2,})(?![A-Za-z])")
_NODE = re.compile(rf"({_CODE})\s?節")
_POINT = re.compile(r"(?<![\d.])([1-3一二三])\s*學分")
# 還差 2 學分 / 缺 3 學分 / 湊到 18 學分 is how many credits the student still needs, met by a 2 + 2 or
# a single 3-credit course alike; the recommender builds combinations, search must not filter (user, 2026/11/29)
_CREDIT_GAP = re.compile(r"差|缺|剩|補|湊")
# Free time: a day (and a time) followed by 沒課 / 有空 asks for courses then (週五沒課: user
# 2026/11/30, r218; 週五下午3點以後沒課: user 2026/12/07). Only at the start of the clause, with at
# most 我 / 我們 / 只有 / 只剩 / 剩下 before the day (lead p8, 2026/12/07): later in the clause it
# describes the course, so 找政治學基礎的課 星期四沒課 still excludes Thursday (2026/11/30) and so does
# 哪門星期二沒課. 的 after it describes the course too (星期四沒課的課), unless 的 is the student
# (週五沒課的同學 / 的人 / 的學生).
# 週五下午我也沒課, 週五下午剛好沒課 are free time too (p16 HIGH-1)
_FREE = re.compile(r"\s*(?:我們?)?\s*(?:都|整天|也|是|剛好|整個)?\s*(?:沒有課|沒課|有空|空堂|空著|沒事|有時間)")
_FREE_OPEN = re.compile(r"\s*(?:我們?)?\s*(?:只有|只剩|剩下?)?\s*")
_FREE_PERSON = ("的同學", "的人", "的學生")
# mentions joined by these form one run: 週二或週四下午, 二 34 跟四 34, 週一 D56
_JOIN = re.compile(r"[\s或和跟與及/]*")
_ZH = re.compile(r"中文(班|授課|上課|的(?!通識))")
_EN = re.compile(r"英文授課|英語授課|全英|EMI")


def _day(ch: str) -> int:
    return 7 if ch == "天" else DAYS.index(ch) + 1


def _number(text: str) -> int | None:
    if text.isdigit():
        return int(text)
    if text == "十":
        return 10
    if text.startswith("十"):                                   # 十一, 十二
        return 10 + _ZH_NUM.get(text[1:], 0) if len(text) == 2 else None
    if len(text) == 1:
        return _ZH_NUM.get(text)
    return None


def _clock(part: str | None, h: int) -> int | None:
    """24-hour start hour. Without a part of day:
    - 1-6 is afternoon or evening: no class starts at 1-6 a.m. (NCCU periods run 06-22);
    - 7-12 is read as written. 7 could be period B (07:10) or F (19:10); it is kept as written like
      8-11 rather than guessed, and students asking about the evening say 晚上 (p16 LOW-3, lead p8);
    - 13-23 is already a 24-hour clock."""
    if not 0 < h <= 23:
        return None
    if part in ("早上", "上午"):
        return h if h <= 12 else None
    if part == "中午":
        return h if h == 12 else (h + 12 if h <= 2 else None)
    if part in ("下午", "傍晚", "晚上"):
        return h + 12 if h < 12 else (h if h > 12 else None)
    return h + 12 if h <= 6 else h


def _hour(m: re.Match, n: int, part: str | None) -> int | None:
    h = _number(m.group(f"h{n}"))
    return _clock(part, h) if h is not None else None


def _start(m: re.Match, n: int, part: str | None, in_range: bool = False) -> int | None:
    if part is None and m.group(f"h{n}") == "一" and not in_range:
        return None          # 輕鬆一點, 少一點, 一點點 mean "a bit" (p16 LOW-4); 一點到三點 is a time
    start = _hour(m, n, part)
    # no class starts before 06 or at 22 or later: such a time adds no condition (p16 round 2 HIGH-A)
    return start if start is not None and _FIRST_HOUR <= start < _LAST_HOUR else None


def _rounds_up(m: re.Match, n: int) -> bool:
    """半 or minutes past the hour: a range ending there runs into the next hour."""
    return bool(m.group(f"half{n}")) or bool(m.group(f"min{n}") and int(m.group(f"min{n}")) > 0)


def _range_hours(m: re.Match) -> tuple[int, int] | None:
    """8點到10點 -> 8-10; 下午3到5點 -> 15-17; an end not after the start, with no part of day, is
    the afternoon (10點到2點 -> 10-14); 11點半 as an end -> 12. Only the start must fall in class
    hours; the end is cut to 22, where period H ends (晚上9點到11點 -> 21-22, p16 round 3 HIGH-B)."""
    start = _start(m, 1, m.group("part1"), in_range=True)
    end = _hour(m, 2, m.group("part2") or m.group("part1"))
    if start is None or end is None:
        return None
    up = 1 if _rounds_up(m, 2) else 0
    if end + up <= start and m.group("part2") is None and end + 12 <= 24:   # 11點到11點半 stays 11-12
        end += 12
    end = min(end + up, _LAST_HOUR)
    return (start, end) if end > start else None


def _one_hours(m: re.Match) -> tuple[int, int] | None:
    """One time is the hour it falls in (8點半 -> 8-9); 以後 runs to the last period, 以前 from the first."""
    start = _start(m, 1, m.group("part1"))
    if start is None:
        return None
    rel = m.group("rel")
    if rel in _AFTER and start < _LAST_HOUR:
        return start, _LAST_HOUR
    if rel in _BEFORE:
        return (_FIRST_HOUR, start) if start > _FIRST_HOUR else None   # 6點以前: no class, no condition
    return start, start + 1


def _code_range(code: str) -> tuple[int, int] | None:
    idx = [PERIOD_CHARS.index(c) for c in code if c in PERIOD_CHARS]
    return (min(_start_hour(i) for i in idx), max(_end_hour(i) for i in idx)) if idx else None


# A negation word belongs to the time mention right after it (不要早八, 不排在週五), else to the one
# right before it (週五不要有課, 早八 不要). Clause-wide negation turned 週二下午…不要早八 into "not
# Tuesday afternoon" on T1 (2026/11/02 04:50); the gap allowed is two characters (請別排早八, 週五想放假).
# 要打工 / 要上班 / 沒空 / 有事 mark a time the student cannot attend: 我週五沒課但下午要打工 excludes
# the afternoon (p16 MEDIUM-1)
_CUE = re.compile(r"要打工|要上班|要實習|沒空|有事|"
                  r"不要有課|不要上課|別上課|不上課|不排在|沒有課|不要|不想|不是|避開|除了|以外|除外|不在|沒課|放假|"
                  r"滿了|請別|(?<![性特類分區級個告差辨識])別|免|不")   # 性別議題 is not 別
_GAP = 2
# 8:30 開始的課我不要, 晚上的課不想要: a refusal that closes the clause reaches back over course words to
# the time (c008, lead p8 2026/12/08). Other words between (期中考我不要) or after it (我不要太硬的) are
# about something else, so the whole tail of the clause must match.
_TRAILING_REFUSAL = re.compile(r"\s*(?:開始)?(?:上課)?\s*的?\s*(?:課程|課|時段|時間|那種課?|那些課?)?\s*(?:的話)?\s*"
                               r"(?:我們?)?\s*(?:就|都)?\s*(?:不要|不想要)\s*(?:上|修|選)?\s*(?:了|喔|哦|啦|耶|欸)?\s*")
_BUSY = re.compile(r"要打工|要上班|要實習|沒空|有事")


def _mentions(text: str) -> list[tuple[int, int, dict]]:
    """(start, end, slots) for every weekday or time expression in a clause."""
    out: list[tuple[int, int, dict]] = []
    for m in _DAY_WORD.finditer(text):
        days = {_day(ch) for ch in m.group(1)}
        if m.group(2):   # 週一到週三
            a, b = _day(m.group(1)[-1]), _day(m.group(2))
            days |= set(range(min(a, b), max(a, b) + 1))
        out.append((m.start(), m.end(), {"weekday": sorted(days)}))
    coded: list[tuple[int, int]] = []
    # clock times first, ranges before single times: 早上8點 must not reach the period-code patterns.
    # A clock expression outside class hours (晚上11點, 晚上10點以後) adds no condition and hides its
    # 早上 / 晚上 too: read as the whole evening, 晚上10點以後不要排課 became "evening only" and
    # 不要晚上11點的課 "no evening at all" (p16 round 2 HIGH-A).
    clock_spans: list[tuple[int, int]] = []
    for pat, hours in ((_CLOCK_RANGE, _range_hours), (_CLOCK_ONE, _one_hours)):
        for m in pat.finditer(text):
            if any(s < m.end() and m.start() < e for s, e in clock_spans):
                continue
            clock_spans.append((m.start(), m.end()))
            rng = hours(m)
            if rng is not None:
                out.append((m.start(), m.end(), {"hour_range": list(rng)}))
                coded.append((m.start(), m.end()))
    for pat, day_group, code_group in ((_DAY_CODE, 1, 2), (_WORD_CODE, None, 1), (_LETTERS, None, 1),
                                       (_NODE, None, 1)):
        for m in pat.finditer(text):
            rng = _code_range(m.group(code_group))
            if rng is None or any(s < m.end() and m.start() < e for s, e in clock_spans):
                continue
            slots = {"hour_range": list(rng)}
            if day_group:
                slots["weekday"] = [_day(m.group(day_group))]
            out.append((m.start(), m.end(), slots))
            coded.append((m.start(), m.end()))
    taken = list(coded) + clock_spans
    for word, rng in TIME_WORDS:   # 早八 before 早上; a word inside a coded span (中午 56) is not read twice
        for m in re.finditer(word, text):
            if not any(s <= m.start() < e for s, e in taken):
                out.append((m.start(), m.end(), {"hour_range": list(rng)}))
                taken.append((m.start(), m.end()))
    return sorted(out, key=lambda x: x[0])


def _runs(text: str, ments: list[tuple[int, int, dict]]) -> list[list[int]]:
    """Indices of mentions said together: only spaces or 或 / 跟 / 和 between them."""
    runs: list[list[int]] = []
    end = -1
    for i, (s, e, _) in enumerate(ments):
        if runs and (s < end or _JOIN.fullmatch(text[end:s])):
            runs[-1].append(i)
            end = max(end, e)
        else:
            runs.append([i])
            end = e
    return runs


def _free_span(text: str, ments: list, run: list[int]) -> tuple[int, int] | None:
    """Where 沒課 / 有空 right after a run with a day reads as free time, else None."""
    if not any("weekday" in ments[i][2] for i in run) or not _FREE_OPEN.fullmatch(text[:ments[run[0]][0]]):
        return None
    m = _FREE.match(text, max(ments[i][1] for i in run))
    if m is None:
        return None
    rest = text[m.end():]
    return None if rest.startswith("的") and not rest.startswith(_FREE_PERSON) else (m.start(), m.end())


def _run_parts(ments: list, run: list[int]) -> tuple[list[tuple[list[int], list[int]]], list[int], list]:
    """(bound (days, hours) pairs, days said alone, hours said alone). A time binds to the days just
    before it in the run (週二或週四下午); a period code with its own day is bound already (五567)."""
    bound: list[tuple[list[int], list[int]]] = []
    days: list[int] = []
    last: list[int] = []
    hours: list = []
    for i in run:
        d = ments[i][2]
        if "weekday" in d and "hour_range" in d:
            bound.append((d["weekday"], d["hour_range"]))
            days = [x for x in days if x not in d["weekday"]]   # 週一 D56: 週一 is the code's own day
        elif "weekday" in d:
            days = sorted(set(days) | set(d["weekday"]))
        elif days or last:
            last = days or last
            bound.append((last, d["hour_range"]))
            days = []
        else:
            hours.append(d["hour_range"])
    return bound, days, hours


def _clause_slots(text: str) -> tuple[dict, dict]:
    """(must, must_not) for weekday, hour range, bound slot and language in one clause."""
    ments = _mentions(text)
    runs = _runs(text, ments)
    free = {k: span for k, run in enumerate(runs) if (span := _free_span(text, ments, run))}
    negated: set[int] = set()
    busy: set[int] = set()       # negated by a busy word: 要打工 binds to the free day, 不要 does not
    for c in _CUE.finditer(text):
        if any(a <= c.start() < b for a, b in free.values()):
            continue
        after = [i for i, (s, _, _) in enumerate(ments) if 0 <= s - c.end() <= _GAP]
        before = [i for i, (_, e, _) in enumerate(ments) if 0 <= c.start() - e <= _GAP]
        hit = after[:1] or before[-1:]
        negated.update(hit)
        if _BUSY.fullmatch(c.group()):
            busy.update(hit)
    if ments:
        last = max(range(len(ments)), key=lambda i: ments[i][1])
        if _TRAILING_REFUSAL.fullmatch(text, ments[last][1]):
            negated.add(last)
    pos: dict = {}
    neg: dict = {}
    free_days: list[int] = []
    for k, run in enumerate(runs):
        bound, days, hours = _run_parts(ments, run)
        is_neg = k not in free and any(i in negated for i in run)
        fit = "within" if k in free else "overlap"   # an exclusion drops any session touching it
        if k in free:
            free_days = sorted(set(days) | {x for d, _ in bound for x in d})
        elif is_neg and free_days and hours and not bound and not days and any(i in busy for i in run):
            # 我週五沒課但下午要打工: the busy afternoon is Friday's, not every day's (lead p8 LOW)
            bound, hours = [(free_days, h) for h in hours], []
        part: dict = {}
        if bound:
            part["slot"] = [{"weekday": list(d), "hour_range": list(h), "fit": fit} for d, h in bound]
        # the bound days also go to weekday on the must side: relaxing the slot keeps the day
        all_days = sorted(set(days) | (set() if is_neg else {x for d, _ in bound for x in d}))
        if all_days:
            part["weekday"] = all_days
        for h in hours:
            _union(part, {"hour_range": list(h)})
        _union(neg if is_neg else pos, part)
    if _EN.search(text):   # language keeps the clause rule: 不想修英文授課的 has the cue far from the word
        (neg if NEGATIVE.search(text) else pos)["course_lang"] = ["英文"]
    return pos, neg


def _union(dst: dict, src: dict) -> None:
    for dim, v in src.items():
        if dim == "weekday":
            dst[dim] = sorted(set(dst.get(dim, [])) | set(v))
        elif dim == "hour_range" and dim in dst:
            dst[dim] = [min(dst[dim][0], v[0]), max(dst[dim][1], v[1])]
        elif dim == "slot":   # alternatives: 二 34 跟四 34
            dst[dim] = dst.get(dim, []) + [x for x in v if x not in dst.get(dim, [])]
        else:
            dst[dim] = v


def _whole_days(must: dict) -> None:
    """A wanted day said without a time next to a slot (週二下午跟週四都可以, 週三下午或週五的課) gets a
    whole-day slot: slots are alternatives, and without it a Thursday-only course would fail them all
    (p16 MEDIUM-2)."""
    if "slot" not in must:
        return
    covered = {d for x in must["slot"] for d in x["weekday"]}
    rest = [d for d in must.get("weekday", []) if d not in covered]
    if rest:
        must["slot"] = must["slot"] + [{"weekday": rest, "hour_range": list(ALL_DAY), "fit": "overlap"}]


def _clause_before(q: str, pos: int) -> str:
    """The part of the clause holding position pos that comes before it."""
    starts = [m.end() for m in _CLAUSE.finditer(q, 0, pos)]
    return q[(starts[-1] if starts else 0):pos]


# ── a teacher's name is not a weekday or a time (pF on dbe3562, 2026/12/07) ─────
# 周一騰老師 was read as Monday plus 騰老師: the courses event sent 10 Monday courses for a teacher
# who does not exist. The name before 老師 / 教授 is blanked before the time rules read the sentence.
# Its length: up to three characters from a common surname (four with a compound surname); 周一 / 週一
# followed by a common surname is a weekday and that teacher (週一王老師), followed by anything else a
# name (周一騰老師, 週一騰老師: students write 周 for 週).
SURNAMES = frozenset("陳林黃張李王吳劉蔡楊許鄭謝郭洪曾邱廖賴徐周葉蘇莊江呂何羅高蕭潘簡朱鍾彭游詹胡施沈余趙盧梁顏柯"
                     "孫魏翁戴范宋方鄧杜傅侯曹溫薛丁馬蔣唐卓藍馮姚石董紀歐程連古汪湯姜田康鄒白涂尤巫韓龔嚴袁鐘黎金阮"
                     "陸倪夏童邵柳錢")
COMPOUND_SURNAMES = frozenset({"歐陽", "司馬", "諸葛", "上官", "司徒", "東方", "端木", "夏侯", "皇甫", "公孫",
                               "慕容", "鍾離", "長孫", "宇文", "令狐", "張簡", "范姜", "張廖"})
_TEACHER_TITLE = re.compile(r"副教授|助理教授|教授|老師|老师|講師")
_WEEKDAY_HEAD = re.compile(r"[周週][一二三四五六日天]")


def _name_start(q: str, end: int) -> int:
    """Where the name ending at `end` (just before a title) starts; `end` when there is none."""
    run = end
    while run > 0 and end - run < 4 and "\u4e00" <= q[run - 1] <= "\u9fff":
        run -= 1
    s = q[run:end]
    for n in (4, 3, 2):
        if len(s) < n:
            continue
        span = s[-n:]
        if n == 4:
            if span[:2] in COMPOUND_SURNAMES:
                return end - 4
            continue
        if _WEEKDAY_HEAD.match(span):
            if n == 3 and span[2] not in SURNAMES:
                return end - 3          # 周一騰老師
            continue                    # 週一王老師, 周一老師: the weekday stays
        if span[0] in SURNAMES:
            return end - n
    return end - 1 if s and s[-1] in SURNAMES else end


def _teacher_spans(q: str) -> list[tuple[int, int]]:
    return [(a, m.start()) for m in _TEACHER_TITLE.finditer(q) if (a := _name_start(q, m.start())) < m.start()]


def written_teacher(query: str, fragment: str) -> str:
    """The teacher's name as the student wrote it, the one holding `fragment` (周一騰 for e4b's 騰)."""
    q = query or ""
    return next((q[a:b] for a, b in _teacher_spans(q) if fragment and fragment in q[a:b]), "")


def _blank_teachers(q: str) -> str:
    for a, b in _teacher_spans(q):
        q = q[:a] + "Ｘ" * (b - a) + q[b:]
    return q


def extract(query: str) -> ConditionResult:
    q = _blank_teachers(query or "")
    must: dict = {}
    must_not: dict = {}
    for clause in _CLAUSE.split(q):
        pos, neg = _clause_slots(clause)
        _union(must, pos)
        _union(must_not, neg)
    _whole_days(must)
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
    # 通識 alone is its own dimension, relaxed after the time like lmt_kind (P0 follow-up (3)). With
    # another kind word (選修或通識) it stays in kind, so either one matches (p16 MEDIUM-2).
    if kinds == ["通識"]:
        must["kind_ge"] = kinds
        kinds = []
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
        if "slot" in rl:   # the rules bound a day to a time; a loose time from the planner would add a second one
            out.pop("hour_range", None)
        for d, v in rl.items():
            if d == "kind" and policy == "rules" and "kind" in out:
                out["kind"] = list(dict.fromkeys(out["kind"] + v))
            else:
                out[d] = v
        return out

    return ConditionResult(must=side(llm.must, rules.must), must_not=side(llm.must_not, rules.must_not),
                           should=dict(llm.should))
