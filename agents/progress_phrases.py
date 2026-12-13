"""Progress sentences that read like a person at work: 正在找機器學習相關的課, 正在查「統計學」的評分方式.

Built from templates only (no LLM): the arguments the Brain gave the tool, the course names already in
this answer, and the planner's structured reading of the sentence (topic, named course and teacher,
conditions). Each tool has two or three wordings; `n` (which tool call of the answer this is) picks one,
so the lines vary without being random. Every sentence says only what the tool really does: retrieve
reads the sentence, then searches; course_info reads course data; schedule combines the given candidates
in one go; preference_order reads past ranking data. Tool names, ids and English never reach the student:
arguments that look like codes are replaced by a generic word.
"""
from __future__ import annotations

import math
import re
import zlib
from typing import Any

_NAME_MAX = 16
_LIST_MAX = 2      # course names shown before 等 N 門課
_IDS_MAX = 10      # course_info_tool reads at most this many (tools/course_info_core.MAX_IDS)
_SPLIT = re.compile(r"[,，、;；\s]+")   # as tools/course_info_core splits course ids
_CODE = re.compile(r"[A-Za-z_]{3,}|\d{9,}|[<>{}`\[\]=|]")
_TITLE = re.compile(r"(?:副教授|助理教授|教授|老師|老师|助教|講師|博士|先生|小姐|女士)+$")
_DAYS = "一二三四五六日"


def pick(options: list[str], n: int) -> str:
    return options[n % len(options)]


def _clip(text: str, n: int = _NAME_MAX) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _plain(text: object) -> str:
    """A name from the Brain or the planner, or "" when it looks like a code (英文、課號、標記)."""
    text = _clip(str(text or "").strip())
    return "" if not text or _CODE.search(text) else text


def _space(text: str) -> str:
    """正在比較 2 門課: a space before a number, none before Chinese."""
    return f" {text}" if text[:1].isdigit() else text


def _int(value: Any) -> int:
    try:
        f = float(value or 0)
        return int(f) if math.isfinite(f) else 0
    except (TypeError, ValueError):
        return 0


def split_ids(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [v for v in _SPLIT.split(str(value or "")) if v]


def teachers(value: object) -> str:
    """王小明老師、李大華老師: titles the planner kept are dropped first, then 老師 added to each."""
    out: list[str] = []
    for t in re.split(r"[,，、/／\s]+|和|跟", str(value or "")):
        t = _plain(_TITLE.sub("", t.strip()))
        if t and t not in out:
            out.append(t)
    return "、".join(f"{t}老師" for t in out[:2])


def _courses(ids: list[str], names: dict[str, str]) -> str:
    """「統計學」 / 「統計學」、「會計學」 / 「統計學」等 3 門課 / 3 門課 (no names known) / 這門課."""
    ids = [i for i in dict.fromkeys(ids) if i][:_IDS_MAX]
    shown = list(dict.fromkeys(f"「{n}」" for n in (_plain(names.get(i)) for i in ids) if n))[:_LIST_MAX]
    if len(ids) <= 1:
        return shown[0] if shown else "這門課"
    if not shown:
        return f"{len(ids)} 門課"
    head = "、".join(shown)
    return head if len(shown) == len(ids) else f"{head}等 {len(ids)} 門課"


# ── retrieve_tool: before the planner answers, then with its reading ──────────

READING = ["正在讀懂你想找什麼樣的課…", "正在把你的需求拆成搜尋條件…", "先弄清楚你要的條件，再去找課…"]


def retrieve_start(n: int, query: object = "", dim_want=None) -> str:
    """The first line of a course search, before the planner answers (it takes seconds): the conditions
    the rules already read from the sentence (course_search.slots, no LLM), or a general line."""
    conds = ""
    if query and dim_want is not None:
        try:
            from course_search.condition_result import ConditionResult
            from course_search.planner import Plan, with_assessment
            from course_search.slots import extract

            text = str(query)
            r = extract(text)
            plan = with_assessment(Plan(cond=ConditionResult(must=dict(r.must), must_not=dict(r.must_not))), text)
            conds = _conds(plan, dim_want)
        except Exception:  # noqa: BLE001 - display only: the general line instead
            conds = ""
    if not conds:
        return pick(READING, n)
    you = "你" if conds.startswith(("要", "不要")) else "你要"     # 你要有小考, not 你要要有小考
    these = "這些條件" if "、" in conds else "這個條件"
    return pick([f"先抓到{you}{conds}的課，正在讀懂其他需求…",
                 f"看到{conds}{these}了，正在讀懂其他需求…",
                 f"條件先記下：{conds}，接著讀懂你想找什麼課…"], n)


def _conds(plan, dim_want) -> str:
    """星期三 13–18 點、英語授課: the rule conditions in the order a student says them. A slot already
    says the weekday and the hours, so those are not repeated; the department goes elsewhere (_unit)."""
    from course_search.pipeline import FUNNEL_ORDER

    dims = list(dict.fromkeys([*plan.cond.must, *plan.cond.must_not]))
    if "slot" in dims:
        dims = [d for d in dims if d not in ("weekday", "hour_range")]
    dims = [d for d in dims if d != "unit"]
    order = [d for d in FUNNEL_ORDER if d in dims] + [d for d in dims if d not in FUNNEL_ORDER]
    if plan.assess_must or plan.assess_not:
        order.append("assessment")
    parts: list[str] = []
    for d in order:
        try:
            text = dim_want(plan, d)
        except Exception:  # noqa: BLE001 - a condition we cannot word is left out of the sentence
            text = ""
        text = _clip(re.sub(r"避開 (?=\D)", "避開", text or ""), 20)   # 避開星期五, 避開 8–9 點
        if text and not _CODE.search(text) and text not in parts:
            parts.append(text)
    return "、".join(parts[:4])


def _unit(plan) -> str:
    """法律系開的: the department the student asked for (must only)."""
    units = [u for u in (_plain(x) for x in (plan.cond.must.get("unit") or [])) if u][:2]
    named = [u if re.search(r"(系|所|學程|中心|院)$", u) else u + "系" for u in units]
    return ("或".join(named) + "開的") if named else ""


def plan_sentence(plan, dim_want) -> str:
    """What the search is about to look for, from the planner's reading. dim_want: tools.retrieve._dim_want."""
    if plan is None:
        return "正在依你的條件找課…"
    seed = zlib.crc32(f"{plan.need}|{plan.named_course}|{plan.named_teacher}".encode())
    conds = _conds(plan, dim_want)
    of = f"{conds}的" if conds else ""
    teacher = teachers(plan.named_teacher)
    course = _plain(plan.named_course)
    if course:
        c = f"「{course}」" + (f"（{teacher}）" if teacher else "")
        return pick([f"正在查{c}這門課…", f"正在翻{c}的開課資料…", f"正在找{c}這學期開在哪些時段…"], seed)
    need = _plain(plan.need)
    who = f"{teacher}開的" if teacher else _unit(plan)
    if teacher and not need:
        return pick([f"正在找{teacher}這學期開的{of}課…", f"正在翻{teacher}的開課清單…"], seed)
    if need:
        return pick([f"正在找{of}{who}{need}相關的課…", f"正在翻{of}{who}{need}課程…",
                     f"正在從這學期的課裡挑出{of}{who}{need}課程…"], seed)
    if who or conds:
        return pick([f"正在找{of}{who}課…", f"正在把{of}{who}課一門門篩出來…"], seed)
    return "正在依你的條件找課…"


# ── other course tools ──────────────────────────────────────────────────────

_FIELD_ZH = {"basic": "基本資料", "grading": "評分方式", "teaching": "上課方式", "restrictions": "修課限制",
             "aspects": "負擔和難度", "weekly": "每週主題", "ai_policy": "AI 使用規定", "objective": "課程目標",
             "content": "教學內容", "textbook": "教科書", "evaluation": "評分方式", "note": "備註",
             "info": "異動資訊"}


def _fields(value: object) -> str:
    wanted = [f.strip().lower() for f in _SPLIT.split(str(value or "")) if f.strip()]
    words = list(dict.fromkeys(_FIELD_ZH[f] for f in wanted if f in _FIELD_ZH and f != "basic"))
    return "、".join(words[:3]) if words else "細節"


def course_info(args: dict, names: dict[str, str], n: int) -> str:
    ids = split_ids(args.get("course_ids"))
    what, courses = _fields(args.get("fields")), _space(_courses(ids, names))
    if len(set(ids)) > 1:
        return pick([f"正在比較{courses}的{what}…", f"正在一門一門看{courses}的{what}…"], n)
    return pick([f"正在查{courses}的{what}…", f"正在翻{courses}的{what}…",
                 f"正在讀{courses}的課程資料，看{what}…"], n)


def _credits(lo: Any, hi: Any) -> str:
    try:
        lo_f, hi_f = float(lo or 0), float(hi or 99)
    except (TypeError, ValueError):
        return ""
    if not (math.isfinite(lo_f) and math.isfinite(hi_f)):
        return ""
    if lo_f > 0 and lo_f == hi_f:
        return f"剛好 {lo_f:g} 學分"
    if lo_f > 0 and hi_f < 99:
        return f"{lo_f:g}–{hi_f:g} 學分"
    if lo_f > 0:
        return f"至少 {lo_f:g} 學分"
    if 0 < hi_f < 99:
        return f"最多 {hi_f:g} 學分"
    return ""


def _weekdays(value: object) -> str:
    """星期五 / 星期一、五 from 五, 週五, 5, 一,五; anything else (Fri) is dropped."""
    days: list[str] = []
    for ch in str(value or ""):
        d = _DAYS[int(ch) - 1] if ch in "1234567" else ("日" if ch == "天" else ch)
        if d in _DAYS and d not in days:
            days.append(d)
    return ("星期" + "、".join(days)) if days else ""


def schedule(args: dict, n: int) -> str:
    k = len(split_ids(args.get("course_ids")))
    days = _weekdays(args.get("avoid_weekdays"))
    rules = [x for x in (_credits(args.get("min_credits"), args.get("max_credits")), f"避開{days}" if days else "") if x]
    extra = f"（{'、'.join(rules)}）" if rules else ""
    pool = f" {k} 門候選課" if k else "候選課"
    return pick([f"正在比對{pool}的上課時間，找不衝堂的組合{extra}…",
                 f"正在把{pool}拼成不衝堂的課表{extra}…",
                 f"正在一格一格排{pool}，看哪些能湊在一起{extra}…"], n)


def my_schedule(args: dict, names: dict[str, str], n: int) -> str:
    action = str(args.get("action") or "view").strip().lower()
    course = _courses([str(args.get("course_id") or "").strip()], names)
    if action == "add":
        return pick([f"正在把{course}加進你的課表，順便檢查有沒有衝堂…", f"正在幫你把{course}排進課表…"], n)
    if action == "remove":
        return pick([f"正在把{course}從你的課表拿掉…", f"正在從課表移除{course}…"], n)
    if action == "clear":
        return "正在清空你的課表…"
    return pick(["正在看你目前排了哪些課…", "正在打開你的課表看看…"], n)


def preference(args: dict, names: dict[str, str], n: int) -> str:
    name = _plain(args.get("course_name")) or _plain(names.get(str(args.get("course_id") or "").strip()))
    teacher = teachers(args.get("teacher"))
    c = (f"「{name}」" if name else "這門課") + (f"（{teacher}）" if teacher else "")
    rank = _int(args.get("rank"))
    if 0 < rank <= 100:
        return pick([f"正在查{c}排第 {rank} 志願選不選得上…", f"正在翻{c}以前的志願序資料，看排第 {rank} 有沒有機會…"], n)
    return pick([f"正在查{c}以前的志願序資料…", f"正在看{c}以前要排第幾志願才選得上…"], n)


def profile(n: int) -> str:
    return pick(["正在讀你的修課紀錄…", "正在看你修過哪些課…"], n)
