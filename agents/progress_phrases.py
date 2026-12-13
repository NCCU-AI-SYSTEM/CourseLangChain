"""Progress sentences that read like a person at work: 正在找機器學習相關的課, 正在查統計學這門課的評分方式.

Built from templates only (no LLM): the arguments the Brain gave the tool, the course names already in
this answer, and the planner's structured reading of the sentence (topic, named course and teacher,
intents, conditions). Each tool has two or three wordings; `n` (which tool call of the answer this is)
picks one, so the lines vary without being random. Every sentence says only what the tool really does:
retrieve reads the sentence, then searches; course_info reads course data; schedule combines the given
candidates. Tool names, ids and English never reach the student.
"""
from __future__ import annotations

import re
from typing import Any
import zlib

_NAME_MAX = 16
_LIST_MAX = 2   # course names shown before 等 N 門


def pick(options: list[str], n: int) -> str:
    return options[n % len(options)]


def _clip(text: str, n: int = _NAME_MAX) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def split_ids(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    return [v for v in re.split(r"[,，、\s]+", str(value or "")) if v]


def _courses(ids: list[str], names: dict[str, str]) -> str:
    """「統計學」 / 「統計學」、「會計學」 / 「統計學」、「會計學」等 5 門 / 3 門課 (no names known)."""
    known = [f"「{_clip(names[i])}」" for i in ids if names.get(i)]
    if not known:
        return f"{len(ids)} 門課" if len(ids) > 1 else "這門課"
    head = "、".join(dict.fromkeys(known[:_LIST_MAX]))
    return head + (f"等 {len(ids)} 門課" if len(ids) > _LIST_MAX else "")


# ── retrieve_tool: before the planner answers, then with its reading ──────────

READING = ["正在讀懂你想找什麼樣的課…", "正在把你的需求拆成搜尋條件…", "先弄清楚你要的條件，再去找課…"]


def retrieve_start(n: int) -> str:
    return pick(READING, n)


def _conds(plan, dim_want) -> str:
    """星期三、13–18 點、英語授課: the rule conditions in the order a student says them."""
    from course_search.pipeline import FUNNEL_ORDER

    dims = list(dict.fromkeys([*plan.cond.must, *plan.cond.must_not]))
    order = [d for d in FUNNEL_ORDER if d in dims] + [d for d in dims if d not in FUNNEL_ORDER]
    if plan.assess_must or plan.assess_not:
        order.append("assessment")
    parts = []
    for d in order:
        try:
            text = dim_want(plan, d)
        except Exception:  # noqa: BLE001 - a condition we cannot word is left out of the sentence
            text = ""
        if text:
            parts.append(_clip(text, 20))
    return "、".join(parts[:4])


def plan_sentence(plan, dim_want) -> str:
    """What the search is about to look for, from the planner's reading. dim_want: tools.retrieve._dim_want."""
    if plan is None:
        return "正在依你的條件找課…"
    seed = zlib.crc32(f"{plan.need}|{plan.named_course}|{plan.named_teacher}".encode())
    conds = _conds(plan, dim_want)
    of = f"{conds}的" if conds else ""
    teacher = _clip(plan.named_teacher or "")
    if plan.named_course:
        c = f"「{_clip(plan.named_course)}」" + (f"（{teacher}老師）" if teacher else "")
        return pick([f"正在查{c}這門課…", f"正在翻{c}的開課資料…", f"正在找{c}這學期開在哪些時段…"], seed)
    if teacher and not plan.need:
        return pick([f"正在找{teacher}老師這學期開的{conds + '的' if conds else ''}課…",
                     f"正在翻{teacher}老師的開課清單…"], seed)
    need = _clip(plan.need or "")
    who = f"{teacher}老師開的" if teacher else ""
    if need:
        return pick([f"正在找{of}{who}{need}相關的課…", f"正在翻{of}{who}和{need}有關的課…",
                     f"正在從這學期的課裡挑出{of}{who}{need}課程…"], seed)
    if conds:
        return pick([f"正在找{conds}的課…", f"正在把{conds}的課一門門篩出來…"], seed)
    return "正在依你的條件找課…"


# ── other course tools ──────────────────────────────────────────────────────

_FIELD_ZH = {"basic": "基本資料", "grading": "評分方式", "teaching": "上課方式", "restrictions": "修課限制",
             "aspects": "負擔和難度", "weekly": "每週主題", "ai_policy": "AI 使用規定", "objective": "課程目標",
             "content": "教學內容", "textbook": "教科書", "evaluation": "評分方式", "note": "備註",
             "info": "異動資訊"}


def _fields(value: object) -> str:
    wanted = [f.strip().lower() for f in re.split(r"[,，、\s]+", str(value or "")) if f.strip()]
    words = list(dict.fromkeys(_FIELD_ZH[f] for f in wanted if f in _FIELD_ZH and f != "basic"))
    return "、".join(words[:3]) if words else "細節"


def course_info(args: dict, names: dict[str, str], n: int) -> str:
    ids = split_ids(args.get("course_ids"))
    what, courses = _fields(args.get("fields")), _courses(ids, names)
    if len(ids) > 1:
        return pick([f"正在比較{courses}的{what}…", f"正在一門一門看{courses}的{what}…"], n)
    return pick([f"正在查{courses}的{what}…", f"正在翻{courses}的{what}…",
                 f"正在讀{courses}的課程資料，看{what}…"], n)


def _credits(lo: Any, hi: Any) -> str:
    try:
        lo_f, hi_f = float(lo or 0), float(hi or 99)
    except (TypeError, ValueError):
        return ""
    if lo_f > 0 and hi_f < 99:
        return f"{lo_f:g}–{hi_f:g} 學分"
    if lo_f > 0:
        return f"至少 {lo_f:g} 學分"
    if hi_f < 99:
        return f"最多 {hi_f:g} 學分"
    return ""


def schedule(args: dict, n: int) -> str:
    k = len(split_ids(args.get("course_ids")))
    days = [d for d in re.split(r"[,，、\s]+", str(args.get("avoid_weekdays") or "")) if d]
    rules = [x for x in (_credits(args.get("min_credits"), args.get("max_credits")),
                         ("避開星期" + "、".join(days)) if days else "") if x]
    extra = f"（{'、'.join(rules)}）" if rules else ""
    pool = f"{k} 門候選課" if k else "候選課"
    return pick([f"正在比對{pool}的上課時間，找不衝堂的組合{extra}…",
                 f"正在把{pool}拼成不衝堂的課表{extra}…",
                 f"正在一格一格排{pool}，看哪些能湊在一起{extra}…"], n)


def my_schedule(args: dict, names: dict[str, str], n: int) -> str:
    action = str(args.get("action") or "view").strip().lower()
    cid = str(args.get("course_id") or "").strip()
    course = f"「{_clip(names[cid])}」" if names.get(cid) else "這門課"
    if action == "add":
        return pick([f"正在把{course}加進你的課表，順便檢查有沒有衝堂…", f"正在幫你把{course}排進課表…"], n)
    if action == "remove":
        return pick([f"正在把{course}從你的課表拿掉…", f"正在從課表移除{course}…"], n)
    if action == "clear":
        return "正在清空你的課表…"
    return pick(["正在看你目前排了哪些課…", "正在打開你的課表看看…"], n)


def preference(args: dict, n: int) -> str:
    name = _clip(args.get("course_name") or "")
    teacher = _clip(args.get("teacher") or "")
    c = (f"「{name}」" if name else "這門課") + (f"（{teacher}老師）" if teacher else "")
    try:
        rank = int(args.get("rank") or 0)
    except (TypeError, ValueError):
        rank = 0
    if rank > 0:
        return pick([f"正在查{c}排第 {rank} 志願選不選得上…", f"正在翻{c}歷年的分發結果，看排第 {rank} 有沒有機會…"], n)
    return pick([f"正在查{c}歷年的志願序資料…", f"正在看{c}以前要排第幾志願才選得上…"], n)


def profile(n: int) -> str:
    return pick(["正在讀你的修課紀錄…", "正在看你修過哪些課…"], n)
