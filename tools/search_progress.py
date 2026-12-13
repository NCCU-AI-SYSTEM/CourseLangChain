"""The course search's progress event: what the planner and rules read, and how many courses each step leaves.

retrieve_tool sends it with LangChain's dispatch_custom_event; main.py's astream turns the custom event
into the SSE side-channel event {"type": "search", ...} (format in main.py's astream docstring).
Built from the search result only (plan and SearchDiag): no extra LLM or database call. Display only:
a failure here is logged and the search answers as before.
"""
from __future__ import annotations

import logging

from langchain_core.callbacks import dispatch_custom_event

logger = logging.getLogger(__name__)

# The custom events' names; main.py matches on them.
SEARCH_EVENT = "course_search"
PLAN_EVENT = "course_plan"   # {"text": what the search is about to look for}, after the planner, before the search

_HARD_TEXT = {"identity": "扣掉身分不能修的課", "named_teacher": "限指名的老師",
              "eligibility": "扣掉已修過、衝堂或年級不符的課"}
_TEXT_MAX = 40


def _short(text: str) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= _TEXT_MAX else text[: _TEXT_MAX - 1] + "…"


def _covered_by_slot(dims: list[str]) -> set[str]:
    """The rules give a weekday-bound time as slot and also as weekday (and hour_range); slot says both, so
    the display shows it once (星期三 13–18 點, not 星期三 then 星期三 13–18 點)."""
    return {"weekday", "hour_range"} if "slot" in dims else set()


def _label(dim: str) -> str:
    from tools.retrieve import _RELAX_ZH

    return "評量" if dim == "assessment" else _RELAX_ZH.get(dim, "其他條件")


def _conditions(plan) -> list[dict]:
    """What was read from the sentence, as {label, text}: the rule conditions, then the planner's fields."""
    from tools.retrieve import _ASPECT_ZH, _WANT_ZH, _dim_want

    if plan is None:
        return []
    out = []
    dims = list(dict.fromkeys([*plan.cond.must, *plan.cond.must_not]))
    dims = [d for d in dims if d not in _covered_by_slot(dims)]
    if plan.assess_must or plan.assess_not:
        dims.append("assessment")
    for dim in dims:
        text = _dim_want(plan, dim)
        if text:
            out.append({"label": _label(dim), "text": _short(text)})
    if plan.need:
        out.append({"label": "主題", "text": _short(plan.need)})
    if plan.named_course:
        out.append({"label": "指名課程", "text": _short(plan.named_course)})
    if plan.named_teacher:
        out.append({"label": "老師", "text": _short(plan.named_teacher)})
    if plan.prefs:
        out.append({"label": "偏好", "text": "、".join(
            f"{_ASPECT_ZH.get(p['aspect'], '其他')}{_WANT_ZH.get(p['want'], '')}" for p in plan.prefs)})
    return out


def _funnel(plan, diag) -> list[dict]:
    """All courses, each hard filter, then each condition one after another, as {text, left}."""
    from tools.retrieve import _dim_want

    if diag is None or not diag.total:
        return []
    out = [{"text": "全部課程", "left": diag.total}]
    out += [{"text": _HARD_TEXT.get(name, "其他限制"), "left": n} for name, n in diag.hard]
    if diag.scope is not None and plan is not None and plan.named_course:
        out.append({"text": f"指名課程 {_short(plan.named_course)}", "left": diag.scope})
    covered = _covered_by_slot([d for d, _ in diag.funnel])
    for dim, n in diag.funnel:
        if dim in covered:
            continue
        out.append({"text": _short(_dim_want(plan, dim)) or _label(dim), "left": n})
    return out


def _rank(plan) -> str:
    if plan is None:
        return "依相關程度排序"
    if plan.named_course and not plan.need:
        text = f"指名的 {_short(plan.named_course)} 排最前面"
    elif plan.need:
        text = f"依主題「{_short(plan.need)}」排序"
    else:
        text = "依相關程度排序"
    return text + ("，再依偏好調整" if plan.prefs else "")


def search_event(result, top_k: int) -> dict:
    """The progress event's payload (without type) for one search result."""
    plan, diag = result.plan, getattr(result, "diag", None)
    relaxed = [{"label": _label(dim), "left": n} for dim, n in (diag.steps if diag else [])]
    return {"conditions": _conditions(plan), "funnel": _funnel(plan, diag), "relaxed": relaxed,
            "rank": _rank(plan), "shown": len(result.hits[:top_k])}


def emit_plan(plan) -> None:
    """The planner has read the sentence: one sentence on what is being looked for (agents.progress_phrases)."""
    from agents.progress_phrases import plan_sentence
    from tools.retrieve import _dim_want

    try:
        text = plan_sentence(plan, _dim_want)
    except Exception as e:  # noqa: BLE001 - display only
        logger.warning("plan progress event skipped (bug, %s)", type(e).__name__)
        return
    try:
        dispatch_custom_event(PLAN_EVENT, {"text": text})
    except RuntimeError:
        logger.debug("plan progress event: no run to send it to")


def emit(result, top_k: int) -> None:
    """Send the event to the current run's listeners; nothing when the search runs outside a LangChain run.

    The run comes from LangChain's context, not from the tool's config argument: a tool called on its own
    gets the caller's config there, which has no parent run (ToolNode and astream_events copy the context
    into the tool's thread, so the search's thread sees the tool run)."""
    try:
        payload = search_event(result, top_k)
    except Exception as e:  # noqa: BLE001 - display only
        logger.warning("search progress event skipped (bug, %s)", type(e).__name__)
        return
    try:
        dispatch_custom_event(SEARCH_EVENT, payload)
    except RuntimeError:   # no parent run (the tool called directly, as in the tests)
        logger.debug("search progress event: no run to send it to")
