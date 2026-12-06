"""證據集:對話裡工具輸出過的課號與課程屬性。

各工具在自己的模組裡 `register_evidence_extractor(tool_name, fn)`,fn 把工具輸出文字
轉成 `CourseFact` 清單,沿用 `register_validator` / `register_tool` 的登記慣例。
沒登記 extractor 的工具(志願序、成績單、MCP)只貢獻課號,不貢獻屬性。

範圍(總控 2026/12/06 決定):課號以整個 thread 的工具輸出為準,多輪追問時模型
引用前幾輪查到的課不算捏造;保守回覆只用本輪(`recent`)的查詢結果。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Iterable

from .claims import COURSE_ID_IN_TEXT, extract_course_ids, extract_subject_codes, parse_tables

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CourseFact:
    name: str
    course_id: str | None = None
    teacher: str | None = None
    time: str | None = None
    credits: str | None = None
    # 同一門課有多筆事實時,更正用 rank 小的(結構化程度高):retrieve 0、course_detail 1、
    # 表格類 2、前提檢查與只有課名的 9。
    rank: int = 0


@dataclass(frozen=True)
class Evidence:
    ids: frozenset[str]
    facts: tuple[CourseFact, ...]
    recent: tuple[CourseFact, ...] = ()
    user_ids: frozenset[str] = frozenset()  # 使用者自己打的課號(13 或 9 碼):放行,也不查當期資料庫
    # 只出現在工具文字裡、沒有被 extractor 解析成事實的課號:錯誤訊息的回顯(「找不到 course_id=X」)、
    # 規劃器解讀行、沒登記 extractor 的工具。要當期資料庫查得到才放行,查詢失敗就不放行。
    echo_ids: frozenset[str] = frozenset()
    # 外部 MCP 工具(目前只有 Moodle)輸出裡的課號(13 與 9 碼):使用者自己的修課資料,可能是往期的課,
    # 放行、不查當期資料庫。它們不是推薦,也不當課程事實。
    external_ids: frozenset[str] = frozenset()

    @property
    def codes(self) -> frozenset[str]:
        """證據裡的 9 碼科目代號:13 碼課號的後 9 碼,加上本來就是 9 碼的(成績單、使用者輸入)。"""
        ids = set(self.ids) | {f.course_id for f in self.facts if f.course_id}
        return frozenset(i[4:] if len(i) == 13 else i for i in ids if len(i) in (9, 13))


Extractor = Callable[[str], list[CourseFact]]
ToolOutput = tuple[str, str]  # (工具名, 輸出文字)
_EXTRACTORS: dict[str, Extractor] = {}
_EXTERNAL: set[str] = set()


def register_evidence_extractor(tool_name: str, fn: Extractor) -> None:
    _EXTRACTORS[tool_name] = fn


def register_external_source(tool_name: str) -> None:
    """外部 MCP 工具(tools/mcp_tools._wrap 包裝時登記)。輸出裡的課號進 `external_ids`。"""
    _EXTERNAL.add(tool_name)


def is_external_source(tool_name: str) -> bool:
    return tool_name in _EXTERNAL


def table_facts(text: str) -> list[CourseFact]:
    """給 extractor 用:把工具輸出裡的課程表格(與回覆用同一套表頭規則)轉成事實。"""

    def cell(row, idx: int | None) -> str | None:
        return row.cells[idx] if idx is not None and idx < len(row.cells) else None

    out: list[CourseFact] = []
    for row in (r for r in parse_tables(text) if not r.columns.needs_proof):
        cid = cell(row, row.columns.course_id)
        out.append(CourseFact(
            name=row.cells[row.columns.name],
            course_id=cid.upper() if cid and COURSE_ID_IN_TEXT.fullmatch(cid) else None,
            teacher=cell(row, row.columns.teacher),
            time=cell(row, row.columns.time),
            credits=cell(row, row.columns.credits),
            rank=2,
        ))
    return out


def _facts(outputs: Iterable[ToolOutput]) -> tuple[CourseFact, ...]:
    seen: dict[CourseFact, None] = {}
    for name, text in outputs:
        fn = _EXTRACTORS.get(name)
        if fn is None:
            continue
        try:
            for fact in fn(text or ""):
                seen.setdefault(fact, None)
        except Exception:  # noqa: BLE001 — 解析失敗只是證據變少,回覆會被更嚴格地處理
            logger.exception("evidence extractor %r failed", name)
    return tuple(seen)


def build_evidence(
    thread_outputs: Iterable[ToolOutput],
    turn_outputs: Iterable[ToolOutput],
    user_input: str = "",
) -> Evidence:
    """thread_outputs:整個對話的工具輸出(含本輪);turn_outputs:本輪的;
    user_input:這個對話裡使用者說過的話(多輪時把每一輪接起來),其中的課號放行。"""
    thread = list(thread_outputs)
    facts = _facts(thread)
    user_ids = frozenset(extract_course_ids(user_input) + extract_subject_codes(user_input, strict=False))
    ids = frozenset({f.course_id for f in facts if f.course_id and len(f.course_id) == 13} | user_ids)
    external = {c for name, text in thread if name in _EXTERNAL
                for c in extract_course_ids(text or "") + extract_subject_codes(text or "", strict=False)}
    echo = {cid for name, text in thread if name not in _EXTERNAL for cid in extract_course_ids(text or "")}
    return Evidence(ids=ids, facts=facts, recent=_facts(turn_outputs), user_ids=user_ids,
                    echo_ids=frozenset(echo - ids - external), external_ids=frozenset(external))


def _content_text(content: object) -> str:
    if isinstance(content, list):  # 有些 provider 回結構化 content
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content or "")


def tool_outputs_from_messages(messages: Iterable[object]) -> tuple[list[ToolOutput], list[ToolOutput]]:
    """從 LangGraph 的 messages 取出 (整個 thread 的工具輸出, 最後一則使用者訊息之後的)。"""
    thread: list[ToolOutput] = []
    turn_start = 0
    for m in messages:
        kind = getattr(m, "type", None)
        if kind == "human":
            turn_start = len(thread)
        elif kind == "tool":
            thread.append((getattr(m, "name", None) or "", _content_text(getattr(m, "content", ""))))
    return thread, thread[turn_start:]


def human_texts(messages: Iterable[object]) -> list[str]:
    """對話裡使用者說過的話(依序)。使用者在前幾輪打的課號,之後的回覆引用也要放行。"""
    return [_content_text(getattr(m, "content", "")) for m in messages if getattr(m, "type", None) == "human"]
