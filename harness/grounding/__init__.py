"""L3 的一部分:回覆的課號與課程屬性要對得上工具輸出(P0-6)。

公開介面:
- `build_evidence(thread_outputs, turn_outputs, user_input)` → `Evidence`
- `ground_answer(answer, evidence)` → `GroundingResult(output, status, issues, ...)`
- `register_evidence_extractor(tool_name, fn)`:各工具在自己的模組裡登記

呼叫點在 main.py 的 `_finalize_answer`,串流與非串流兩條路徑共用。
"""
from .check import FALLBACK_HEADER, SAFE_FALLBACK_MSG, GroundingResult, Issue, ground_answer
from .claims import COURSE_ID_IN_TEXT, extract_course_ids, extract_subject_codes, parse_detail_blocks, parse_tables
from .evidence import (
    CourseFact,
    Evidence,
    build_evidence,
    human_texts,
    is_external_source,
    register_evidence_extractor,
    register_external_source,
    table_facts,
    tool_outputs_from_messages,
)

__all__ = [
    "COURSE_ID_IN_TEXT",
    "FALLBACK_HEADER",
    "SAFE_FALLBACK_MSG",
    "CourseFact",
    "Evidence",
    "GroundingResult",
    "Issue",
    "build_evidence",
    "extract_course_ids",
    "extract_subject_codes",
    "ground_answer",
    "parse_detail_blocks",
    "parse_tables",
    "register_evidence_extractor",
    "register_external_source",
    "is_external_source",
    "table_facts",
    "tool_outputs_from_messages",
    "human_texts",
]
