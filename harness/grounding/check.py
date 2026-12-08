"""`ground_answer`:把回覆裡的課號、表格列、詳情條列跟證據比對,就地更正或整段換掉。

處理順序(P0-6 計畫 §4):
1. 表格列或詳情條列的課存在、但時間/學分/老師錯 → 換成證據的值(status=corrected)。
2. 表格列的課不存在,或同名多班無法判定 → 刪掉那一列(corrected)。
3. 下列任一成立就整段換成保守回覆(status=replaced):
   - 出現證據裡沒有的課號(散文裡的捏造課號無法只刪一個字串),或當期資料庫查不到的課號;
   - 詳情條列的課對不上;
   - 表格刪到一列不剩,或刪掉超過一半(回覆主體不可信);
   - 有刪列,而表格以外有彙總學分或上課日的句子(排課方案標題),刪列後會前後矛盾。
   保守回覆用本輪查到的課渲染表格;本輪沒有查到課就回通用的抱歉句。

不呼叫 LLM、不 raise 以外的副作用;例外交給呼叫端 fail closed。
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Literal

from . import normalize as nz
from .claims import DetailBlock, TableRow, extract_course_ids, extract_subject_codes, parse_detail_blocks, parse_tables
from .evidence import CourseFact, Evidence
from .match import Fields, corrections, first_id, issue_codes, match, name_matches

logger = logging.getLogger(__name__)

# 回傳 ids 中確實存在於當期(contract.yaml 的學年學期)的課號;資料庫錯誤時 raise。
ExistingIds = Callable[[list[str]], set[str]]

SAFE_FALLBACK_MSG = "抱歉,這次的回覆沒有通過課程資料核對,請換個問法再試一次。"
FALLBACK_HEADER = "以下是依課程資料庫整理的查詢結果。"
FALLBACK_MAX_ROWS = 10

# 表格以外對整張表的彙總。刪掉一列後這些數字就跟表格對不上,不能只刪列(審查 p16 MEDIUM-1)。
# 兩類:彙總詞加數字(數字在前在後都算)、`上課日:`、`每週上課N天`;以及標題行(`#`、`**`、`方案` 開頭)
# 裡的「N 學分」或星期,涵蓋模型改寫過的「方案 A(11 學分,含週四)」。單獨的「共」(機器學習共 3 學分)
# 與單獨的「上課日」(散文、表頭欄名)不算。
_CREDITS = r"\d+(?:\.\d+)?\s*學分"
_SUMMARY_TOTAL = re.compile(
    rf"(?:總計|合計|總共|一共|共計|總學分|學分合計|學分總計)[^\n|]{{0,8}}?(?:{_CREDITS}|\d+(?:\.\d+)?)"
    r"|上課日\s*[:：]|每週(?:要)?上課\s*\S?\s*天"
)
_SUMMARY_HEADING = re.compile(rf"^\s*(?:#|\*\*|方案).*(?:{_CREDITS}|週[一二三四五六日]|上課日)")

Status = Literal["ok", "corrected", "replaced"]


@dataclass(frozen=True)
class Issue:
    code: str  # unknown_course_id / course_id_not_in_term / unknown_course / ambiguous_course / time_mismatch / credits_mismatch / teacher_mismatch
    course: str  # 課名或課號;不含使用者問句


@dataclass(frozen=True)
class GroundingResult:
    output: str
    status: Status
    issues: tuple[Issue, ...] = ()
    rows_total: int = 0
    rows_dropped: int = 0


def _row_fields(row: TableRow) -> Fields:
    c, cols = row.cells, row.columns

    def cell(idx: int | None) -> str | None:
        return c[idx] if idx is not None and idx < len(c) else None

    name = c[cols.name]
    # 沒有課號欄時,課名儲存格裡的課號(「機器學習(1151703001001)」)也算這一列的課號
    cid = first_id(cell(cols.course_id)) if cols.course_id is not None else first_id(name)
    return Fields(name, cell(cols.teacher), cell(cols.time), cell(cols.credits), cid)


def _rewrite_row(row: TableRow, fixes: dict[str, str]) -> str:
    cells = list(row.cells)
    for attr, value in fixes.items():
        idx = getattr(row.columns, attr)
        if idx is not None:  # 課號寫在課名儲存格裡時沒有課號欄,改課名就一併蓋掉
            cells[idx] = value
    return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"


def _current_term(ev: Evidence) -> str | None:
    """本學期代碼(1151),取自推薦類事實的課號前 4 碼。"""
    terms = Counter(f.course_id[:4] for f in ev.facts if f.rank < 9 and f.course_id and len(f.course_id) == 13)
    return terms.most_common(1)[0][0] if terms else None


def _term_key(cell: str) -> str:
    return re.sub(r"\D", "", cell or "")  # 115-1、1151、115學年第1學期 → 1151


def _looks_recommended(rows: list[TableRow], ev: Evidence) -> bool:
    """needs_proof 的表格:學期欄全是本學期;只有學分欄時,對到推薦類事實的列要比只對到已修課的多。"""
    cols = rows[0].columns
    if cols.term is not None:
        term = _current_term(ev)
        cells = [r.cells[cols.term] if cols.term < len(r.cells) else "" for r in rows]
        if term is None or any(_term_key(c) != term for c in cells):
            return False
    if cols.time is None and cols.teacher is None:
        def hits(row: TableRow, strong: bool) -> bool:
            name = row.cells[cols.name]
            return any(name_matches(f, name) and (f.rank < 9) == strong for f in ev.facts)
        strong = sum(hits(r, True) for r in rows)
        return strong > 0 and strong > sum(hits(r, False) and not hits(r, True) for r in rows)
    return True


def _checked_rows(rows: list[TableRow], ev: Evidence) -> list[TableRow]:
    tables: dict[int, list[TableRow]] = {}
    for r in rows:
        tables.setdefault(r.table, []).append(r)
    return [r for t in tables.values() if not t[0].columns.needs_proof or _looks_recommended(t, ev) for r in t]


def _has_summary(lines: list[str]) -> bool:
    """表格以外有沒有彙總學分或上課日的句子(標題、散文)。表格的每一行(表頭、其他表格)都不看。"""
    return any(
        _SUMMARY_TOTAL.search(line) or _SUMMARY_HEADING.search(line)
        for line in lines
        if not line.lstrip().startswith("|")
    )


def _render_fallback(recent: tuple[CourseFact, ...]) -> str:
    seen: dict[str, CourseFact] = {}
    for f in recent:
        # 只列 13 碼課號:9 碼的是往年班次或已修的課,不是這次查到的本學期課程
        if f.course_id and len(f.course_id) == 13 and f.course_id not in seen:
            seen[f.course_id] = f
    rows = list(seen.values())[:FALLBACK_MAX_ROWS]
    if not rows:
        return SAFE_FALLBACK_MSG
    lines = [FALLBACK_HEADER, "", "| 課程名稱 | 上課時間 | 授課老師 |", "|----------|----------|----------|"]
    lines += [f"| {f.name} | {f.time or '未定'} | {f.teacher or 'N/A'} |" for f in rows]
    return "\n".join(lines)


def _check_detail(block: DetailBlock, ev: Evidence, lines: list[str], issues: list[Issue]) -> bool:
    """更正詳情條列;對不上任何課時回 False(整段要換掉)。"""
    get = lambda k: block.lines[k][2] if k in block.lines else None  # noqa: E731
    fields = Fields(get("name") or "", get("teacher"), get("time"), get("credits"), first_id(get("course_id")))
    group, code = match(fields, ev.facts)
    if group is None:
        issues.append(Issue(code or "unknown_course", fields.name))
        return False
    fixes = corrections(group, fields)
    if "name" in fixes:
        # 詳情條列整塊都在講這門課(大綱、評分),課名跟課號對不上時不能只改課名
        issues.append(Issue("unknown_course", fields.name))
        return False
    issues.extend(Issue(code, fields.name) for code in issue_codes(fixes))
    for attr, value in fixes.items():
        if attr in block.lines:
            line_no, prefix, _ = block.lines[attr]
            lines[line_no] = prefix + value
    return True


def _term_check(ids: list[str], echo_only: set[str], existing_ids: ExistingIds | None) -> list[Issue]:
    """回覆裡的課號要存在於當期資料庫。

    有事實支撐的課號(工具成功回傳、解析得到)查詢失敗時放行;只出現在工具錯誤或回顯裡的
    (echo_only)查詢失敗或沒有查詢函式時一律不放行,捏造的課號常常就是這樣進到工具文字裡的。
    """
    if not ids:
        return []
    unverified = [Issue("unverified_course_id", cid) for cid in ids if cid in echo_only]
    if existing_ids is None:
        return unverified
    try:
        found = existing_ids(ids)
    except Exception:  # noqa: BLE001
        logger.warning("grounding: course id lookup failed; only ids backed by tool facts pass")
        return unverified
    return [Issue("course_id_not_in_term", cid) for cid in ids if cid not in found]


def ground_answer(
    answer: str, evidence: Evidence, existing_ids: ExistingIds | None = None, current_term: str | None = None
) -> GroundingResult:
    """`existing_ids` 給了就再查一次當期資料庫(使用者自己打的課號除外)。

    current_term:本學期代碼(如 1151,呼叫端取自 contract.yaml);沒給就從推薦類事實的課號推,
    兩者都沒有時,外部工具的課號一律照查當期(寧可多查,不讓回顯的假課號漏掉)。正式路徑
    (main._finalize_answer)一定會傳。外部工具的課號只有往期前綴的才不查當期。
    """
    text = answer or ""
    answer_ids = extract_course_ids(text)
    external = evidence.external_ids
    known = evidence.ids | evidence.echo_ids | external
    issues: list[Issue] = [Issue("unknown_course_id", cid) for cid in answer_ids if cid not in known]
    codes = evidence.codes | external
    issues += [Issue("unknown_course_id", c) for c in extract_subject_codes(text) if c not in codes]
    # 使用者打的不查當期;外部 MCP 工具(Moodle)給的往期課也不查。外部工具也可能回顯模型丟給它的
    # 查詢詞(「查無與 X 相關的公告」),所以本學期前綴的外部課號照查,查詢失敗時跟回顯一樣不放行。
    term = current_term or _current_term(evidence)
    past_external = {cid for cid in answer_ids if cid in external and cid not in evidence.ids
                     and term is not None and not cid.startswith(term)}
    to_check = [cid for cid in answer_ids if cid in known and cid not in evidence.user_ids and cid not in past_external]
    issues += _term_check(to_check, {c for c in to_check if c not in evidence.ids}, existing_ids)
    lines = text.splitlines()
    replace = bool(issues)

    for block in parse_detail_blocks(text):
        if not _check_detail(block, evidence, lines, issues):
            replace = True

    rows = _checked_rows(parse_tables(text), evidence)
    drop: set[int] = set()
    for row in rows:
        fields = _row_fields(row)
        group, code = match(fields, evidence.facts)
        if group is None:
            issues.append(Issue(code or "unknown_course", fields.name))
            drop.add(row.line_no)
            continue
        fixes = corrections(group, fields)
        if fixes:
            issues.extend(Issue(c, fields.name) for c in issue_codes(fixes))
            lines[row.line_no] = _rewrite_row(row, fixes)
    if rows and (len(drop) == len(rows) or 2 * len(drop) > len(rows)):
        replace = True
    if drop and _has_summary(lines):
        replace = True

    if replace:
        return GroundingResult(_render_fallback(evidence.recent), "replaced", tuple(issues), len(rows), len(drop))
    if not issues:
        return GroundingResult(text, "ok", (), len(rows), 0)
    kept = [line for i, line in enumerate(lines) if i not in drop]
    return GroundingResult("\n".join(kept), "corrected", tuple(issues), len(rows), len(drop))
