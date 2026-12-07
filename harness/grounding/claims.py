"""從回覆抽出可核對的主張:課號、Markdown 表格列、詳情條列。

散文裡的時間與學分敘述(「這門課星期三下午、3 學分」)不抽:要先認出課名再解析
自由文字,誤判率太高。這是已知限制,README 有寫。
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# 與 tools/course_code.COURSE_ID 同一個形狀(4 碼學年學期 + 9 碼科目代號,可含大寫字母),
# 這裡多了前後不接英數的邊界,才能在一段文字裡找。harness 不 import tools(會循環、也會
# 拉進整個檢索引擎),所以形狀在這裡再寫一次;tests/test_grounding_extractors.py 會比對兩者。
# 與 tools/course_code.COURSE_ID_IN_TEXT 同樣的形狀:前 3 碼是民國學年 100 到 199,第 4 碼是學期
# (1、2、3),所以課綱教科書欄的 ISBN(978、979 開頭)不會被當成捏造的課號。小寫也收(模型偶爾
# 會寫成小寫),取出後一律轉大寫。harness 不 import tools(會循環、也會拉進檢索引擎),所以再寫一次;
# tests/test_grounding_extractors.py 會比對兩者。
COURSE_ID_IN_TEXT = re.compile(r"(?<![0-9A-Za-z])1\d{2}[123][0-9A-Za-z]{9}(?![0-9A-Za-z])")
# 9 碼科目代號(tools/course_code.SUBJECT_CODE,選課系統上看到的代號;user_profile 給的已修課號也是 9 碼)。
# 9 個英數字的字很多(英文單字、型號),所以至少要有 6 個數字才算;前面緊接「學號」的不算。
# 純數字的 9 碼還可能是學號、金額、電話,要前後文像課號才算:前面有課號、代碼等字樣,
# 後面接「這門」「課程」,或被括號包住(「微積分(703001001)」)。含字母的照舊都算。
SUBJECT_CODE_IN_TEXT = re.compile(r"(?<![0-9A-Za-z])[0-9A-Za-z]{9}(?![0-9A-Za-z])")
_SUBJECT_MIN_DIGITS = 6
_NOT_A_CODE_BEFORE = ("學號",)
_CODE_WORDS_BEFORE = ("課號", "代碼", "代號", "科目", "編號", "課程", "course", "code")
_CODE_WORDS_AFTER = ("這門", "課程", "課)")
_OPEN, _CLOSE = ("(", "（"), (")", "）")


def _looks_like_code(text: str, start: int, end: int) -> bool:
    before, after = text[max(0, start - 8):start], text[end:end + 6]
    return (any(w in before.lower() for w in _CODE_WORDS_BEFORE)
            or any(w in after for w in _CODE_WORDS_AFTER)
            or before.rstrip().endswith(_OPEN) or after.lstrip().startswith(_CLOSE))

# 表頭比對前去掉 Markdown 強調、空白與括號註記(`**課程名稱**`、`課程名稱(中文)`),再用包含比對。
_HEADER_NOISE = re.compile(r"[*_`~\s]|\([^)]*\)")
_TIME_NOT = ("截止", "繳交", "日期", "更新", "公告", "考試")  # Moodle 的截止時間不是上課時間
_TOTAL_ROWS = {"合計", "總計", "小計", "共計", "總學分", "學分合計"}
_ESCAPED_PIPE = "\x00"

_DETAIL_LINE = re.compile(r"^(?P<prefix>\s*[-*]\s*(?P<key>課程名稱|課程編號|授課老師|上課時間|學分)\s*[：:]\s*)(?P<value>.*?)\s*$")
_DETAIL_FIELDS = {"課程名稱": "name", "課程編號": "course_id", "授課老師": "teacher", "上課時間": "time", "學分": "credits"}


def extract_course_ids(text: str) -> list[str]:
    """依出現順序回傳課號,重複的只留第一個。"""
    seen: dict[str, None] = {}
    for m in COURSE_ID_IN_TEXT.finditer(text or ""):
        seen.setdefault(m.group().upper(), None)
    return list(seen)


def extract_subject_codes(text: str, strict: bool = True) -> list[str]:
    """9 碼科目代號,依出現順序、去重、轉大寫。

    strict(回覆用):純數字的要前後文像課號才算。收證據時(工具輸出、使用者輸入)用 False,寧可多收。
    """
    text = text or ""
    seen: dict[str, None] = {}
    for m in SUBJECT_CODE_IN_TEXT.finditer(text):
        code = m.group().upper()
        if sum(c.isdigit() for c in code) < _SUBJECT_MIN_DIGITS:
            continue
        if any(w in text[max(0, m.start() - 6):m.start()] for w in _NOT_A_CODE_BEFORE):
            continue
        if strict and code.isdigit() and not _looks_like_code(text, m.start(), m.end()):
            continue
        seen.setdefault(code, None)
    return list(seen)


@dataclass(frozen=True)
class Columns:
    name: int
    time: int | None = None
    teacher: int | None = None
    credits: int | None = None
    course_id: int | None = None
    term: int | None = None

    @property
    def needs_proof(self) -> bool:
        """只有學分欄、或有學期欄的表格,要先看起來是本學期的推薦才核對(check._checked_rows)。"""
        return (self.time is None and self.teacher is None) or self.term is not None


@dataclass(frozen=True)
class TableRow:
    line_no: int
    cells: tuple[str, ...]
    columns: Columns
    table: int = 0  # 表頭所在的行號,同一張表的列相同


@dataclass(frozen=True)
class DetailBlock:
    """詳情條列(course_info_tool 每門課開頭的基本資料就是這個格式)。`lines` 是欄位名 → (行號, 前綴, 值)。"""

    lines: dict[str, tuple[int, str, str]]


def _split_row(line: str) -> tuple[str, ...] | None:
    """切欄;儲存格裡跳脫的 `\\|` 是內容,不是欄界。"""
    s = line.strip().replace("\\|", _ESCAPED_PIPE)
    if not (s.startswith("|") and s.endswith("|") and len(s) > 1):
        return None
    return tuple(c.strip().replace(_ESCAPED_PIPE, "|") for c in s[1:-1].split("|"))


def _is_separator(cells: tuple[str, ...]) -> bool:
    return all(c and set(c) <= set("-: ") for c in cells)


def header_key(cell: str) -> str:
    return _HEADER_NOISE.sub("", unicodedata.normalize("NFKC", cell))


def _is_name(k: str) -> bool:
    return k in ("課程", "課名") or "課程名稱" in k or k.endswith("課名")


def _is_time(k: str) -> bool:
    return ("時間" in k or "時段" in k) and not any(w in k for w in _TIME_NOT)


def _is_teacher(k: str) -> bool:
    return "老師" in k or "教師" in k


def _is_id(k: str) -> bool:
    return any(w in k for w in ("課號", "代碼", "代號", "課程編號", "course_id", "courseid"))


def _find(keys: list[str], pred) -> int | None:
    return next((i for i, k in enumerate(keys) if pred(k)), None)


def _columns(header: tuple[str, ...]) -> Columns | None:
    """有課名欄,而且有時間、老師或學分欄的表格。

    有時間或老師欄、沒有學期欄的是推薦表,一律核對。只有學分欄的(可能是成績單、畢業學分)
    與有學期欄的(可能是志願序歷史)標成 `needs_proof`,由 check 先判斷是不是本學期的推薦。
    Moodle 作業表沒有這些欄,不核對。
    """
    keys = [header_key(c) for c in header]
    name = _find(keys, _is_name)
    if name is None:
        return None
    cols = Columns(name, _find(keys, _is_time), _find(keys, _is_teacher),
                   _find(keys, lambda k: "學分" in k), _find(keys, _is_id), _find(keys, lambda k: "學期" in k))
    return cols if (cols.time, cols.teacher, cols.credits) != (None, None, None) else None


def parse_tables(text: str) -> list[TableRow]:
    """有課名欄的表格,每一列資料。表頭沒有課名欄的表格不管。"""
    rows: list[TableRow] = []
    lines = (text or "").splitlines()
    cols: Columns | None = None
    table = 0
    for i, line in enumerate(lines):
        cells = _split_row(line)
        if cells is None:
            cols = None
            continue
        if _is_separator(cells):
            continue
        nxt = _split_row(lines[i + 1]) if i + 1 < len(lines) else None
        if nxt is not None and _is_separator(nxt):  # 這列是表頭
            cols, table = _columns(cells), i
            continue
        if cols is not None and len(cells) > cols.name and cells[cols.name]:
            if header_key(cells[cols.name]) in _TOTAL_ROWS:
                continue
            rows.append(TableRow(i, cells, cols, table))
    return rows


def parse_detail_blocks(text: str) -> list[DetailBlock]:
    """以「課程名稱」行開頭、緊接的條列欄位為一塊。"""
    blocks: list[DetailBlock] = []
    current: dict[str, tuple[int, str, str]] | None = None
    for i, line in enumerate((text or "").splitlines()):
        m = _DETAIL_LINE.match(line)
        if not m:
            if current is not None and line.strip().startswith(("-", "*")):
                continue  # 同一塊裡的其他欄位(教室、開課單位)
            if current:
                blocks.append(DetailBlock(current))
            current = None
            continue
        field = _DETAIL_FIELDS[m.group("key")]
        if field == "name":
            if current:
                blocks.append(DetailBlock(current))
            current = {}
        if current is not None:
            current[field] = (i, m.group("prefix"), m.group("value"))
    if current:
        blocks.append(DetailBlock(current))
    return blocks
