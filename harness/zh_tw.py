"""答案的簡體字轉繁體:只轉只出現在簡體的字,逐字查表,無狀態。

    to_traditional("请问这门课") -> ("請問這門課", 5)

規則(對照表怎麼來見 scripts/gen_zh_tw_table.py):
- 只收簡體專用字。台 里 后 干 面 只 這類繁體本來就合法的字不在表裡,課名、老師名、系所也不會被改。
- 一簡對多繁的字只收有明確主流對應的;其餘(发 复 尽 并 ...)不轉。
- 不做詞級轉換,所以用語不會被改。

逐字、跟上下文無關:任意切法都滿足
    to_traditional(a + b)[0] == to_traditional(a)[0] + to_traditional(b)[0]
串流的每個 chunk 可以直接各自呼叫。回傳的字數只用來記 log,不要記原文。
"""
from __future__ import annotations

from pathlib import Path

_TABLE_PATH = Path(__file__).resolve().parent.parent / "data" / "zh_tw" / "simplified_only.tsv"


def _load(path: Path) -> dict[int, str]:
    table: dict[int, str] = {}
    for line in path.read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        simplified, traditional = line.split("\t")
        if len(simplified) != 1 or len(traditional) != 1:
            raise ValueError(f"zh_tw table: bad row {line!r}")
        table[ord(simplified)] = traditional
    if not table:
        raise ValueError("zh_tw table is empty")
    return table


_TABLE: dict[int, str] = _load(_TABLE_PATH)


def to_traditional(text: str) -> tuple[str, int]:
    """回 (轉換後的文字, 被轉的字數)。沒有簡體專用字時回原字串。"""
    count = sum(1 for ch in text if ord(ch) in _TABLE)
    if count == 0:
        return text, 0
    return text.translate(_TABLE), count


def table_size() -> int:
    return len(_TABLE)
