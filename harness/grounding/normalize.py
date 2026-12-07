"""比對用的正規化:課名、時間、學分、老師。

刻意不做模糊比對。課名寫法不同就當成不同的課 —— 寧可刪掉一列,也不要把屬性
改成另一門課的值。時間比的是佔用的節次集合,不是字串,所以 `三 234` 等於 `三234`。

證據裡的值是 N/A、空字串這類「工具也不知道」的值時,回 None,呼叫端視為無法核對、
不判錯;`未定`、`彈性` 則是工具明確說沒有固定時間,模型寫出具體節次就是錯的。
"""
from __future__ import annotations

import re
import unicodedata

_UNKNOWN = {"", "N/A", "NA", "-", "—", "(無)", "無資料"}
_TBD_MARKERS = ("未定", "彈性", "無固定")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_TEACHER_SEP = re.compile(r"[、,，/／;；]+")
# 職稱與「等」(白仁德等、等人、等 9 位老師)可以疊在一起:王小明教授等
_TEACHER_SUFFIX = re.compile(r"(?:助理教授|副教授|教授|講師|老師|教師|等(?:人|\d+位(?:老師|教師)?)?)+$")


_EMPHASIS = re.compile(r"[*`]")


def _nfkc(value: str | None) -> str:
    """NFKC 並去掉 Markdown 強調(`**王小明**`)。"""
    return _EMPHASIS.sub("", unicodedata.normalize("NFKC", str(value or ""))).strip()


def is_unknown(value: str | None) -> bool:
    return _nfkc(value).upper() in _UNKNOWN


def name_key(value: str | None) -> str:
    return "".join(_nfkc(value).split())


def time_key(value: str | None) -> object | None:
    """節次集合;`未定` 類回 "TBD";無法核對回 None。"""
    text = _nfkc(value)
    if is_unknown(text):
        return None
    if any(m in text for m in _TBD_MARKERS):
        return "TBD"
    from utils.time import getSessionArray  # 延後 import:utils 不該在 harness 載入時就被拉進來

    slots: set[tuple[str, str]] = set()
    for session in getSessionArray(text):
        origin = session.get("origin_str", "")
        slots.update((origin[0], p) for p in origin[1:])
    return frozenset(slots) if slots else "".join(text.split())


def credits_key(value: str | None) -> float | None:
    text = _nfkc(value)
    if is_unknown(text):
        return None
    m = _NUMBER.search(text)
    return float(m.group()) if m else None


def teacher_key(value: str | None) -> frozenset[str] | None:
    text = _nfkc(value)
    if is_unknown(text):
        return None
    parts = ("".join(x.split()) for x in _TEACHER_SEP.split(text))
    return frozenset(p for p in (_TEACHER_SUFFIX.sub("", x) for x in parts) if p)


def same(evidence_key: object | None, answer_key: object | None) -> bool:
    """證據值無法核對時一律視為相同(不判錯)。"""
    return evidence_key is None or evidence_key == answer_key


def format_credits(value: str | None) -> str:
    key = credits_key(value)
    return f"{key:g}" if key is not None else _nfkc(value)
