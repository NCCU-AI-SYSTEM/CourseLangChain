"""Course search conditions: the ConditionResult type and sanitize() for LLM output.

From scheduling_test v5.0（2dd2834）: ConditionResult from src/parsers/base.py, sanitize and its
helpers from src/parsers/ollama_parser.py (the parser itself is not ported).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ConditionResult:
    """
    課程搜尋條件的結構化表示。

    欄位說明：
    - must：必須符合的條件（AND 邏輯）
    - must_not：必須排除的條件（NOT 邏輯）
    - should：選擇性偏好條件（BOOST 邏輯）

    must 和 must_not 的 key 為維度名稱，支援以下維度：
    - course_lang: list[str]        e.g. ["英文"]
    - weekday: list[int]            e.g. [1, 2, 3]（1=週一，7=週日）
    - hour_range: list[int] | None  e.g. [13, 18]（[start, end)，與任一節課重疊即符合）
    - slot: list[dict]              e.g. [{"weekday": [5], "hour_range": [15, 22], "fit": "within"}]
      星期與時段綁在同一節課：within 是那一節整段落在時段內，overlap 是有重疊。清單內任一個符合即可。
      只由規則產生（course_search.slots），sanitize 不收。
    - point: float | None           e.g. 3.0
    - kind: list[str]               e.g. ["選修"]
    - lmt_kind: list[str]           e.g. ["社會通識"]
    - unit: list[str]               e.g. ["企管系"]
    """

    must: dict = field(default_factory=dict)
    must_not: dict = field(default_factory=dict)
    should: dict = field(default_factory=dict)

    def has_any_condition(self) -> bool:
        """
        檢查 must 和 must_not 是否有任何非空的條件值。

        回傳：
            bool：若有任何非空條件則為 True，否則為 False
        """
        def _has_value(d: dict) -> bool:
            for v in d.values():
                if v is None:
                    continue
                if isinstance(v, list) and len(v) == 0:
                    continue
                return True
            return False

        return _has_value(self.must) or _has_value(self.must_not)

    def to_dict(self) -> dict:
        """
        將 ConditionResult 序列化為可 JSON 輸出的 dict。

        回傳：
            dict：包含 must、must_not、should 三個 key 的字典
        """
        def _clean(d: dict) -> dict:
            """移除空值，保留有意義的資料。"""
            result: dict[str, Any] = {}
            for k, v in d.items():
                if v is None:
                    result[k] = None
                elif isinstance(v, list):
                    result[k] = v
                else:
                    result[k] = v
            return result

        return {
            "must": _clean(self.must),
            "must_not": _clean(self.must_not),
            "should": _clean(self.should),
        }


_WEEKDAY_ZH = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "日": 7, "天": 7}


def _as_list(v) -> list:
    return v if isinstance(v, list) else [v]


def _weekday(v) -> int | None:
    if isinstance(v, int) and 1 <= v <= 7:
        return v
    s = str(v)
    if s.isdigit() and 1 <= int(s) <= 7:
        return int(s)
    return next((n for zh, n in _WEEKDAY_ZH.items() if zh in s), None)


def sanitize(d) -> dict:
    """Coerce LLM output to the ConditionResult value types; drop what can't be coerced."""
    if not isinstance(d, dict):
        return {}
    out: dict = {}
    for dim in ("course_lang", "kind", "lmt_kind", "unit"):
        vals = [str(x).strip() for x in _as_list(d.get(dim) or []) if str(x).strip()]
        if vals:
            out[dim] = vals
    days = [w for w in (_weekday(x) for x in _as_list(d.get("weekday") or [])) if w]
    if days:
        out["weekday"] = sorted(set(days))
    hr = d.get("hour_range")
    if isinstance(hr, list) and len(hr) == 2:
        try:
            lo, hi = int(hr[0]), int(hr[1])
            if 0 <= lo < hi <= 24:
                out["hour_range"] = [lo, hi]
        except (TypeError, ValueError):
            pass
    pt = d.get("point")
    pt = pt[0] if isinstance(pt, list) and pt else pt
    try:
        if pt not in (None, ""):
            out["point"] = float(pt)
    except (TypeError, ValueError):
        pass
    return out
