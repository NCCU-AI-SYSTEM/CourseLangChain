from __future__ import annotations

import json as json_mod
from dataclasses import dataclass
from typing import Any


# 欄位值來自 LLM 輸出,所以建構時就驗證型別與範圍:之後拿到 TimeSlot / TimeFilter 的
# 程式碼都可以假設它是乾淨的。數字驗過才會直接寫進 SQL;字串一律走參數(見 constraints_to_where)。
# 實測過的攻擊:weekday 填 "3) OR (1=1"、unit 帶單引號,都能改寫 WHERE 的結構。

# 授課語言白名單,與 115-1 資料的 lang 欄位完全一致(14 種)。
# text_to_sql 的 prompt 也列了同一份,但 prompt 只是叮嚀,這裡才是強制。
LANGS = frozenset({
    "中文", "英文", "日文", "德文", "韓文", "土耳其文", "阿拉伯文",
    "西班牙文", "法文", "俄文", "泰文", "越南文", "印尼文", "其他",
})
KINDS = (1, 2, 3, 4)
_POINT_MAX = 20  # 當期學分是 0~4;這只是擋 NaN / Infinity 與明顯亂填
_UNIT_MAX_LEN = 30


def _as_int(value: Any, lo: int, hi: int, name: str) -> int:
    # 模型偶爾寫 13.0;bool 是 int 的子類別(True == 1),要另外擋
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ValueError(f"{name} 必須是 {lo}~{hi} 的整數,收到 {value!r}")
    return value


def _as_point(value: Any, name: str) -> float:
    # `0 <= nan` 是 False,所以 NaN 也會在這裡被擋掉
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= _POINT_MAX:
        raise ValueError(f"{name} 必須是 0~{_POINT_MAX} 的數字,收到 {value!r}")
    return float(value)


@dataclass
class TimeSlot:
    weekday: int | None = None
    start_hour: int = 0
    end_hour: int = 24

    def __post_init__(self) -> None:
        if self.weekday is not None:
            self.weekday = _as_int(self.weekday, 1, 7, "weekday")
        self.start_hour = _as_int(self.start_hour, 0, 24, "start_hour")
        self.end_hour = _as_int(self.end_hour, 0, 24, "end_hour")
        if self.start_hour >= self.end_hour:
            raise ValueError(f"start_hour({self.start_hour})必須小於 end_hour({self.end_hour})")


@dataclass
class TimeFilter:
    include_times: list[TimeSlot] | None = None
    exclude_times: list[TimeSlot] | None = None
    lang: str | None = None
    kind: int | None = None
    point_min: float | None = None
    point_max: float | None = None
    unit: str | None = None

    def __post_init__(self) -> None:
        for name in ("include_times", "exclude_times"):
            slots = getattr(self, name)
            if slots is not None and not all(isinstance(s, TimeSlot) for s in slots):
                raise ValueError(f"{name} 必須是 TimeSlot 清單")
        # 空字串視同沒填:模型常把沒問到的欄位填成 ""
        if self.lang and (not isinstance(self.lang, str) or self.lang not in LANGS):
            raise ValueError(f"lang 必須是 {'、'.join(sorted(LANGS))} 之一,收到 {self.lang!r}")
        if self.kind is not None and (isinstance(self.kind, bool) or self.kind not in KINDS):
            raise ValueError(f"kind 必須是 {KINDS} 之一,收到 {self.kind!r}")
        if self.point_min is not None:
            self.point_min = _as_point(self.point_min, "point_min")
        if self.point_max is not None:
            self.point_max = _as_point(self.point_max, "point_max")
        if self.unit:
            if not isinstance(self.unit, str) or len(self.unit) > _UNIT_MAX_LEN:
                raise ValueError(f"unit 必須是 {_UNIT_MAX_LEN} 字以內的字串,收到 {self.unit!r}")


def _hour_to_flag(start: int, end: int) -> str | None:
    if start >= 8 and end <= 12:
        return "has_morning"
    if start >= 12 and end <= 13:
        return "has_noon"
    if start >= 13 and end <= 18:
        return "has_afternoon"
    if start >= 18:
        return "has_evening"
    return None


def _slot_to_exists(slot: TimeSlot, negate: bool) -> str:
    prefix = "NOT " if negate else ""
    cond = (
        f"(elem->>'start_hour')::int < {slot.end_hour}"
        f" AND (elem->>'end_hour')::int > {slot.start_hour}"
    )
    if slot.weekday is not None:
        cond = f"(elem->>'weekday')::int = {slot.weekday} AND " + cond
    return (
        f"{prefix}EXISTS ("
        f"SELECT 1 FROM jsonb_array_elements(sessions) AS elem(item) WHERE {cond}"
        f")"
    )


def _make_include_sql(slot: TimeSlot) -> str | None:
    if slot.weekday is None:
        flag = _hour_to_flag(slot.start_hour, slot.end_hour)
        if flag:
            return f"{flag} = true"
    return _slot_to_exists(slot, negate=False)


def _make_exclude_sql(slot: TimeSlot) -> str | None:
    if slot.weekday is None:
        flag = _hour_to_flag(slot.start_hour, slot.end_hour)
        if flag:
            return f"{flag} = false"
    return _slot_to_exists(slot, negate=True)


def constraints_to_where(tf: TimeFilter | None) -> tuple[str, dict[str, Any]]:
    """回傳 (WHERE 條件, psycopg2 參數)。

    字串值以 `%(f_xxx)s` 佔位、值放在參數裡,不拼進 SQL;參數名加 `f_` 前綴,
    才不會撞到 retrieve.py 自己的參數(year、sem…)。數字在 TimeSlot / TimeFilter
    建構時已驗過型別與範圍,直接寫進去是安全的。
    """
    if tf is None:
        return "", {}
    clauses: list[str] = []
    params: dict[str, Any] = {}

    if tf.include_times:
        parts = [_make_include_sql(s) for s in tf.include_times if _make_include_sql(s)]
        if parts:
            clauses.append(f"({' OR '.join(parts)})")

    if tf.exclude_times:
        for s in tf.exclude_times:
            sql = _make_exclude_sql(s)
            if sql:
                clauses.append(sql)

    if tf.lang:
        clauses.append("lang = %(f_lang)s")
        params["f_lang"] = tf.lang
    if tf.kind is not None:
        clauses.append(f"kind = {tf.kind}")
    if tf.point_min is not None:
        clauses.append(f"point >= {tf.point_min}")
    if tf.point_max is not None:
        clauses.append(f"point <= {tf.point_max}")
    if tf.unit:
        clauses.append("unit ILIKE %(f_unit)s")
        params["f_unit"] = f"%{tf.unit}%"

    return " AND ".join(clauses), params


def parse_timefilter_from_json(json_str: str) -> TimeFilter:
    """JSON 字串 → TimeFilter。格式或值不合法時 raise ValueError(由呼叫端轉成 ERROR 字串)。"""
    data = json_mod.loads(json_str)
    if not isinstance(data, dict):
        raise ValueError(f"條件必須是 JSON 物件,收到 {type(data).__name__}")

    def _parse_slots(key: str) -> list[TimeSlot] | None:
        slots = data.get(key)
        if slots is None:
            return None
        if not isinstance(slots, list):
            raise ValueError(f"{key} 必須是陣列")
        out = []
        for s in slots:
            if not isinstance(s, dict) or "start_hour" not in s or "end_hour" not in s:
                raise ValueError(f"{key} 的每一項都要有 start_hour 與 end_hour,收到 {s!r}")
            out.append(TimeSlot(weekday=s.get("weekday"), start_hour=s["start_hour"], end_hour=s["end_hour"]))
        return out

    kwargs: dict[str, Any] = {
        "include_times": _parse_slots("include_times"),
        "exclude_times": _parse_slots("exclude_times"),
    }
    for key in ("lang", "kind", "point_min", "point_max", "unit"):
        if data.get(key) is not None:
            kwargs[key] = data[key]

    # 模型常把沒問到的可選欄位填成 0 / "" / null 一併回傳。空字串靠
    # constraints_to_where 的 truthy 檢查就擋掉了,但 kind 用的是 `is not None`,
    # 所以 kind=0 會變成真的 `AND kind = 0` —— 而 0 在資料裡存在(115-1 有 46 門),
    # 於是「晚上的課」從 294 門悄悄變成 6 門,沒有任何錯誤訊息。
    kind = kwargs.get("kind")
    if isinstance(kind, bool) or kind not in KINDS:
        kwargs.pop("kind", None)

    return TimeFilter(**kwargs)
