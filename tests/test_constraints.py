"""時間/課程條件 → WHERE(tools/constraints.py)的欄位驗證。

跑:`uv run python -m tests.test_constraints`(在 CourseLangChain/ 下)

條件 JSON 是 text_to_sql 內部的 LLM 產的,所以每個欄位都當作不可信:
攻擊句要被擋下(raise ValueError),正常句要照常通過 —— 兩種都要測,
否則「全部擋掉」也會通過。
"""
from __future__ import annotations

import json
import re

from tests._helpers import DB_SKIP_REASON, db_available
from tools import text_to_sql as t2s
from tools.constraints import constraints_to_where, parse_timefilter_from_json
from tools.text_to_sql import resolve_filter, text_to_sql_tool

_HANDLE = re.compile(r"^filter-[0-9a-f]{12}$")

_PASS = 0
_FAIL = 0
_SKIP = 0


def check(cond: bool, msg: str) -> None:
    global _PASS, _FAIL
    if cond:
        _PASS += 1
        print(f"  ✓ {msg}")
    else:
        _FAIL += 1
        print(f"  ✗ FAIL: {msg}")


def skip(msg: str) -> None:
    global _SKIP
    _SKIP += 1
    print(f"  ⊘ SKIP: {msg}")


def _where(obj) -> tuple[str, dict]:
    return constraints_to_where(parse_timefilter_from_json(json.dumps(obj, ensure_ascii=False)))


def _rejected(raw: str) -> bool:
    try:
        parse_timefilter_from_json(raw)
    except ValueError:
        return True
    return False


def test_benign() -> None:
    print("[正常條件照常轉換]")
    sql, params = _where({
        "include_times": [{"start_hour": 13, "end_hour": 18}],
        "exclude_times": [{"weekday": 3, "start_hour": 0, "end_hour": 24}],
        "lang": "英文",
        "point_min": 3,
    })
    check("has_afternoon = true" in sql, "「下午」走預算好的布林欄位")
    check("NOT EXISTS" in sql and "= 3" in sql, "「不要星期三」轉成 NOT EXISTS")
    check("lang = %(f_lang)s" in sql and params.get("f_lang") == "英文", "授課語言走參數,不拼進 SQL")
    check("point >= 3.0" in sql, "學分下限照常寫入")

    sql, params = _where({"unit": "資科"})
    check(sql == "unit ILIKE %(f_unit)s" and params == {"f_unit": "%資科%"}, "開課單位走參數")

    sql, _ = _where({"include_times": [{"weekday": 2.0, "start_hour": 13.0, "end_hour": 18}]})
    check("= 2" in sql and "< 18" in sql, "模型寫成 13.0 的整數照樣接受")

    # 模型常把沒問到的欄位填成空值,這些都要當作沒填,不能變成條件
    sql, params = _where({"include_times": None, "lang": "", "unit": "", "kind": 0, "point_max": None})
    check((sql, params) == ("", {}), "空字串 / null / kind=0 都視同沒填")

    sql, _ = _where({"kind": 2})
    check(sql == "kind = 2", "合法 kind 照常寫入")


def test_attacks() -> None:
    print("[竄改 WHERE 結構的值一律擋下]")
    cases = {
        "weekday 夾帶 SQL": {"exclude_times": [{"weekday": "3) OR (1=1", "start_hour": 0, "end_hour": 24}]},
        "start_hour 夾帶 SQL": {"include_times": [{"start_hour": "13 OR 1=1", "end_hour": 18}]},
        "lang 夾帶引號": {"lang": "英文' OR '1'='1"},
        "point_min 夾帶 SQL": {"point_min": "3 OR 1=1"},
    }
    for name, obj in cases.items():
        check(_rejected(json.dumps(obj, ensure_ascii=False)), name)

    # unit 是自由文字,不能白名單;它的防線是參數化 —— 值原封不動進參數,SQL 本身不變
    sql, params = _where({"unit": "資科%') OR (1=1) --"})
    check(sql == "unit ILIKE %(f_unit)s", "unit 帶單引號也改不了 SQL 結構")
    check("1=1" in params["f_unit"], "惡意字串只出現在參數值裡")


def test_out_of_range() -> None:
    print("[型別或範圍不對的值擋下]")
    cases = {
        "lang 不在白名單": '{"lang": "克林貢文"}',
        "lang 不是字串": '{"lang": ["英文"]}',
        "weekday 超出 1~7": '{"include_times": [{"weekday": 8, "start_hour": 8, "end_hour": 12}]}',
        "weekday 是 bool": '{"include_times": [{"weekday": true, "start_hour": 8, "end_hour": 12}]}',
        "start_hour 不小於 end_hour": '{"include_times": [{"start_hour": 18, "end_hour": 13}]}',
        "小時是小數": '{"include_times": [{"start_hour": 13.5, "end_hour": 18}]}',
        "缺 end_hour": '{"include_times": [{"start_hour": 13}]}',
        "include_times 不是陣列": '{"include_times": {"start_hour": 13, "end_hour": 18}}',
        "學分是 NaN": '{"point_min": NaN}',
        "學分是 Infinity": '{"point_max": Infinity}',
        "unit 過長": json.dumps({"unit": "資" * 31}),
        "頂層是陣列": "[1, 2]",
        "頂層是數字": "3",
    }
    for name, raw in cases.items():
        check(_rejected(raw), name)


def _issue(obj) -> str:
    # JSON 輸入走 text_to_sql_tool 的 JSON 分支,不呼叫 LLM
    return text_to_sql_tool.invoke({"user_input": json.dumps(obj, ensure_ascii=False)})


def test_handle() -> None:
    print("[text_to_sql 只回代號,SQL 不經過 agent]")
    handle = _issue({"lang": "英文"})
    check(bool(_HANDLE.match(handle)), f"回傳的是代號而不是 SQL({handle})")
    check(resolve_filter(handle) == ("lang = %(f_lang)s", {"f_lang": "英文"}), "代號領得回 WHERE 與參數")
    check(resolve_filter(f"  {handle}\n") is not None, "前後多了空白也領得到")
    check(_issue({"lang": "英文"}) != handle, "同一個條件每次發不同代號")
    check(bool(_HANDLE.match(_issue({}))), "沒有條件也發代號(領回空 WHERE)")

    check(resolve_filter("1=1 OR 1=1") is None, "SQL 字串不是代號,領不到")
    check(resolve_filter("filter-000000000000") is None, "沒發過的代號領不到")

    bad = _issue({"exclude_times": [{"weekday": "3) OR (1=1", "start_hour": 0, "end_hour": 24}]})
    check(bad.startswith("ERROR:"), "不合法的條件回 ERROR,不 raise、不發代號")
    check(text_to_sql_tool.invoke({"user_input": "3"}).startswith("ERROR:"), "JSON 但不是物件也回 ERROR")

    print("[代號快取有上限]")
    first = _issue({"kind": 1})
    for _ in range(t2s._FILTER_CACHE_MAX):
        _issue({"kind": 2})
    check(resolve_filter(first) is None, f"超過 {t2s._FILTER_CACHE_MAX} 筆時淘汰最舊的")
    check(len(t2s._FILTER_CACHE) == t2s._FILTER_CACHE_MAX, "快取大小停在上限")


def test_retrieve_wiring() -> None:
    print("[retrieve_tool 只認代號(需要 PostgreSQL)]")
    if not db_available():
        skip(DB_SKIP_REASON)
        return
    from paths import COURSE_SEMESTER, COURSE_YEAR
    from tools.retrieve import retrieve_tool

    def run(sql_filter: str) -> str:
        return retrieve_tool.invoke({"keyword": "程式設計", "top_k": 5, "sql_filter": sql_filter})

    out = run("1=1 OR 1=1")
    check(out.startswith("ERROR: 時間過濾條件無效"), "直接傳 SQL 被拒,不會拼進查詢")

    out = run(_issue({
        "include_times": [{"start_hour": 13, "end_hour": 18}],
        "exclude_times": [{"weekday": 3, "start_hour": 0, "end_hour": 24}],
        "lang": "英文",
        "point_min": 3,
    }))
    ids = re.findall(r"course_id: (\d{13})", out)
    check(not out.startswith("ERROR") and bool(ids), "代號 + 參數化條件查得到課")
    prefix = f"{COURSE_YEAR}{COURSE_SEMESTER}"
    check(all(i.startswith(prefix) for i in ids), f"結果全屬當前學期({prefix}…)")

    # 參數化之後,unit 裡的引號只是普通字元:查詢照常執行,只是沒有符合的開課單位
    out = run(_issue({"unit": "資科%') OR (1=1) --"}))
    check(not out.startswith("ERROR"), "unit 帶引號不會造成 SQL 語法錯誤")
    check("course_id" not in out, "也不會變成「全部都符合」")


if __name__ == "__main__":
    test_benign()
    test_attacks()
    test_out_of_range()
    test_handle()
    test_retrieve_wiring()
    print(f"\n結果:{_PASS} passed, {_FAIL} failed, {_SKIP} skipped")
    raise SystemExit(1 if _FAIL else 0)
