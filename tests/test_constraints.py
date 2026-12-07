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
    sql, params = _where({"include_times": None, "lang": "", "unit": "", "category": "", "point_max": None})
    check((sql, params) == ("", {}), "空字串 / null 都視同沒填")

    # 舊版讓模型填數字 kind,而且對照寫錯(見 constraints.CATEGORY_SQL);模型照舊填也不能變成條件
    sql, params = _where({"kind": 3})
    check((sql, params) == ("", {}), "舊欄位 kind 不再讀取")


def test_category() -> None:
    print("[課程類別:模型填中文,代碼對照在程式裡]")
    expect = {
        "通識": "kind IN (0, 4)",  # 4 = 通識、0 = 跨領域通識,一個數字表達不了
        "群修": "kind = 3",  # 舊 prompt 把 3 當成通識
        "選修": "kind = 2",
        "體育": "substr(name, 1, 2) = '體育'",  # 體育課的 kind 是 1,只能靠課名
    }
    for cat, sql_expected in expect.items():
        sql, params = _where({"category": cat})
        check(sql == sql_expected and params == {}, f"{cat} → {sql_expected}")

    sql, _ = _where({"category": "必修"})
    check("kind = 1" in sql and "<> '體育'" in sql, "必修 = kind 1 扣掉體育課")

    for raw, cat in [("通識課", "通識"), ("群修課程", "群修"), ("系必修", "必修"), (" 體育 ", "體育")]:
        sql, _ = _where({"category": raw})
        check(sql == _where({"category": cat})[0], f"「{raw}」視同「{cat}」")

    for raw in ["不限", "無", "全部"]:
        check(_where({"category": raw}) == ("", {}), f"「{raw}」視同沒填,不是錯誤")

    sql, _ = _where({"category": "通識", "include_times": [{"start_hour": 13, "end_hour": 18}]})
    check(sql == "(has_afternoon = true) AND kind IN (0, 4)", "類別與時段可以一起用")

    # 白名單之外的值擋下:WHERE 只會出現 CATEGORY_SQL 裡寫死的那幾段
    for raw in ['{"category": "核心通識"}', '{"category": "通識\' OR \'1\'=\'1"}', '{"category": 4}']:
        check(_rejected(raw), f"不認得的類別擋下:{raw}")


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

    # LIKE 的萬用字元要跳脫:填 % 不能變成不篩,填 _ 不能對任何單位都成立(p16 LOW-4)
    check(_where({"unit": "%"})[1]["f_unit"] == "%\\%%", "unit 裡的 % 當普通字元")
    check(_where({"unit": "資_科"})[1]["f_unit"] == "%資\\_科%", "unit 裡的 _ 當普通字元")
    check(_where({"unit": "a\\b"})[1]["f_unit"] == "%a\\\\b%", "unit 裡的反斜線也跳脫")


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
        "point_min 大於 point_max": '{"point_min": 4, "point_max": 2}',
    }
    for name, raw in cases.items():
        check(_rejected(raw), name)
    check(not _rejected('{"point_min": 3, "point_max": 3}'), "point_min 等於 point_max 照常通過")


def _issue(obj) -> str:
    # JSON 輸入走 text_to_sql_tool 的 JSON 分支,不呼叫 LLM
    return text_to_sql_tool.invoke({"user_input": json.dumps(obj, ensure_ascii=False)})


def test_handle() -> None:
    print("[text_to_sql 只回代號,SQL 不經過 agent]")
    handle = _issue({"lang": "英文"})
    check(bool(_HANDLE.match(handle)), f"回傳的是代號而不是 SQL({handle})")
    check(resolve_filter(handle) == ("lang = %(f_lang)s", {"f_lang": "英文"}), "代號領得回 WHERE 與參數")
    check(resolve_filter(f"  {handle}\n") is not None, "前後多了空白也領得到")
    # 模型偶爾把代號包在反引號或引號裡(p16 LOW-1);只去掉頭尾,比對仍是完全相同
    check(resolve_filter(f"`{handle}`") is not None, "包在反引號裡也領得到")
    check(resolve_filter(f'"{handle}"') is not None, "包在引號裡也領得到")
    check(resolve_filter(f"{handle}' OR 1=1") is None, "代號後面接 SQL 仍領不到")
    check(_issue({"lang": "英文"}) != handle, "同一個條件每次發不同代號")
    check(bool(_HANDLE.match(_issue({}))), "沒有條件也發代號(領回空 WHERE)")

    check(resolve_filter("1=1 OR 1=1") is None, "SQL 字串不是代號,領不到")
    check(resolve_filter("filter-000000000000") is None, "沒發過的代號領不到")

    bad = _issue({"exclude_times": [{"weekday": "3) OR (1=1", "start_hour": 0, "end_hour": 24}]})
    check(bad.startswith("ERROR:"), "不合法的條件回 ERROR,不 raise、不發代號")
    check(text_to_sql_tool.invoke({"user_input": "3"}).startswith("ERROR:"), "JSON 但不是物件也回 ERROR")

    print("[代號快取有上限]")
    first = _issue({"category": "必修"})
    for _ in range(t2s._FILTER_CACHE_MAX):
        _issue({"category": "選修"})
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


def test_category_db() -> None:
    print("[課程類別實際查詢:結果真的屬於該類別(需要 PostgreSQL)]")
    if not db_available():
        skip(DB_SKIP_REASON)
        return
    import psycopg2

    from paths import DATABASE_URL
    from tools.retrieve import retrieve_tool

    def kinds_and_names(keyword: str, category: str) -> list[tuple[int, str]]:
        out = retrieve_tool.invoke(
            {"keyword": keyword, "top_k": 15, "sql_filter": _issue({"category": category})}
        )
        ids = re.findall(r"course_id: (\d{13})", out)
        if not ids:
            return []
        conn = psycopg2.connect(DATABASE_URL)
        try:
            cur = conn.cursor()
            cur.execute("SELECT DISTINCT kind, name FROM public.course WHERE id = ANY(%s)", (ids,))
            return cur.fetchall()
        finally:
            conn.close()

    # 舊對照下,這幾題拿到的分別是 8/8 群修、8/8 通識(2026-12-06 用 gemma4:e2b 實測)
    rows = kinds_and_names("通識", "通識")
    check(bool(rows) and all(k in (0, 4) for k, _ in rows), f"通識:{len(rows)} 門全是 kind 0/4")
    rows = kinds_and_names("體育", "體育")
    check(bool(rows) and all(n.startswith("體育") for _, n in rows), f"體育:{len(rows)} 門全是體育課")
    rows = kinds_and_names("程式設計", "必修")
    check(
        bool(rows) and all(k == 1 and not n.startswith("體育") for k, n in rows),
        f"必修:{len(rows)} 門全是 kind 1 且沒有體育課",
    )
    rows = kinds_and_names("資訊", "群修")
    check(bool(rows) and all(k == 3 for k, _ in rows), f"群修:{len(rows)} 門全是 kind 3")


if __name__ == "__main__":
    test_benign()
    test_category()
    test_attacks()
    test_out_of_range()
    test_handle()
    test_retrieve_wiring()
    test_category_db()
    print(f"\n結果:{_PASS} passed, {_FAIL} failed, {_SKIP} skipped")
    raise SystemExit(1 if _FAIL else 0)
