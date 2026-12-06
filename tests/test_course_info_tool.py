"""course_facts_tool 的純函數測試(不需要資料庫)。

    uv run python -m tests.test_course_facts

沿用專案既有的 standalone 風格(自帶 check + 報表,不依賴 pytest)。

這支工具讓 Brain Agent 用 course_id 直接查資料庫,所以安全邊界全在輸入檢查:
課號格式、數量上限、欄位白名單。這些規則壞掉時查詢不會報錯,只會多查或查錯,
因此用測試釘住。
"""
from __future__ import annotations

from tools.course_facts_core import (
    DEFAULT_FIELDS,
    MAX_IDS,
    format_facts,
    parse_course_ids,
    parse_fields,
)

_PASS = 0
_FAIL = 0


def check(cond: bool, msg: str) -> None:
    global _PASS, _FAIL
    if cond:
        _PASS += 1
        print(f"  ✓ {msg}")
    else:
        _FAIL += 1
        print(f"  ✗ FAIL: {msg}")


ID_A = "1141234567890"
ID_B = "1149876543210"


def test_parse_course_ids() -> None:
    print("[parse_course_ids]")
    ids, bad, over = parse_course_ids(f"{ID_A}, {ID_B}")
    check(ids == [ID_A, ID_B] and bad == [], "逗號分隔、去空白、保留順序")

    ids, bad, over = parse_course_ids(f"{ID_A}，{ID_B}、{ID_A}")
    check(ids == [ID_A, ID_B], "全形逗號與頓號也能分隔,重複的只留第一個")

    ids, bad, over = parse_course_ids(f"{ID_A}, 123, abc'; DROP TABLE x;--")
    check(ids == [ID_A], "只收 13 碼純數字")
    check("123" in bad and "abc';" in bad, "格式不對的片段另外回報,不會被丟掉而不說")

    many = ",".join(str(1140000000000 + i) for i in range(MAX_IDS + 5))
    ids, bad, over = parse_course_ids(many)
    check(len(ids) == MAX_IDS, f"最多 {MAX_IDS} 門")
    check(over == 5, "超過上限的門數回報給呼叫端")

    ids, bad, over = parse_course_ids("")
    check(ids == [] and bad == [], "空字串回空清單")


def test_parse_fields() -> None:
    print("[parse_fields]")
    fields, unknown = parse_fields("")
    check(fields == DEFAULT_FIELDS and unknown == [], "空字串用預設欄位")

    fields, unknown = parse_fields("grading, aspects")
    check(fields == ("basic", "grading", "aspects"), "basic 一定在,其餘照白名單順序")

    fields, unknown = parse_fields("grading, password, 1=1")
    check(fields == ("basic", "grading"), "白名單外的欄位不查")
    check(unknown == ["password", "1=1"], "白名單外的欄位回報給模型")


def _course(**kw) -> dict:
    base = {
        "course_id": ID_A, "name": "機器學習", "teachers": "王小明", "time_raw": "三234",
        "credits": 3.0, "lang": "中文", "kind_label": "選修", "ge_category": None,
        "dept_name": "資訊科學系", "classroom_raw": "大仁 200", "enroll_count": 45,
        "enroll_limit": 60, "url": "https://example.edu/syllabus", "eval_reliable": 1,
        "teach_lecture": 60, "teach_discussion": 20, "teach_group": 20, "teach_elearning": 0,
        "ai_policy": None,
    }
    base.update(kw)
    return base


def test_format_basic_and_order() -> None:
    print("[format_facts:基本欄位與順序]")
    data = {
        ID_B: {"course": _course(course_id=ID_B, name="資料庫系統")},
        ID_A: {"course": _course()},
    }
    out = format_facts([ID_A, ID_B], data, ("basic",))
    check(out.index("機器學習") < out.index("資料庫系統"), "照傳入的課號順序輸出")
    check("45/60" in out, "修課人數/上限")
    check("https://example.edu/syllabus" in out, "附大綱連結")


def test_format_cancelled() -> None:
    print("[format_facts:停開]")
    out = format_facts([ID_A], {ID_A: {"course": _course(cancelled=1)}}, ("basic",))
    check("停開" in out, "停開的課明確標出")
    out = format_facts([ID_A], {ID_A: {"course": _course(cancelled=0)}}, ("basic",))
    check("停開" not in out, "沒停開的課不標")


def test_format_missing() -> None:
    print("[format_facts:查不到]")
    out = format_facts([ID_A, ID_B], {ID_A: {"course": _course()}}, ("basic",))
    check(ID_B in out and "本學期資料中沒有" in out, "查不到的課號明確列出")


def test_format_grading() -> None:
    print("[format_facts:評分方式]")
    data = {ID_A: {"course": _course(), "eval_items": [
        {"label": "期末報告", "pct": 40.0}, {"label": "期中考", "pct": 30.0}, {"label": "作業", "pct": None}]}}
    out = format_facts([ID_A], data, ("basic", "grading"))
    check("期末報告 40%" in out and "期中考 30%" in out, "有比例的附比例")
    check("作業" in out, "沒寫比例的照列")

    data = {ID_A: {"course": _course(eval_reliable=0), "eval_items": []}}
    out = format_facts([ID_A], data, ("basic", "grading"))
    check("大綱未註明" in out, "大綱沒寫評分方式時標 大綱未註明,不猜")


def test_format_teaching() -> None:
    print("[format_facts:授課方式]")
    out = format_facts([ID_A], {ID_A: {"course": _course()}}, ("basic", "teaching"))
    check("講述 60%" in out and "討論 20%" in out, "授課比例")
    check("數位" not in out, "0% 的方式不列")


def test_format_aspects() -> None:
    print("[format_facts:評鑑面向]")
    data = {ID_A: {"course": _course(), "aspects": {"workload": 4.0, "attendance": 2.0, "grading": 5.0}}}
    out = format_facts([ID_A], data, ("basic", "aspects"))
    check("負擔 4" in out and "歷屆評鑑" in out, "評鑑抽出的面向標來源")
    check("出席佔分 2" in out and "大綱" in out, "大綱算出的面向標來源")
    check("grading" not in out and "給分" not in out, "沒經過人工驗證的面向不輸出")

    data = {ID_A: {"course": _course(), "aspects": {}}}
    out = format_facts([ID_A], data, ("basic", "aspects"))
    check("沒有評鑑面向資料" in out, "沒有資料時明講")


def test_format_restrictions() -> None:
    print("[format_facts:修課限制與先修]")
    data = {ID_A: {"course": _course(),
                   "restrictions": [{"type": "dept", "value": "資訊科學系", "polarity": "only", "hard": 1}],
                   "prereqs": [{"mention": "資料結構"}]}}
    out = format_facts([ID_A], data, ("basic", "restrictions"))
    check("資訊科學系" in out and "先修" in out and "資料結構" in out, "限制與先修都列出")

    data = {ID_A: {"course": _course(), "restrictions": [], "prereqs": []}}
    out = format_facts([ID_A], data, ("basic", "restrictions"))
    check("大綱未列" in out, "沒有限制時明講")


def test_format_truncates_long_text() -> None:
    print("[format_facts:長文字截斷]")
    data = {ID_A: {"course": _course(), "weekly": [{"topic": "x" * 500}] * 30}}
    out = format_facts([ID_A], data, ("basic", "weekly"))
    check(len(out) < 3000, "每週主題截斷,不把整份大綱塞給模型")


def test_fetch_against_db() -> None:
    """有 v4 資料的資料庫才跑:確認固定 SQL 的表名、欄位名與真實 schema 對得上。"""
    print("[fetch_facts:真實資料庫]")
    try:
        import psycopg2

        import paths
        from tools.course_facts import fetch_facts

        conn = psycopg2.connect(paths.DATABASE_URL, connect_timeout=3)
        try:
            cur = conn.cursor()
            cur.execute("SELECT to_regclass('v4.course') IS NOT NULL")
            if not cur.fetchone()[0]:
                print("    (略過:資料庫沒有 v4 schema)")
                return
            cur.execute("SELECT course_id FROM v4.course ORDER BY course_id LIMIT 3")
            ids = [r[0] for r in cur.fetchall()]
        finally:
            conn.close()
    except Exception as e:  # noqa: BLE001
        print(f"    (略過:連不上資料庫 {type(e).__name__})")
        return
    from tools.course_facts_core import ALL_FIELDS

    data = fetch_facts(ids, ALL_FIELDS)
    check(set(data) == set(ids), "查得到資料庫裡實際存在的課號")
    out = format_facts(ids, data, ALL_FIELDS)
    check(all(cid in out for cid in ids), "每門課都有輸出")
    check(fetch_facts(["0000000000000"], ("basic",)) == {}, "不存在的課號回空,不報錯")


def main() -> None:
    test_parse_course_ids()
    test_parse_fields()
    test_format_basic_and_order()
    test_format_cancelled()
    test_format_missing()
    test_format_grading()
    test_format_teaching()
    test_format_aspects()
    test_format_restrictions()
    test_format_truncates_long_text()
    test_fetch_against_db()
    print(f"\n結果:{_PASS} 通過,{_FAIL} 失敗")
    if _FAIL:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
