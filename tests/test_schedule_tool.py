"""段 2 tool wrapper 驗證:schedule_tool / registry。

跑:`uv run python -m tests.test_schedule_tool`(在 CourseLangChain/ 下)

schedule_tool 用 PostgreSQL 裡的真實課程 id。
"""
from __future__ import annotations

import paths
from tools.schedule_tool import _split_ids, schedule_tool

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


def _real_ids(n: int = 8) -> list[str]:
    """從 PostgreSQL 取幾個真實課程 id。

    拿不到就回空清單,呼叫端會把該案例標成略過 —— 純執行期的 repo 不該因為
    缺資料成品而測試失敗。
    """
    try:
        import psycopg2

        conn = psycopg2.connect(paths.DATABASE_URL)
        cur = conn.cursor()
        cur.execute(
            "SELECT id FROM public.course "
            "WHERE y = %s AND s = %s AND time_raw NOT IN ('','未定或彈性') "
            "AND point > 0 LIMIT %s",
            (paths.COURSE_YEAR, paths.COURSE_SEMESTER, n),
        )
        rows = cur.fetchall()
        cur.close()
        conn.close()
        return [r[0] for r in rows]
    except Exception:
        return []


def test_split_ids() -> None:
    print("[_split_ids]")
    check(_split_ids("1,2, 3") == ["1", "2", "3"], "逗號+空白分隔")
    check(_split_ids("1\n2、3 4") == ["1", "2", "3", "4"], "換行/頓號/空白混合")
    check(_split_ids("1,1,2") == ["1", "2"], "去重保序")
    check(_split_ids("  ") == [], "全空白 → 空清單")


def test_schedule_tool_happy() -> None:
    print("[schedule_tool 正常路徑]")
    ids = _real_ids(8)
    if not ids:
        print("    (略過:拿不到真實課程資料 —— 先起 postgres)")
        return
    check(len(ids) >= 4, f"取得 {len(ids)} 個真實 id")
    out = schedule_tool.invoke(
        {"course_ids": ",".join(ids), "min_credits": 2, "max_credits": 12, "max_results": 3}
    )
    check(not out.startswith("ERROR"), "正常輸入不回 ERROR")
    check("方案" in out and "| 課程名稱 |" in out, "輸出含 Markdown 課表方案")
    check("學分" in out, "輸出含學分欄位")
    print("    --- 範例輸出(前 400 字)---")
    print("    " + out[:400].replace("\n", "\n    "))


def test_schedule_tool_errors() -> None:
    print("[schedule_tool 錯誤/邊界]")
    check(schedule_tool.invoke({"course_ids": ""}).startswith("ERROR"), "空 id → ERROR")
    check(
        schedule_tool.invoke({"course_ids": "0000000000000"}).startswith("ERROR"),
        "全找不到的 id → ERROR",
    )
    check(
        schedule_tool.invoke(
            {"course_ids": "1", "min_credits": 20, "max_credits": 5}
        ).startswith("ERROR"),
        "下限 > 上限 → ERROR",
    )
    # 不可能達成的學分 → 給說明而非 ERROR
    ids = _real_ids(5)
    if not ids:
        print("    (略過學分過高案例:拿不到真實課程資料)")
        return
    hint = schedule_tool.invoke(
        {"course_ids": ",".join(ids), "min_credits": 999, "max_credits": 9999}
    )
    check(not hint.startswith("ERROR") and "排不出" in hint, "學分過高 → 回說明(非 ERROR)")


def test_registry() -> None:
    print("[registry 註冊]")
    from tools.registry import all_tools

    names = {getattr(t, "name", "") for t in all_tools()}
    check("schedule_tool" in names, "schedule_tool 已註冊")
    check("retrieve_tool" in names, "retrieve_tool 已註冊")


if __name__ == "__main__":
    test_split_ids()
    test_schedule_tool_happy()
    test_schedule_tool_errors()
    test_registry()
    print(f"\n結果:{_PASS} passed, {_FAIL} failed")
    raise SystemExit(1 if _FAIL else 0)
