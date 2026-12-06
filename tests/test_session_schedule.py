"""session 課表(面板 + my_schedule_tool 共用狀態)測試。

跑:`.venv/bin/python -m tests.test_session_schedule`(在 CourseLangChain/ 下)

用**真實 PostgreSQL** 取課(先 `docker compose up -d postgres`),只讀不寫;
課表本身是純記憶體,測完 clear 掉。
"""
from __future__ import annotations

import psycopg2

from paths import COURSE_SEMESTER, COURSE_YEAR, DATABASE_URL
from tests._helpers import DB_SKIP_REASON, db_available
from tools import session_schedule as store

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


def _course_rows(limit: int | None = None) -> list[tuple[str, str, str]]:
    """本學期有上課時間的課:(id, name, time)。

    PostgreSQL 的時間欄位叫 time_raw(跟 tools/session_schedule.py 的查法一致)。
    """
    sql = (
        "SELECT id, name, time_raw FROM public.course WHERE y = %s AND s = %s "
        "AND time_raw IS NOT NULL AND time_raw != '' ORDER BY id"
    )
    if limit:
        sql += f" LIMIT {int(limit)}"
    conn = psycopg2.connect(DATABASE_URL)
    try:
        cur = conn.cursor()
        cur.execute(sql, (COURSE_YEAR, COURSE_SEMESTER))
        rows = cur.fetchall()
        cur.close()
        return rows
    finally:
        conn.close()


def _pick_courses() -> tuple[str, str, str]:
    """從真實 DB 挑三門課:A 與 B 時間完全相同(必衝堂),C 與 A 不衝堂。

    三門課**兩兩不同名**:同名課現在會被當成「同一門課的另一個班」互相替換,
    若挑到同名的組合,衝堂/並存這兩條測試就會測到錯誤的原因(甚至假性失敗)。
    """
    rows = _course_rows(limit=4000)

    name_of = {cid: n for cid, n, _t in rows}
    by_time: dict[str, list[str]] = {}
    for cid, _name, t in rows:
        by_time.setdefault(t, []).append(cid)

    # 找一組同時段、但不同名的兩門課(確保被移除的原因是衝堂,不是同名)
    a, b = next(
        (c1, c2)
        for ids in by_time.values()
        for c1 in ids
        for c2 in ids
        if c1 != c2 and name_of[c1] != name_of[c2]
    )
    a_time = next(t for t, ids in by_time.items() if a in ids)

    # 找一門完全不共用星期、且與 A 不同名的課,確保能並存
    a_weekdays = {ch for ch in a_time if ch in "一二三四五六日"}
    c = next(
        ids[0]
        for t, ids in by_time.items()
        if not ({ch for ch in t if ch in "一二三四五六日"} & a_weekdays)
        and name_of[ids[0]] != name_of[a]
    )
    return a, b, c


def _pick_same_name_pair() -> tuple[str, str]:
    """挑同名、但星期完全不重疊的兩門課 —— 也就是「同一門課的不同班,時間不衝突」。

    這正是舊行為漏掉的情形:時間不衝突所以 has_conflict 放行,但實際上選課系統
    不讓你同時修兩班。
    """
    rows = _course_rows()

    def weekdays(t: str) -> set[str]:
        return {ch for ch in t if ch in "一二三四五六日"}

    by_name: dict[str, list[tuple[str, str]]] = {}
    for cid, name, t in rows:
        by_name.setdefault(name, []).append((cid, t))

    for items in by_name.values():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                (id1, t1), (id2, t2) = items[i], items[j]
                if id1 != id2 and not (weekdays(t1) & weekdays(t2)):
                    return id1, id2
    raise RuntimeError("DB 中找不到「同名且星期不重疊」的兩門課,無法測試同名替換")


SID = "test-session-schedule"
# 測試用課程要從真實資料庫挑;連不上就整個檔略過(見 __main__),不在 import 時就崩潰
if db_available():
    A, B, C = _pick_courses()
    D1, D2 = _pick_same_name_pair()


def test_add_and_view() -> None:
    print("[加課 / 查看]")
    store.clear_schedule(SID)
    check(store.get_schedule(SID) == [], "初始課表為空")

    r = store.add_course(SID, A)
    check(r["ok"] and not r["already"], "加入第一門課成功")
    check(len(store.get_schedule(SID)) == 1, "課表有 1 門課")

    # 重複加同一門
    r = store.add_course(SID, A)
    check(r["already"], "重複加入同一門 → 標記 already")
    check(len(store.get_schedule(SID)) == 1, "重複加入不會變成 2 門")


def test_conflict_overwrites() -> None:
    print("[衝堂覆蓋]")
    store.clear_schedule(SID)
    store.add_course(SID, A)
    r = store.add_course(SID, B)  # B 與 A 同時段

    check(r["ok"], "加入衝堂課仍然成功(覆蓋語意)")
    check(len(r["removed"]) == 1, "回報有 1 門被移除")
    check(r["removed"][0].course_id == A, "被移除的正是衝堂的舊課")
    check(r["removed_reasons"].get(A) == "conflict", "移除原因標記為 conflict")
    ids = [c.course_id for c in store.get_schedule(SID)]
    check(ids == [B], f"課表只剩新課(得到 {ids})")


def test_same_name_overwrites() -> None:
    print("[同名課替換 —— 同一門課的另一個班,時間不衝突也要換掉]")
    store.clear_schedule(SID)
    store.add_course(SID, D1)
    r = store.add_course(SID, D2)

    check(r["ok"], "加入同名課仍然成功(替換語意)")
    check(len(r["removed"]) == 1, "回報有 1 門被移除")
    check(r["removed"][0].course_id == D1, "被移除的正是同名的舊課")
    check(r["removed_reasons"].get(D1) == "same_name", "移除原因標記為 same_name")
    ids = [c.course_id for c in store.get_schedule(SID)]
    check(ids == [D2], f"課表只剩新加入的那一班(得到 {ids})")


def test_no_conflict_coexists() -> None:
    print("[不衝堂則並存]")
    store.clear_schedule(SID)
    store.add_course(SID, A)
    r = store.add_course(SID, C)
    check(not r["removed"], "不衝堂 → 沒有課被移除")
    check(len(store.get_schedule(SID)) == 2, "兩門課並存")


def test_terms_and_id_normalize() -> None:
    print("[學期選單 / 課程代碼補齊]")
    terms = store.available_terms()
    check(len(terms) > 0, f"至少回一個學期(得到 {[t['value'] for t in terms]})")
    check(
        all(len(t["value"]) == 4 and t["count"] > 0 for t in terms),
        "每個學期都是 4 碼且有課程數",
    )
    current = f"{COURSE_YEAR}{COURSE_SEMESTER}"
    check(
        any(t["value"] == current for t in terms),
        f"目前鎖定的學期 {current} 有出現在選單裡",
    )

    # 9 碼(全校課程查詢系統複製來的)補上選單學期 → 13 碼
    nine = A[4:]
    check(store.normalize_course_id(nine, current) == A, "9 碼 + 學期 → 補成 13 碼")
    check(store.normalize_course_id(nine) == A, "沒給學期時用系統目前的學期補")
    check(store.normalize_course_id(A, "1131") == A, "13 碼原樣通過(不被學期覆寫)")
    check(store.normalize_course_id(f"  {nine} ", current) == A, "前後空白會被清掉")
    check(store.normalize_course_id("", current) == "", "空字串仍是空的(交給上層回錯誤)")
    check(store.normalize_course_id("044-01001", current) == "044-01001", "不是科目代號形狀的 9 碼不補")

    # 補齊後真的加得進課表
    store.clear_schedule(SID)
    r = store.add_course(SID, store.normalize_course_id(nine, current))
    check(r["ok"], "用 9 碼補齊後可以成功加課")
    store.clear_schedule(SID)

    # 科目代號含大寫字母的課(例 044M01001、ZU1850001)也要補得起來、加得進去
    with psycopg2.connect(DATABASE_URL) as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT id FROM public.course WHERE y = %s AND s = %s AND id ~ '[A-Z]' "
            "AND time_raw IS NOT NULL AND time_raw <> '' ORDER BY id LIMIT 1",
            (COURSE_YEAR, COURSE_SEMESTER),
        )
        row = cur.fetchone()
    if row is None:
        print("  - 略過:這學期沒有含字母的課號")
        return
    letter_id = row[0]
    check(store.normalize_course_id(letter_id[4:].lower(), current) == letter_id,
          f"含字母的 9 碼(小寫貼上也行)補成 {letter_id}")
    r = store.add_course(SID, store.normalize_course_id(letter_id[4:], current))
    check(r["ok"], f"含字母的課 {letter_id} 可以加進課表")
    store.clear_schedule(SID)


def test_remove_and_clear() -> None:
    print("[移除 / 清空]")
    store.clear_schedule(SID)
    store.add_course(SID, A)
    store.add_course(SID, C)

    check(store.remove_course(SID, A) is True, "移除存在的課回 True")
    check(store.remove_course(SID, A) is False, "再移除同一門回 False")
    check(len(store.get_schedule(SID)) == 1, "移除後剩 1 門")

    store.clear_schedule(SID)
    check(store.get_schedule(SID) == [], "清空後為空")


def test_session_isolation() -> None:
    print("[session 隔離]")
    store.clear_schedule(SID)
    store.clear_schedule(SID + "-other")
    store.add_course(SID, A)
    check(store.get_schedule(SID + "-other") == [], "另一個 session 看不到這份課表")
    store.clear_schedule(SID)


def test_bad_course_id() -> None:
    print("[錯誤課號]")
    store.clear_schedule(SID)
    r = store.add_course(SID, "9999999999999")
    check(not r["ok"] and r["error"], "不存在的課號回錯誤而非 crash")
    check(store.get_schedule(SID) == [], "失敗不會污染課表")

    r = store.add_course(SID, "")
    check(not r["ok"], "空課號回錯誤")


def test_tool_interface() -> None:
    print("[my_schedule_tool 介面]")
    from tools.my_schedule import my_schedule_tool

    cfg = {"configurable": {"thread_id": SID}}
    store.clear_schedule(SID)

    schema = my_schedule_tool.args_schema.model_json_schema().get("properties", {})
    check("config" not in schema, "config 不暴露給 LLM(session 由框架注入)")

    out = my_schedule_tool.invoke({"action": "view"}, config=cfg)
    check("空的" in out, "空課表回友善訊息")

    out = my_schedule_tool.invoke({"action": "add", "course_id": A}, config=cfg)
    check("已加入" in out, "加課成功訊息")

    out = my_schedule_tool.invoke({"action": "add", "course_id": B}, config=cfg)
    check("已移除" in out, "衝堂加課會說明移除了哪些課")

    out = my_schedule_tool.invoke({"action": "remove", "course_id": B}, config=cfg)
    check("已從課表移除" in out, "移除訊息")

    out = my_schedule_tool.invoke({"action": "bogus"}, config=cfg)
    check(out.startswith("ERROR"), "非法 action 回 ERROR 字串(不 raise)")

    out = my_schedule_tool.invoke({"action": "add"}, config=cfg)
    check(out.startswith("ERROR"), "add 缺 course_id 回 ERROR")

    # 沒有 session 時不該爆
    out = my_schedule_tool.invoke({"action": "view"}, config={"configurable": {}})
    check(out.startswith("ERROR"), "取不到 session 時回 ERROR 字串")

    store.clear_schedule(SID)


def test_credits_and_payload() -> None:
    print("[學分計算 / 前端 payload]")
    store.clear_schedule(SID)
    store.add_course(SID, A)
    store.add_course(SID, C)
    courses = store.get_schedule(SID)

    expected = round(sum(c.credits for c in courses), 1)
    check(store.total_credits(courses) == expected, "學分加總正確")

    payload = store.to_dicts(courses)
    check(len(payload) == 2, "payload 筆數正確")
    keys = set(payload[0])
    check(
        {"course_id", "name", "credits", "time", "teacher", "slots"} <= keys,
        f"payload 欄位齊全(得到 {sorted(keys)})",
    )
    check(all(isinstance(s, list) and len(s) == 2 for s in payload[0]["slots"]),
          "slots 是 [星期, 節次] 的清單(前端畫週課表用)")
    store.clear_schedule(SID)


if __name__ == "__main__":
    if not db_available():
        print(f"  ⊘ SKIP: {DB_SKIP_REASON}整個檔(所有案例都要用真實課程)")
        print("\n結果:0 passed, 0 failed, 1 skipped")
        raise SystemExit(0)
    print(
        f"(測試用課程:A={A} B={B}(與A同時段) C={C}(與A不衝堂)"
        f" D1={D1} D2={D2}(與D1同名、星期不重疊))\n"
    )
    test_add_and_view()
    test_conflict_overwrites()
    test_same_name_overwrites()
    test_no_conflict_coexists()
    test_terms_and_id_normalize()
    test_remove_and_clear()
    test_session_isolation()
    test_bad_course_id()
    test_tool_interface()
    test_credits_and_payload()
    print(f"\n結果:{_PASS} passed, {_FAIL} failed")
    raise SystemExit(1 if _FAIL else 0)
