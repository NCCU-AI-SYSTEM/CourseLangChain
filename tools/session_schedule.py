"""每個 session 一份「已排定課表」,供聊天介面的課表面板與 agent 共用。

定位:這是**對話之外的第二份記憶**。checkpointer 記的是對話訊息,這裡記的是
使用者實際敲定的課表——使用者可能在面板上手動增刪,那些動作不經過 LLM,
所以不能只靠對話歷史還原。

一致性原則(與 harness 同調):衝堂判斷、學分計算一律走 `scheduler.py` 的純函數,
不讓 LLM 自己算。面板改的和 agent 改的是同一份資料、同一套規則。

隱私:純記憶體、per-session,程序重啟即清空,與 in-memory checkpointer 一致。
"""
from __future__ import annotations

import sqlite3
import threading
from warnings import deprecated

from paths import (
    COURSE_SEMESTER,
    COURSE_YEAR,
    DATA_DB,
    DATABASE_URL,
    SQLITE_DEPRECATION_MSG,
    USE_SQLITE,
)
from tools import course_code
from tools.scheduler import CourseSlot, has_conflict, make_course

# session_id -> 已排定的 course_id 清單(保序)
_STORE: dict[str, list[str]] = {}
# 多個 request 可能同時改同一份課表(面板 + 聊天),用鎖保護
_LOCK = threading.Lock()

# 一份課表最多幾門,防止誤用把記憶體撐爆
MAX_COURSES = 30


def _fetch_course(course_id: str, db_path: str = DATA_DB) -> CourseSlot | None:
    """依 13 碼 id 取單門課;鎖當前學年學期,避免撈到歷年同名課。"""
    cid = str(course_id).strip()
    row = _fetch_course_sqlite(cid, db_path) if USE_SQLITE else _fetch_course_pg(cid)
    return make_course(row[0], row[1], row[2], row[3], row[4]) if row else None


@deprecated(SQLITE_DEPRECATION_MSG)
def _fetch_course_sqlite(course_id: str, db_path: str):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(
            "SELECT id, name, point, time, teacher FROM COURSE "
            "WHERE id = ? AND y = ? AND s = ?",
            (course_id, COURSE_YEAR, COURSE_SEMESTER),
        ).fetchone()
    finally:
        conn.close()


def _fetch_course_pg(course_id: str):
    # PostgreSQL 的時間欄位叫 time_raw,不是 time —— 直接 SELECT time 會 UndefinedColumn
    import psycopg2

    conn = psycopg2.connect(DATABASE_URL)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT id, name, point, time_raw AS time, teacher FROM public.course "
            "WHERE id = %s AND y = %s AND s = %s",
            (course_id, COURSE_YEAR, COURSE_SEMESTER),
        )
        row = cur.fetchone()
        cur.close()
        return row
    finally:
        conn.close()


def available_terms(db_path: str = DATA_DB) -> list[dict]:
    """回 data.db 裡**實際有課程資料**的學期(新到舊),供課表面板的學期選單使用。

    刻意不寫死年份範圍:寫死的話使用者會選到沒有資料的學期,拿到「找不到課程代碼」
    而誤以為是 bug。目前 data.db 只有 114-2,所以選單只會有一個選項——這是誠實的,
    日後灌入其他學期的資料,選單自動變多、前端不必改。
    """
    rows = _terms_sqlite(db_path) if USE_SQLITE else _terms_pg()
    return [{"value": f"{y}{s}", "year": y, "semester": s, "count": n} for y, s, n in rows]


@deprecated(SQLITE_DEPRECATION_MSG)
def _terms_sqlite(db_path: str):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(
            "SELECT y, s, COUNT(DISTINCT id) FROM COURSE "
            "GROUP BY y, s ORDER BY y DESC, s DESC"
        ).fetchall()
    finally:
        conn.close()


def _terms_pg():
    import psycopg2

    conn = psycopg2.connect(DATABASE_URL)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT y, s, COUNT(DISTINCT id) FROM public.course "
            "GROUP BY y, s ORDER BY y DESC, s DESC"
        )
        rows = cur.fetchall()
        cur.close()
        return rows
    finally:
        conn.close()


def normalize_course_id(raw: str | None, term: str | None = None) -> str:
    """把使用者輸入的課程代碼補成 13 碼。

    全校課程查詢系統顯示的是 **9 碼科目代號**,但課表用的是 **13 碼**(4 碼學期 + 9 碼)。
    使用者直接複製 9 碼貼進面板時,用選單選的學期把前綴補上。

    - 先去空白、轉大寫(資料庫的課號一律大寫)
    - 9 碼科目代號(可含大寫字母,如 044M01001、ZU1850001)→ 補上 term(沒給就用目前系統鎖定的學期)
    - 其他一律原樣回傳:13 碼本身已含學期前綴;長度不對的就交給 _fetch_course 回「找不到」
    """
    cid = course_code.clean(raw)
    if course_code.is_subject_code(cid):
        prefix = "".join(str(term or "").split()) or f"{COURSE_YEAR}{COURSE_SEMESTER}"
        return f"{prefix}{cid}"
    return cid


def _fetch_many(ids: list[str], db_path: str = DATA_DB) -> list[CourseSlot]:
    """依 id 清單取課,回傳順序與 ids 一致(查不到的略過)。"""
    if not ids:
        return []
    rows = _fetch_many_sqlite(ids, db_path) if USE_SQLITE else _fetch_many_pg(ids)
    found = {str(r[0]): r for r in rows}
    return [make_course(*found[i]) for i in ids if i in found]


# P0-6 的回覆核對每個最終答案都查一次;資料庫卡住時,回覆不能跟著卡住。
LOOKUP_TIMEOUT_SEC = 2.0


def existing_course_ids(ids: list[str], db_path: str = DATA_DB,
                        timeout_sec: float | None = LOOKUP_TIMEOUT_SEC) -> set[str]:
    """回傳 `ids` 中確實存在於當期(鎖 y/s)的課號。資料庫錯誤照常 raise,由呼叫端決定怎麼處理。

    PostgreSQL 連線與查詢各有 `timeout_sec` 上限(None 表示不設)。libpq 的連線上限最少 2 秒,
    所以預設值下最壞約 4 秒(連線 2 秒加查詢 2 秒)。
    """
    ids = list(dict.fromkeys(ids))
    if not ids:
        return set()
    rows = _fetch_many_sqlite(ids, db_path) if USE_SQLITE else _fetch_many_pg(ids, timeout_sec)
    return {str(r[0]) for r in rows}


@deprecated(SQLITE_DEPRECATION_MSG)
def _fetch_many_sqlite(ids: list[str], db_path: str):
    placeholders = ",".join("?" for _ in ids)
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(
            f"SELECT id, name, point, time, teacher FROM COURSE "
            f"WHERE id IN ({placeholders}) AND y = ? AND s = ?",
            [*ids, COURSE_YEAR, COURSE_SEMESTER],
        ).fetchall()
    finally:
        conn.close()


def _fetch_many_pg(ids: list[str], timeout_sec: float | None = None):
    import math

    import psycopg2

    placeholders = ",".join("%s" for _ in ids)
    limits = {} if timeout_sec is None else {
        "connect_timeout": max(2, math.ceil(timeout_sec)),  # libpq 小於 2 秒會當成 2 秒
        "options": f"-c statement_timeout={int(timeout_sec * 1000)}",
    }
    conn = psycopg2.connect(DATABASE_URL, **limits)
    try:
        cur = conn.cursor()
        cur.execute(
            f"SELECT id, name, point, time_raw AS time, teacher FROM public.course "
            f"WHERE id IN ({placeholders}) AND y = %s AND s = %s",
            [*ids, COURSE_YEAR, COURSE_SEMESTER],
        )
        rows = cur.fetchall()
        cur.close()
        return rows
    finally:
        conn.close()


def get_schedule(session_id: str, db_path: str = DATA_DB) -> list[CourseSlot]:
    """取這個 session 目前已排定的課(依加入順序)。"""
    with _LOCK:
        ids = list(_STORE.get(session_id, []))
    return _fetch_many(ids, db_path)


def total_credits(courses: list[CourseSlot]) -> float:
    return round(sum(c.credits for c in courses), 1)


def add_course(session_id: str, course_id: str, db_path: str = DATA_DB) -> dict:
    """加一門課進課表;**衝堂、或是同一門課的另一個班,都會覆蓋掉舊的那幾門**。

    Returns:
        {"ok": bool, "added": CourseSlot|None, "removed": [CourseSlot],
         "removed_reasons": {course_id: "same_name"|"conflict"},
         "error": str|None, "already": bool}
    """
    course_id = str(course_id).strip()
    if not course_id:
        return {
            "ok": False, "added": None, "removed": [], "removed_reasons": {},
            "error": "缺少課程代碼", "already": False,
        }

    course = _fetch_course(course_id, db_path)
    if course is None:
        return {
            "ok": False, "added": None, "removed": [], "removed_reasons": {}, "already": False,
            "error": f"找不到課程代碼 {course_id}(本學期 {COURSE_YEAR}-{COURSE_SEMESTER} 無此課)",
        }

    with _LOCK:
        current_ids = list(_STORE.get(session_id, []))
        if course_id in current_ids:
            return {
                "ok": True, "added": course, "removed": [], "removed_reasons": {},
                "error": None, "already": True,
            }
        if len(current_ids) >= MAX_COURSES:
            return {
                "ok": False, "added": None, "removed": [], "removed_reasons": {}, "already": False,
                "error": f"課表已達上限 {MAX_COURSES} 門,請先移除部分課程",
            }

        existing = _fetch_many(current_ids, db_path)
        # 舊課讓位的兩種情形:
        # 1. same_name —— 同一門課的另一個班。一張課表只能有一門,與 scheduler.py
        #    `validate_schedule` 的「重複修課」規則同調;沒有這條的話,排課排不出來的
        #    組合(schedule_tool 的 DFS 會跳過同名),手動加課卻塞得進來。
        #    時間不衝突也要換,所以先判它——選課系統本來就不讓你同時修兩班。
        # 2. conflict —— 時間重疊。時間未定的課 slots 為空,不與任何課衝突,故不受影響。
        removed_reasons: dict[str, str] = {}
        for c in existing:
            if c.name == course.name:
                removed_reasons[c.course_id] = "same_name"
            elif has_conflict(c, course):
                removed_reasons[c.course_id] = "conflict"
        removed = [c for c in existing if c.course_id in removed_reasons]

        _STORE[session_id] = [
            i for i in current_ids if i not in removed_reasons
        ] + [course_id]

    return {
        "ok": True,
        "added": course,
        "removed": removed,
        "removed_reasons": removed_reasons,
        "error": None,
        "already": False,
    }


def remove_course(session_id: str, course_id: str) -> bool:
    """從課表移除一門課。回傳是否真的移除了。"""
    course_id = str(course_id).strip()
    with _LOCK:
        current = _STORE.get(session_id, [])
        if course_id not in current:
            return False
        _STORE[session_id] = [i for i in current if i != course_id]
        return True


def clear_schedule(session_id: str) -> None:
    with _LOCK:
        _STORE.pop(session_id, None)


def to_dicts(courses: list[CourseSlot]) -> list[dict]:
    """轉成前端面板用的 JSON 結構。"""
    return [
        {
            "course_id": c.course_id,
            "name": c.name,
            "credits": c.credits,
            "time": c.time_str,
            "teacher": c.teacher,
            # 面板畫週課表用:[["三","2"], ...]
            "slots": sorted([wd, p] for wd, p in c.slots),
        }
        for c in courses
    ]


def format_markdown(courses: list[CourseSlot]) -> str:
    """給 agent 讀的課表文字。"""
    if not courses:
        return "目前課表是空的(使用者還沒排定任何課程)。"
    lines = [
        f"目前已排定 {len(courses)} 門課,共 {total_credits(courses):g} 學分:",
        "",
        "| 課程代碼 | 課名 | 時間 | 教師 | 學分 |",
        "|---|---|---|---|---|",
    ]
    for c in courses:
        lines.append(
            f"| {c.course_id} | {c.name} | {c.time_str or '(時間未定)'} "
            f"| {c.teacher or '-'} | {c.credits:g} |"
        )
    return "\n".join(lines)
