"""course_info_tool — 用 course_id 查一到多門課的資料,不再跑一次檢索。

選課端的流程是先搜尋、再讀取:retrieve_tool 找出候選(課名轉課號也在那裡,靠指名加分),
這支工具只收課號,回評分方式、授課方式、修課限制、面向分數、大綱原文等。
取代原本的 course_detail_tool(單門、可用課名查)與 course_facts_tool(0e5b9e8,未合併)。

安全設計(這支工具讓模型直接碰資料庫,所以邊界寫死在程式裡,不交給模型):
- 模型只能給課號與欄位名稱,不能給 SQL。查詢是固定的參數化 SQL(`= ANY(%s)`),
  大綱原文的欄名只來自 course_info_core.SYLLABUS_FIELDS 這張寫死的表。
- 課號形狀以 tools/course_code 為準,一次最多 MAX_IDS 門;欄位只收白名單。
- 只查 contract 鎖定的學期:其他學期的課號在查詢前就分出去,不回資料。
  課程卡片 API(tools/course_info.fetch_card)不受這條限制。
- 連線設成唯讀,另外設 statement_timeout,查詢卡住不會拖住整個 agent。
- 教師撰寫的內容包進外部資料標記;學生寫的評鑑留言原文不輸出(只輸出面向分數)。

純函數(輸入檢查、格式)在 course_info_core.py,這裡只做 I/O。
"""
from __future__ import annotations

import logging

from langchain_core.tools import tool

from course_search import SCHEMA
from paths import COURSE_SEMESTER, COURSE_YEAR, DATABASE_URL

from .course_info_core import (
    MAX_IDS,
    SYLLABUS_FIELDS,
    SYLLABUS_MAX_IDS,
    format_info,
    parse_course_ids,
    parse_fields,
    split_term,
)
from .registry import register_tool

logger = logging.getLogger(__name__)

_CONNECT_TIMEOUT_SEC = 3
_STATEMENT_TIMEOUT_MS = 3000
# 連線參數一次設好:連不上 3 秒放棄;每句 SQL 3 秒;交易一律唯讀。最多 8 句(含檢查表存在),
# 最壞約 25 秒,遠低於 harness 的總時限(AGENT_TIMEOUT_SEC,預設 600)。
_CONNECT_OPTIONS = f"-c statement_timeout={_STATEMENT_TIMEOUT_MS} -c default_transaction_read_only=on"
TERM = f"{COURSE_YEAR}{COURSE_SEMESTER}"

_COURSE_SQL = f"""
SELECT course_id, name, teachers, time_raw, credits, lang, kind_label, ge_category,
       dept_name, classroom_raw, enroll_count, enroll_limit, url, eval_reliable,
       teach_lecture, teach_discussion, teach_group, teach_elearning, ai_policy, cancelled
FROM {SCHEMA}.course WHERE course_id = ANY(%s)
"""
# 每個欄位群組要讀哪張表;沒被要求的群組不查。
# (放進結果的 key, 表名, SQL)。表名另外寫,用來先確認表存在(舊資料包可能沒有 aspect 表)。
_CHILD_SQL = {
    "grading": ("eval_items", f"{SCHEMA}.eval_item", f"SELECT course_id, label, pct FROM {SCHEMA}.eval_item "
                                              "WHERE course_id = ANY(%s) ORDER BY course_id, seq"),
    "aspects": ("aspects", f"{SCHEMA}.aspect", f"SELECT course_id, aspect, value FROM {SCHEMA}.aspect "
                                        "WHERE course_id = ANY(%s)"),
    "restrictions": ("restrictions", f"{SCHEMA}.restriction",
                     f"SELECT course_id, type, value, polarity, hard FROM {SCHEMA}.restriction "
                     "WHERE course_id = ANY(%s) ORDER BY course_id, id"),
    "weekly": ("weekly", f"{SCHEMA}.weekly", f"SELECT course_id, topic FROM {SCHEMA}.weekly "
                                      "WHERE course_id = ANY(%s) ORDER BY course_id, week"),
}
_PREREQ_SQL = f"SELECT course_id, mention FROM {SCHEMA}.prereq WHERE course_id = ANY(%s)"

class CourseStructMissing(Exception):
    """資料庫沒有 course_struct schema(資料包太舊)。訊息直接回給模型。"""


_NO_STRUCT = ("ERROR: 資料庫裡沒有課程結構化資料(course_struct.course)。"
          "請用 ops.deploy 換上 contract 第 10 版以後的資料包。")
_NAME_HINT = ("ERROR: course_info_tool 只收 13 碼課號,收到「{got}」。"
              "課名請先用 retrieve_tool 查,再把結果裡的 course_id 傳進來。")


def _table_exists(cur, name: str) -> bool:
    # cur 是 RealDictCursor:一列是 dict,要用欄名取值(用位置取會 KeyError: 0)
    cur.execute("SELECT to_regclass(%s) IS NOT NULL AS found", (name,))
    return bool(cur.fetchone()["found"])


def _attach(data: dict[str, dict], key: str, rows: list[dict]) -> None:
    for r in rows:
        d = data.get(r["course_id"])
        if d is None:
            continue
        if key == "aspects":
            d.setdefault("aspects", {})[r["aspect"]] = r["value"]
        else:
            d.setdefault(key, []).append(r)


def _split_prereqs(d: dict) -> None:
    """先修放進獨立一行:course_struct.prereq 的課名,加上 restriction 裡 type=prerequisite 的值。"""
    restr = d.get("restrictions", [])
    extra = [{"mention": r["value"]} for r in restr if r["type"] == "prerequisite" and r.get("value")]
    d["restrictions"] = [r for r in restr if r["type"] != "prerequisite"]
    d["prereqs"] = d.get("prereqs", []) + extra


def _attach_syllabus(cur, data: dict[str, dict], ids: list[str], fields: tuple[str, ...]) -> None:
    """大綱原文(public.course)。一門課在 public.course 可能有好幾列(分屬多個類別),內容相同。"""
    columns = [SYLLABUS_FIELDS[f][0] for f in fields if f in SYLLABUS_FIELDS]
    if not columns or not ids:
        return
    # 欄名只來自 SYLLABUS_FIELDS 這張寫死的表,不會有注入問題
    cur.execute(f"SELECT DISTINCT ON (id) id, {', '.join(columns)} FROM public.course "
                "WHERE id = ANY(%s) ORDER BY id", (ids,))
    for r in cur.fetchall():
        row = dict(r)
        data[row.pop("id")]["syllabus"] = row


def fetch_info(ids: list[str], fields: tuple[str, ...]) -> dict[str, dict]:
    """查資料庫,回 {course_id: {"course": {...}, "eval_items": [...], "syllabus": {...}, ...}}。

    大綱原文只查前 SYLLABUS_MAX_IDS 門(依 ids 的順序)。
    """
    import psycopg2
    import psycopg2.extras

    conn = psycopg2.connect(DATABASE_URL, connect_timeout=_CONNECT_TIMEOUT_SEC, options=_CONNECT_OPTIONS)
    conn.set_session(readonly=True)
    try:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        if not _table_exists(cur, f"{SCHEMA}.course"):
            raise CourseStructMissing(_NO_STRUCT)
        cur.execute(_COURSE_SQL, (ids,))
        data = {r["course_id"]: {"course": dict(r)} for r in cur.fetchall()}
        if not data:
            return data
        found = [cid for cid in ids if cid in data]
        for f in fields:
            if f not in _CHILD_SQL:
                continue
            key, table, sql = _CHILD_SQL[f]
            if _table_exists(cur, table):
                cur.execute(sql, (found,))
                _attach(data, key, [dict(r) for r in cur.fetchall()])
        if "restrictions" in fields:
            if _table_exists(cur, f"{SCHEMA}.prereq"):
                cur.execute(_PREREQ_SQL, (found,))
                _attach(data, "prereqs", [dict(r) for r in cur.fetchall()])
            for d in data.values():
                _split_prereqs(d)
        _attach_syllabus(cur, data, found[:SYLLABUS_MAX_IDS], fields)
        return data
    finally:
        conn.close()


@tool
def course_info_tool(course_ids: str, fields: str = "") -> str:
    """用課號查一到多門課的資料,給查課程細節、比較、推薦用。不會重新搜尋,只收課號。

    何時用:retrieve_tool 或先前對話已經給了課號之後,要回答某門課的細節、比較幾門課、
    挑出推薦,或回答「有沒有期中考 / 要不要分組 / 外系能不能修 / 要不要先修 / 教科書是什麼」時。
    只知道課名時先用 retrieve_tool 查出課號。只查本學期的課。

    參數:
    - course_ids: 逗號分隔的 13 碼 course_id,照 retrieve_tool 的結果原樣抄,最多 10 門,
      順序就是輸出順序
    - fields: 逗號分隔的欄位,留空用預設(basic,grading,teaching,restrictions)。
      可選 basic(課名、老師、時間、學分、語言、類別、人數、大綱連結,一定會給)、
      grading(評分項目與比例)、teaching(講述/討論/小組比例)、restrictions(修課限制與先修)、
      aspects(負擔、難度、分組、出席等 1–5 分與來源)、weekly(每週主題)、ai_policy(AI 使用規定)、
      objective(課程目標)、content(教學內容)、textbook(教科書)、
      evaluation(評分方式的大綱原文)、note(備註)、info(異動資訊)。
      後六項是大綱原文,每段截斷在 800 字,一次只給前 3 門。

    回傳:每門課一段 Markdown,課與課之間空一行。大綱沒寫的欄位標「大綱未註明」,不要自己補;
    面向分數標了來源(歷屆評鑑 / 大綱 / 選課人數),轉述時一併說明。
    找不到的課號與非本學期的課號在最後另外列出。
    """
    try:
        ids, bad, overflow = parse_course_ids(course_ids)
        wanted, unknown = parse_fields(fields)
        if not ids:
            return _NAME_HINT.format(got="、".join(bad[:5])) if bad else "ERROR: 沒有可查的課號。"
        notes = []
        if bad:
            notes.append(f"已略過格式不對的課號(要 13 碼): {'、'.join(bad[:5])}")
        if unknown:
            notes.append(f"已略過不支援的欄位: {'、'.join(unknown)}")
        if overflow:
            notes.append(f"一次最多查 {MAX_IDS} 門,後面 {overflow} 門未查。")
        current, _ = split_term(ids, TERM)
        data = fetch_info(current, wanted) if current else {}
        body = format_info(ids, data, wanted, term=TERM)
        return "\n".join(notes + [body]) if notes else body
    except CourseStructMissing as e:
        return str(e)
    except Exception as e:  # noqa: BLE001 — tool 合約:失敗回字串
        logger.exception("course_info_tool failed")
        return f"ERROR: 課程資料庫無法查詢({type(e).__name__})。"


register_tool(course_info_tool)


# ---- P0-6 回覆核對的證據來源:每門課開頭的基本資料條列 ----
# 鍵名(課程名稱 / 課程編號 / 授課老師 / 上課時間 / 學分)與回覆端的 parse_detail_blocks 相同,
# 模型照抄這段時回覆端也核對得到。找不到、非本學期的課號不產生事實,只算回顯(echo_ids)。
# 只解析外部資料標記外的文字:大綱是教師撰寫的,裡面寫成同樣格式的條列不能當資料庫的事實
# (p16 HIGH-1:否則大綱裡偽造的時間會讓回覆的錯誤時間通過核對)。
def _grounding_facts(text: str) -> list:
    from harness import strip_untrusted
    from harness.grounding import CourseFact, parse_detail_blocks

    facts = []
    for block in parse_detail_blocks(strip_untrusted(text)):
        get = lambda k: block.lines[k][2] if k in block.lines else None  # noqa: E731
        if get("name"):
            facts.append(CourseFact(name=get("name"), course_id=get("course_id"), teacher=get("teacher"),
                                    time=get("time"), credits=get("credits"), rank=1))
    return facts


from harness.grounding import register_evidence_extractor  # noqa: E402 — 放在工具旁,格式改了一起看到

register_evidence_extractor(course_info_tool.name, _grounding_facts)
