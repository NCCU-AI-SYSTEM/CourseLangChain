"""課程詳細資料卡片的結構化查詢:給前端用,不經 LLM。

course_detail_tool 回的是給模型讀的 Markdown;前端的課程卡片要的是欄位分開的 JSON,
而且同樣不該讓課號經過模型轉述。所以另寫一個只讀資料庫的函式,工具與 API 各用各的格式。

欄位只讀資料庫裡實際存在的。爬蟲的欄位會隨學期增加(學校新增大綱段落就多一欄),
pgloader 匯入時欄名一律轉成小寫(teaSchmUrl → teaschmurl);寫死欄位清單的話,
少一欄整個查詢就會失敗。

刻意不鎖 contract.yaml 的學期(course_year / course_semester):13 碼課號本身就帶學期,
public.course 裡有哪個學期就查得到哪個學期。課表面板(/api/terms)讓使用者選其他學期
的課加進課表,面板上點課名打開的也是這張卡片;若只給當學期,那些課會一律 404。
檢索與排課仍鎖 contract 的學期,只有「已知課號、查詳細資料」這條路不鎖。
"""
from __future__ import annotations

import re
import threading

# 4 碼學年學期 + 9 碼科目代號,科目代號可含大寫字母。定義在 tools/course_code.py,
# 全後端共用;app.py 以 course_info.COURSE_ID 檢查路由參數。
from tools.course_code import COURSE_ID  # noqa: F401

# 資料庫欄位 → API 欄位。順序就是 SELECT 的順序。
FIELDS = {
    "id": "course_id",
    "name": "name",
    "nameen": "name_en",
    "teacher": "teacher",
    "time_raw": "time",
    "classroom": "classroom",
    "unit": "unit",
    "point": "credits",
    "lang": "language",
    "objective": "objective",
    "syllabus": "syllabus",
    "schedule": "schedule",
    "evaluation": "evaluation",
    "textbook": "textbook",
    "teaching_approach": "teaching_approach",
    "ai_policy": "ai_policy",
    "info": "info",
    "note": "note",
    "teaschmurl": "syllabus_url",
    "teaexpurl": "teacher_url",
}
LINK_FIELDS = ("syllabus_url", "teacher_url")

# 爬蟲的異動資訊與備註一定帶標籤,沒有內容時寫「＠異動資訊:無」「＠備註:無」。
# 115-1 約四分之三的課是這樣,照原樣給前端會多出一段只寫「無」的段落。
# 比對規則而不是整句:＠ 全形半形、冒號全形半形、前後空白與句號都容許;
# 「無」後面還有字(例如「無擋修」)就是內容,不算佔位字。
PLACEHOLDER = re.compile(r"^[＠@]?\s*(?:[^:：]{1,10}?\s*[:：]\s*)?無\s*[。.]?$")
PLACEHOLDER_FIELDS = ("info", "note")

# 沒有大綱的課,學校給的大綱連結指向同一個空白頁 teaschm/emptyforqry.htm。
EMPTY_SYLLABUS = re.compile(r"/emptyforqry\.htm$", re.IGNORECASE)

_columns: set[str] | None = None
_columns_lock = threading.Lock()


def to_card(row: dict) -> dict:
    """資料庫的一列 → 卡片 JSON。純函數。

    - 每個 API 欄位一定存在;資料庫沒有該欄、或值是空字串,一律給 None,
      前端只需要判斷「有沒有值」。
    - 連結只接受 http(s)。不是網址的值不給,避免前端產生壞連結或 javascript: 這類連結。
    - 異動資訊、備註只有佔位字(＠備註:無)時給 None。
    - 大綱連結指向學校的空白大綱頁時給 None。
    """
    card: dict = {}
    for column, key in FIELDS.items():
        value = row.get(column)
        if isinstance(value, str):
            value = value.strip() or None
        card[key] = value
    for key in PLACEHOLDER_FIELDS:
        if card[key] is not None and PLACEHOLDER.match(str(card[key])):
            card[key] = None
    for key in LINK_FIELDS:
        url = card[key]
        if url is not None and not str(url).startswith(("https://", "http://")):
            card[key] = None
    if card["syllabus_url"] is not None and EMPTY_SYLLABUS.search(card["syllabus_url"]):
        card["syllabus_url"] = None
    return card


def _available_columns(cur) -> set[str]:
    global _columns
    if _columns is None:
        cur.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = 'course'"
        )
        found = {row[0] for row in cur.fetchall()}
        with _columns_lock:
            _columns = found
    return _columns


def fetch_card(course_id: str) -> dict | None:
    """以 13 碼課號查一門課;找不到回 None。只走 PostgreSQL。

    course 表裡一門課會因為分屬多個類別而有好幾列,內容相同,所以取一列即可。
    """
    import psycopg2
    import psycopg2.extras

    from paths import DATABASE_URL

    conn = psycopg2.connect(DATABASE_URL)
    try:
        with conn.cursor() as cur:
            available = _available_columns(cur)
        # 欄名只會來自 FIELDS 這份寫死的清單,與資料庫實際欄位取交集,不會有注入問題
        columns = [c for c in FIELDS if c in available]
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                f"SELECT {', '.join(columns)} FROM public.course WHERE id = %s LIMIT 1",
                (course_id,),
            )
            row = cur.fetchone()
    finally:
        conn.close()
    return to_card(dict(row)) if row else None
