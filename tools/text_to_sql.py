import json as json_mod
import logging
import secrets
import threading
import time
from collections import OrderedDict
from typing import Any
from warnings import deprecated

from langchain_core.tools import tool
# 一定要用 Chat 介面並關掉 thinking(utils/llm.py 的 get_chat_llm(extract=True))。
# 早期用 Ollama 時實測:raw completion(/api/generate)沒有 chat template,thinking
# 模型停不下來,370 秒未返回;換成 chat 介面 + 關 thinking 後 21.7 秒、思考 0 字。
# prompt 裡寫「不要思考過程」擋不住(那是文字指示),輸出上限也擋不住(只會在
# 思考中途被切斷，回空字串)。

from paths import SQLITE_DEPRECATION_MSG, USE_SQLITE
from utils.llm import get_chat_llm
from tools.constraints import constraints_to_where, parse_timefilter_from_json
from .registry import register_tool


logger = logging.getLogger(__name__)


def _invoke_logged(llm, prompt: str, path: str) -> str:
    """呼叫 LLM 並把原始回應記下來。

    invoke() 要等整串聚合完才返回,模型不停它就不返回 —— 一旦卡住,原本連
    「送出了什麼、收回什麼」都看不到。這裡把兩端都記進 log。
    """
    kind = type(llm).__name__
    logger.info("[%s] %s 送出 prompt(%d 字)", path, kind, len(prompt))
    start = time.time()
    try:
        result = llm.invoke(prompt)
    except Exception:
        logger.exception("[%s] %s 呼叫失敗,已等 %.1fs", path, kind, time.time() - start)
        raise
    elapsed = time.time() - start
    text = result.content if hasattr(result, "content") else str(result)
    text = text.strip()
    # only the length: the reply (a SQL filter) is built from the question's words
    logger.info("[%s] %s 回應 %.1fs,%d 字", path, kind, elapsed, len(text))
    return text


def _is_json(s: str) -> bool:
    try:
        json_mod.loads(s)
        return True
    except (json_mod.JSONDecodeError, ValueError):
        return False


# 篩選代號(handle):產好的 WHERE 不經過 agent 轉手。
#
# 以前工具回傳整串 SQL,agent 再抄進 retrieve_tool 的 sql_filter,retrieve 直接拼進查詢。
# 模型抄錯、或被課綱裡的注入誘導填成 `1=1 OR 1=1`,AND 的優先序比 OR 高,
# 整個 WHERE 就恆真 —— 學期鎖和關鍵字比對一起失效。現在 agent 只拿到代號,
# retrieve 只認這裡發出的代號,查不到就回 ERROR。
#
# 跟 schedule_tool 的 _PLAN_CACHE 同一套做法,但不是領完即刪:同一個條件常被連續用
# 好幾次(換關鍵字重查、使用者說「再多給幾門」)。所以設上限淘汰最久沒用的。
_FILTER_CACHE: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()
_FILTER_CACHE_MAX = 256
# 工具在 threadpool 執行,多個 session 會同時寫入
_FILTER_LOCK = threading.Lock()


def _issue_filter(where: str, params: dict[str, Any]) -> str:
    """把 (WHERE, 參數) 存起來,回傳給 agent 的代號。代號隨機產生,猜不到別人的。"""
    handle = f"filter-{secrets.token_hex(6)}"
    with _FILTER_LOCK:
        _FILTER_CACHE[handle] = (where, params)
        while len(_FILTER_CACHE) > _FILTER_CACHE_MAX:
            _FILTER_CACHE.popitem(last=False)
    return handle


def resolve_filter(handle: str) -> tuple[str, dict[str, Any]] | None:
    """用代號領回 (WHERE, 參數);不是這裡發出的代號(或已被淘汰)回 None。

    頭尾的空白、引號、反引號先去掉:模型偶爾把代號寫成 `filter-…` 或 "filter-…"(p16 LOW-1)。
    去掉之後仍要和快取裡的代號完全相同,後面接了別的字就領不到。
    """
    handle = handle.strip().strip("`'\"").strip()
    with _FILTER_LOCK:
        entry = _FILTER_CACHE.get(handle)
        if entry is not None:
            _FILTER_CACHE.move_to_end(handle)
    return entry


def _json_to_handle(text: str) -> str:
    try:
        where, params = constraints_to_where(parse_timefilter_from_json(text))
    except Exception as e:
        return f"ERROR: 無法解析篩選條件({e})。輸入: {text}"
    return _issue_filter(where, params)


@tool
def text_to_sql_tool(user_input: str) -> str:
    """將時間、課程類別等篩選條件轉換為篩選代號,給 retrieve_tool 的 sql_filter 用。

    用途：當用戶提及時間限制（如「不要星期三」）、課程類別（必修 / 選修 / 群修 / 通識 / 體育）、
    授課語言或學分條件時，使用此工具產生篩選代號。

    輸入：用戶的篩選條件(照使用者原話即可)
    輸出：篩選代號(形如 filter-3fa2c1b09d7e)。把它原樣填入 retrieve_tool 的 sql_filter,不要修改。
    失敗時回傳以 ERROR: 開頭的訊息。
    """
    if _is_json(user_input):
        return _json_to_handle(user_input)

    if not USE_SQLITE:
        return _json_to_handle(_pg_json_path(user_input))
    # 已棄用的 SQLite 路徑:LLM 直接寫 GLOB 條件。代號只擋得住 agent 轉手時竄改,
    # 擋不住這裡的 LLM 本身 —— 這也是 PostgreSQL 路徑改走 JSON 的原因之一。
    sql = _sqlite_glob_path(user_input)
    return sql if sql.startswith("ERROR:") else _issue_filter(sql, {})


@deprecated(SQLITE_DEPRECATION_MSG)
def _sqlite_glob_path(user_input: str) -> str:
    """舊 SQLite 路徑:讓 LLM 直接產 GLOB 字串比對 time 欄位。

    PostgreSQL 路徑改成先產結構化 JSON 再轉 WHERE(_pg_json_path + constraints.py),
    那條路好得多 —— 新功能請只做在那邊。
    """
    # temperature=0:這是抽取任務,不是創作。用預設的 0.8 同一個問句會給出
    # 不同答案 —— 實測「晚上的課」一次回 include_times 正確、一次回空陣列。
    # extract=True 關掉 thinking 並把輸出上限設 512(保險絲,不是修法)。
    llm = get_chat_llm(temperature=0, extract=True)

    prompt = f"""你是 SQL Agent，專門將時間限制轉換為 SQL WHERE 子句。

time 欄位格式說明：
- 一二三四五六日 = 星期一至星期日
- A,B = 早上 (06:10-08:00)
- 1,2,3,4 = 上午 (08:10-12:00)
- C,D = 中午 (12:10-14:00)
- 5,6,7,8 = 下午 (14:10-18:00)
- E,F,G,H = 晚上 (18:10-22:00)

範例：
- 五D56 = 星期五中午5-8節
- 三234 = 星期三上午2-4節
- 四CD = 星期四中午
- 六567日567 = 星期六、星期日 下午5-7節

用戶限制：{user_input}

只輸出 SQL WHERE 子句的條件部分（不包含 WHERE 關鍵字），不要任何思考過程、解釋或 markdown。
直接回一行 SQL 條件,例如：NOT (time GLOB '*三*')
"""

    return _invoke_logged(llm, prompt, "sqlite_glob")


def _pg_json_path(user_input: str) -> str:
    # temperature=0:這是抽取任務,不是創作。用預設的 0.8 同一個問句會給出
    # 不同答案 —— 實測「晚上的課」一次回 include_times 正確、一次回空陣列。
    # extract=True 關掉 thinking 並把輸出上限設 512(保險絲,不是修法)。
    llm = get_chat_llm(temperature=0, extract=True)

    prompt = f"""你是課程查詢 Agent，將使用者的時間/課程限制轉換成結構化 JSON。

可用的 JSON 欄位：
{{
  "include_times": [{{"weekday": int(1-7), "start_hour": int, "end_hour": int}}],
  "exclude_times": [{{"weekday": int(1-7), "start_hour": int, "end_hour": int}}],
  "lang": 授課語言,只能填下列其中一個,不要自創:
        中文 英文 日文 德文 韓文 土耳其文 阿拉伯文
        西班牙文 法文 俄文 泰文 越南文 印尼文 其他
      (外語學院與日研、亞際等系所會用該語言開專業課,例如「國際關係理論」是日文授課、
       「韓國地理」是韓文授課 —— 不是只有語言課才會有中文以外的值)
  "category": 課程類別,只能填下列其中一個:必修 選修 群修 通識 體育
      (群修 = 系上分群選修的課;通識 = 通識課,含跨領域通識;使用者沒提到類別就整個不要填),
  "point_min": float,
  "point_max": float,
  "unit": str(開課單位關鍵字)
}}

時間編碼(僅用於理解使用者輸入)：
- 星期：一二三四五六日 → 1-7
- 節次對照(start_hour/end_hour 用 24 小時制整數)：
    A=6~7   B=7~8
    1=8~9   2=9~10   3=10~11  4=11~12
    C=12~13 D=13~14
    5=14~15 6=15~16  7=16~17  8=17~18
    E=18~19 F=19~20  G=20~21  H=21~22
  例：三234 = 星期三 10~12 之間？不是 —— 2,3,4 是 9~10、10~11、11~12,合起來 9~12。

時段請「原封不動」用下面的邊界,不要自己推算：
- 早上 / 上午 → start_hour 8,  end_hour 12
- 中午        → start_hour 12, end_hour 13
- 下午        → start_hour 13, end_hour 18
- 晚上        → start_hour 18, end_hour 22

使用者只講時段、沒有指定星期幾時,**不要列舉星期**,直接省略 weekday 欄位。
列舉星期會讓查詢慢很多,而且語意不同。

範例：
- "不要星期三" → {{"exclude_times": [{{"weekday": 3, "start_hour": 0, "end_hour": 24}}]}}
- "只能上早上的課" → {{"include_times": [{{"start_hour": 8, "end_hour": 12}}]}}
- "我想上下午的課" → {{"include_times": [{{"start_hour": 13, "end_hour": 18}}]}}
- "英文授課,3學分以上" → {{"lang": "英文", "point_min": 3}}
- "不要星期三下午,選修" → {{"exclude_times": [{{"weekday": 3, "start_hour": 13, "end_hour": 18}}], "category": "選修"}}
- "我想找通識課" → {{"category": "通識"}}
- "星期二的體育課" → {{"include_times": [{{"weekday": 2, "start_hour": 0, "end_hour": 24}}], "category": "體育"}}

用戶限制：{user_input}

使用者沒提到的欄位一律不要填,連空值也不要 —— 只寫真正被要求的那幾個。
(例:「3學分以上」只給 point_min,不要自己補 point_max。)

只輸出 JSON，不要任何其他文字。
"""

    text = _invoke_logged(llm, prompt, "pg_json")
    # 只回 LLM 產的 JSON 文字;解析、驗證、發代號都在 _json_to_handle
    return text.removeprefix("```json").removesuffix("```").strip()


register_tool(text_to_sql_tool)
