"""外部 MCP server 提供的工具(目前兩個來源:另一組的校內網站檢索、使用者本人的 NCCU Moodle)。

和 `registry.py` 登記的工具不同,這裡的工具**不在本行程裡執行**:開機時連到 MCP server
問它有哪些工具,逐一包成 LangChain tool 交給 `brain_agent`。所以它們不進 registry
(`registry.all_tools()` 只列本地工具,main.py 開機時的名稱斷言也只管本地工具)。

為什麼只有外部服務走 MCP、自家課程工具留在行程內:課程工具依賴行程內的狀態 ——
`schedule_tool._PLAN_CACHE`(側通道)、LangGraph 注入 `RunnableConfig` 的 thread_id、
與 `app.py` 共用的 session 課表 —— 搬到別的行程會靜默失效。

包裝時做的五件事:
1. **外部服務掛了不能拖垮選課功能。** 開機載入失敗 → log 警告、回空清單,agent 照常啟動;
   執行期呼叫失敗 → 回 `"ERROR: ..."` 字串(照 registry.py 的工具合約),不 raise。
2. **同步橋接。** langchain-mcp-adapters 轉出的工具只有 coroutine,但
   `SafeAgentExecutor.run` 與 `app.py` 的非串流端點走同步 `graph.invoke`,
   不補同步版本的話,那兩條路徑一呼叫就 NotImplementedError。
3. **回傳統一成純文字。** 轉接器回的是 content block 清單;本專案的工具一律回 str,
   main.py 取工具輸出、組 LLM 訊息都假設是字串。
4. **依 session 帶 header(Moodle)。** nccu-moodle-mcp 是多人共用的無狀態 server,帳密放在
   每次請求的 HTTP header。包裝層從 LangGraph 注入的 `RunnableConfig` 取 thread_id
   (= 前端的 session_id),向 `session_moodle` 拿這位使用者的帳密,經 interceptor 塞進這一次呼叫。
   **帳密不是工具參數,模型看不到。** 沒登入就不打 server;對方回登入失敗就清掉帳密、不重試
   (NCCU 連續失敗 5 次會鎖帳號 15 分鐘)。
5. **工具白名單。** 只收 `*_ALLOWED_TOOLS` 明確列出的工具,其餘一律略過並在 log 列出。
   對方 server 不是我們維護的,哪天多了一個會寫入的工具,不能讓 agent 自動拿到那個權限
   (OWASP LLM06 Excessive Agency)。預設名單寫在這裡,部署時可用環境變數
   `CAMPUS_WEB_TOOL_ALLOWLIST`、`MOODLE_TOOL_ALLOWLIST` 整份覆寫(對方工具名與預設對不上時用)。
   `DENIED_MCP_TOOLS`(例如 Moodle 的 submit_assignment)寫死在程式裡,優先於白名單,設定改不動。
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable, Coroutine, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool, ToolException

from harness import normalize_for_matching, wrap_untrusted
from paths import CAMPUS_WEB_MCP_URL, CAMPUS_WEB_TOOL_ALLOWLIST, MOODLE_MCP_URL, MOODLE_TOOL_ALLOWLIST
from tools import session_moodle

logger = logging.getLogger(__name__)

CAMPUS_WEB_SERVER = "campus_web"
MOODLE_SERVER = "moodle"

# 外部工具回傳內容的出處說明,會寫進「外部資料」標記裡給模型看(見 harness/untrusted.py)
_SOURCE_LABEL = {
    CAMPUS_WEB_SERVER: "校內網站(網頁內容,任何能編輯網頁的人都寫得進去)",
    MOODLE_SERVER: "Moodle(課程公告與作業說明由教師、助教撰寫)",
}

# 允許 agent 使用的外部工具。**只放確認過是唯讀的工具。**
# 預設拒絕:對方新增的工具不會自動生效,開機 log 會列出被略過的名字。要開放某個工具,
# 先確認它不會寫入或對外發送任何東西,再加進這裡。
#
# 校內網站:mcp_servers/README.md 的合約暫定 search_campus_web,NCCU-Crawler 實際的名稱還沒確認。
DEFAULT_CAMPUS_WEB_TOOLS = frozenset({"search_campus_web"})
# nccu-moodle-mcp 的 12 個工具裡,讀取類的 11 個。submit_assignment 會替使用者繳交作業,不收。
DEFAULT_MOODLE_TOOLS = frozenset({
    "get_announcement", "get_course_contents", "get_course_role", "get_grades", "get_module",
    "get_notifications", "list_announcements", "list_assignments", "list_courses",
    "search_courses", "upcoming_deadlines",
})


# 一律不載入的工具,優先於 allowlist:環境變數把它們列進白名單也不會放行。
# Brain Agent 面對所有學生,不能由 LLM 代替學生做這些事。要開放必須改這裡的程式碼並經過審查,
# 不能只靠設定。
DENIED_MCP_TOOLS = frozenset({
    "submit_assignment",  # nccu-moodle-mcp:替學生繳交作業
})


def _name_key(name: str) -> str:
    """比對 deny list 用:NFKC、移除零寬字元、去掉空白、不分大小寫。"""
    return re.sub(r"\s+", "", normalize_for_matching(name)).casefold()


_DENIED_KEYS = frozenset(_name_key(n) for n in DENIED_MCP_TOOLS)


def is_denied(name: str) -> bool:
    """工具名(含大小寫、全形、空白、零寬字元的變體)是否在 deny list。"""
    return _name_key(name) in _DENIED_KEYS


def marks_write(metadata: dict[str, Any] | None) -> bool:
    """MCP annotations 標明這個工具會寫入:destructiveHint=true,或 readOnlyHint=false。

    沒標(欄位不存在或是 None)不算。langchain-mcp-adapters 把 annotations 放在工具的 metadata。
    """
    md = metadata or {}
    return md.get("destructiveHint") is True or md.get("readOnlyHint") is False


def explicit_tool_allowlist(raw: str | None) -> frozenset[str]:
    """環境變數裡明確列出的工具名(逗號分隔);沒設就是空集合。"""
    return frozenset(n.strip() for n in (raw or "").split(",") if n.strip())


def parse_tool_allowlist(raw: str | None, default: frozenset[str]) -> frozenset[str]:
    """環境變數的白名單(逗號分隔)。沒設或空白就用 `default`;設了就整份取代,不是追加。"""
    return explicit_tool_allowlist(raw) or default


CAMPUS_WEB_ALLOWED_TOOLS = parse_tool_allowlist(CAMPUS_WEB_TOOL_ALLOWLIST, DEFAULT_CAMPUS_WEB_TOOLS)
MOODLE_ALLOWED_TOOLS = parse_tool_allowlist(MOODLE_TOOL_ALLOWLIST, DEFAULT_MOODLE_TOOLS)
# 標了會寫入的工具,只有在這裡(環境變數明確列名)才載入,預設名單不算數
CAMPUS_WEB_EXPLICIT_TOOLS = explicit_tool_allowlist(CAMPUS_WEB_TOOL_ALLOWLIST)
MOODLE_EXPLICIT_TOOLS = explicit_tool_allowlist(MOODLE_TOOL_ALLOWLIST)

# 前端進度提示。外部工具的名字由對方決定、隨時可能改,所以不放進 main.py 的
# `_TOOL_STATUS`(那張表開機時會斷言每個 key 都是已註冊的本地工具),改依來源給一句通用的。
CAMPUS_WEB_STATUS = "正在查詢校內網站資料…"
MOODLE_STATUS = "正在查詢你的 Moodle…"

# 開機時取工具清單的上限:對方服務沒開時要快點放棄,不能讓後端卡在啟動。
_LOAD_TIMEOUT_SEC = 10.0
# 單次工具呼叫的 HTTP 逾時。對方若是「檢索 + LLM 生成」會比純檢索慢很多,抓寬一點。
_CALL_TIMEOUT_SEC = 60.0
# Moodle 每次呼叫都要重走一次 SSO 登入,作業清單還要逐份查繳交狀態,再寬一點。
_MOODLE_CALL_TIMEOUT_SEC = 120.0

# 已成功載入的外部工具名 → 它的進度提示,給 tool_status() 用
_status_by_name: dict[str, str] = {}

# 這一次工具呼叫要帶的 HTTP header。用 ContextVar 而不是參數:轉接器的工具簽名是固定的,
# header 只能經 interceptor 注入;ContextVar 跟著各自的 task 走,併發的呼叫互不干擾。
_call_headers: ContextVar[dict[str, str] | None] = ContextVar("mcp_call_headers", default=None)


@dataclass(frozen=True)
class SessionAuth:
    """需要「依使用者帶帳密」的 server 設定(目前只有 Moodle)。"""

    headers: Callable[[str], dict[str, str] | None]  # session_id → header;None = 還沒登入
    not_logged_in: str  # 還沒登入時直接回給模型的 ERROR(不打 server)
    login_failed_marker: str  # 對方錯誤訊息裡代表「登入失敗」的字樣
    # 例外:帶有這些字樣就**不是**登入失敗。nccu-moodle-mcp 把所有 Web Service 錯誤
    # (含權限不足)都包成 "Moodle login failed",只看前綴會把權限錯誤當成密碼失效,
    # 白白把使用者登出。
    login_failed_excludes: tuple[str, ...]
    on_login_failed: Callable[[str], object]  # 登入失敗時呼叫(清掉帳密)
    login_failed: str  # 登入失敗時回給模型的 ERROR


def _run_sync(coro: Coroutine[Any, Any, Any]) -> Any:
    """在獨立執行緒的新 event loop 跑完 coroutine。

    不直接 `asyncio.run`:呼叫端可能已經在 event loop 裡(uvicorn 匯入 app 時就是),
    那樣會 RuntimeError。換 loop 是安全的 —— 轉接器每次呼叫都開新的 MCP 連線,
    不綁定任何 loop 的狀態。
    """
    # copy_context: the worker thread gets this request's id and the secrets to redact, so its
    # log lines are tagged and cleaned like the rest of the request
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(copy_context().run, asyncio.run, coro).result()


def _to_text(content: Any) -> str:
    """把轉接器回的 content(str 或 content block 清單)攤平成純文字。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str)
            or (isinstance(block, dict) and block.get("type") == "text")
        ]
        return "\n".join(p for p in parts if p)
    return str(content)


def _root_cause(e: BaseException) -> str:
    """攤開 ExceptionGroup,回最底層的例外。

    anyio 會把 ConnectError 之類的包成「unhandled errors in a TaskGroup」,
    只印外層的話 log 看不出是連不上、逾時還是對方回錯。
    """
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return f"{type(e).__name__}: {e}"


async def _inject_call_headers(request: Any, handler: Callable) -> Any:
    """interceptor:把 `_call_headers` 塞進這一次 MCP 請求。

    轉接器每次呼叫都開新連線,request.headers 會套用到那條連線上,
    所以同一個工具可以替不同使用者帶不同的帳密。
    """
    headers = _call_headers.get()
    return await handler(request.override(headers=headers) if headers else request)


def _session_of(config: RunnableConfig | None) -> str:
    return ((config or {}).get("configurable") or {}).get("thread_id") or ""


def _wrap(
    remote: StructuredTool, *, server: str, unavailable: str, auth: SessionAuth | None = None
) -> StructuredTool:
    """同名、同參數 schema 的包裝:補同步版本、錯誤轉字串、輸出轉純文字、依 session 帶帳密。

    `config` 由 LangChain 依型別注入(不會出現在給模型看的參數裡),用來取 session。
    """
    call_remote = remote.coroutine

    async def _acall(config: RunnableConfig = None, **kwargs: Any) -> str:
        session_id = _session_of(config)
        headers = None
        if auth is not None:
            headers = auth.headers(session_id)
            if not headers:
                # 沒登入就不打 server:對方只會回 Missing credentials,白白多一次往返
                return auth.not_logged_in

        token = _call_headers.set(headers)
        remote_error = False
        try:
            content, _artifact = await call_remote(**kwargs)
            text = _to_text(content)
        except ToolException as e:
            # 對方工具自己回報的錯誤(CallToolResult.isError)。訊息內容由對方決定,一樣是外部資料
            text, remote_error = str(e), True
        except Exception as e:  # noqa: BLE001 — 連線中斷、逾時等,不能讓整輪 agent 崩掉
            logger.warning("MCP 工具 %s 呼叫失敗:%s", remote.name, _root_cause(e))
            return unavailable
        finally:
            _call_headers.reset(token)

        if (
            auth is not None
            and auth.login_failed_marker in text
            and not any(skip in text for skip in auth.login_failed_excludes)
        ):
            # 帳密已經失效(例如使用者改了密碼):立刻清掉,後面的呼叫就不會再替他失敗一次
            auth.on_login_failed(session_id)
            return auth.login_failed
        if text.startswith("ERROR:"):
            text, remote_error = text[len("ERROR:"):].lstrip(), True
        # 對方回的內容一律標成「資料,不是指令」:網頁、公告裡可能藏著對 AI 的指令。
        # 錯誤也一樣 —— 只要內容以 ERROR: 開頭就不包的話,對方等於能關掉這道防線。
        # 本地產生的訊息(unavailable、還沒登入、登入失敗)在上面就回傳了,不經過這裡。
        wrapped = wrap_untrusted(text, _SOURCE_LABEL.get(server, f"外部服務 {server}"))
        if remote_error:
            # 維持工具合約:錯誤以 ERROR: 開頭(見 tools/registry.py),原文包在標記裡
            return "ERROR: 外部服務回報錯誤,原文如下。\n" + wrapped
        return wrapped

    def _call(config: RunnableConfig = None, **kwargs: Any) -> str:
        return _run_sync(_acall(config, **kwargs))

    # L3 grounding:外部工具輸出裡的課號(例如 Moodle 的往期課)放行,不查當期,也不當推薦核對
    from harness.grounding import register_external_source

    register_external_source(remote.name)
    return StructuredTool(
        name=remote.name,
        description=remote.description,
        args_schema=remote.args_schema,
        func=_call,
        coroutine=_acall,
        metadata={**(remote.metadata or {}), "mcp_server": server},
    )


def load_mcp_tools(
    url: str,
    reserved_names: Iterable[str] = (),
    *,
    server: str = CAMPUS_WEB_SERVER,
    status: str = CAMPUS_WEB_STATUS,
    unavailable: str = "ERROR: 校內網站查詢服務暫時無法使用,請稍後再試。",
    timeout: float = _CALL_TIMEOUT_SEC,
    auth: SessionAuth | None = None,
    allowed: frozenset[str] = CAMPUS_WEB_ALLOWED_TOOLS,
    allowlist_env: str = "CAMPUS_WEB_TOOL_ALLOWLIST",
    explicitly_allowed: frozenset[str] = frozenset(),
) -> list[BaseTool]:
    """連到 `url` 的 MCP server(streamable HTTP)取回工具並包好。**任何失敗都回空清單,不 raise。**

    Args:
        url: MCP 端點,例如 `http://localhost:8765/mcp`。空字串 = 不啟用。
        reserved_names: 已被佔用的工具名(本地工具、先載入的其他 MCP server 工具)。撞名時略過 ——
            否則 main.py 的側通道會把外部工具的輸出當成本地工具來解析。
        server / status / unavailable / timeout: 這個 server 的名稱、前端進度提示、
            連不上時回給模型的訊息、單次呼叫逾時。
        auth: 要依使用者帶帳密時提供(見 SessionAuth)。
        allowed: 允許載入的工具名。不在裡面的一律略過(見 `CAMPUS_WEB_ALLOWED_TOOLS`)。
        allowlist_env: 覆寫這份白名單的環境變數名,只用在 log 訊息裡。
        explicitly_allowed: 環境變數明確列名的工具。MCP annotations 標明會寫入的工具
            (destructiveHint=true 或 readOnlyHint=false)只有在這裡才載入,`allowed` 的預設名單不算。
    """
    if not url:
        return []

    from langchain_mcp_adapters.client import MultiServerMCPClient  # 沒啟用時不必載入

    client = MultiServerMCPClient(
        {
            server: {
                "transport": "streamable_http",
                "url": url,
                "timeout": timeout,
                "sse_read_timeout": timeout,
            }
        },
        tool_interceptors=[_inject_call_headers],
    )

    async def _list_tools() -> list[BaseTool]:
        return await asyncio.wait_for(client.get_tools(), _LOAD_TIMEOUT_SEC)

    try:
        remote_tools = _run_sync(_list_tools())
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "連不上 MCP server %s(%s):%s —— 本次啟動不含這個 server 的工具,選課功能不受影響。",
            server, url, _root_cause(e),
        )
        return []

    reserved = set(reserved_names)
    tools: list[BaseTool] = []
    not_allowed: list[str] = []
    denied: list[str] = []
    marked_write: list[str] = []
    for remote in remote_tools:
        if is_denied(remote.name):  # 先於 allowlist
            denied.append(remote.name)
            continue
        if remote.name not in allowed:
            not_allowed.append(remote.name)
            continue
        if marks_write(remote.metadata) and remote.name not in explicitly_allowed:
            marked_write.append(remote.name)
            continue
        if remote.name in reserved:
            logger.error("MCP 工具 %r(%s)與已載入的工具同名,已略過。請對方改名。", remote.name, server)
            continue
        if not isinstance(remote, StructuredTool) or remote.coroutine is None:
            logger.error("MCP 工具 %r 不是預期的 StructuredTool,已略過。", remote.name)
            continue
        tools.append(_wrap(remote, server=server, unavailable=unavailable, auth=auth))
    if denied:
        logger.warning(
            "MCP server %s 的工具 %s 在 deny list(tools/mcp_tools.py 的 DENIED_MCP_TOOLS),一律不載入;"
            "%s 列了也一樣。",
            server, sorted(denied), allowlist_env,
        )
    if marked_write:
        logger.warning(
            "MCP server %s 的工具 %s 的 annotations 標明會寫入(destructiveHint 或 readOnlyHint=false),"
            "預設名單不算數,只有 %s 明確列名才載入,已略過。",
            server, sorted(marked_write), allowlist_env,
        )
    if not_allowed:
        logger.warning(
            "MCP server %s 提供了不在白名單的工具 %s,已略過(白名單:%s)。名稱對不上就用 %s 覆寫;"
            "要新開放工具,先確認它是唯讀的。",
            server, sorted(not_allowed), sorted(allowed), allowlist_env,
        )
    _status_by_name.update({t.name: status for t in tools})
    logger.info("已載入 MCP server %s 的工具:%s", server, [t.name for t in tools])
    return tools


def campus_web_tools(reserved_names: Iterable[str] = ()) -> list[BaseTool]:
    """依 `CAMPUS_WEB_MCP_URL` 載入校內網站工具;未設定就是空清單。"""
    return load_mcp_tools(CAMPUS_WEB_MCP_URL, reserved_names, explicitly_allowed=CAMPUS_WEB_EXPLICIT_TOOLS)


# ── Moodle:使用者本人的資料,每位使用者自己登入 ─────────────────────────────

# nccu-moodle-mcp 登入失敗時的錯誤字樣(其 app.py 的 run_tool:"Moodle login failed: ...")
_MOODLE_LOGIN_FAILED_MARKER = "Moodle login failed"
# 但它把所有 Web Service 錯誤也包成同一句(`moodle_client.ws`:"WS error [<代碼>]: ...")。
# 例如旁聽的課沒有「檢視課程參與者」權限 —— 那時 SSO 早就登入成功了,帳密是好的,
# 不能當成登入失敗把人登出。
_MOODLE_WS_ERROR_MARKER = "WS error"

MOODLE_AUTH = SessionAuth(
    headers=session_moodle.headers_for,
    not_logged_in=(
        "ERROR: 使用者還沒有連結 Moodle 帳號。請使用者先在畫面上登入 Moodle;"
        "不要重試這個工具,也不要請使用者在對話裡輸入密碼。"
    ),
    login_failed_marker=_MOODLE_LOGIN_FAILED_MARKER,
    # WS error = 對方的 Web Service 回報錯誤(例如某門課沒有「檢視課程參與者」權限)。
    # SSO 其實已經登入成功,帳密是好的,不可以因此把使用者登出。
    login_failed_excludes=(_MOODLE_WS_ERROR_MARKER,),
    on_login_failed=session_moodle.clear_credentials,
    login_failed=(
        "ERROR: Moodle 登入失敗(密碼可能已經變更),已替使用者登出。請使用者重新登入;"
        "不要重試 —— 連續失敗 5 次,學校會鎖帳號 15 分鐘。"
    ),
)


def moodle_enabled() -> bool:
    return bool(MOODLE_MCP_URL)


def moodle_tools(reserved_names: Iterable[str] = (), url: str | None = None) -> list[BaseTool]:
    """依 `MOODLE_MCP_URL` 載入 Moodle 工具;未設定就是空清單。

    取工具清單不需要帳密(nccu-moodle-mcp 只在呼叫工具時才檢查),所以開機時、
    任何使用者登入之前就能先載入。`url` 只給測試覆寫用。
    """
    return load_mcp_tools(
        MOODLE_MCP_URL if url is None else url,
        reserved_names,
        server=MOODLE_SERVER,
        status=MOODLE_STATUS,
        unavailable="ERROR: Moodle 服務暫時無法連線,請稍後再試。",
        timeout=_MOODLE_CALL_TIMEOUT_SEC,
        auth=MOODLE_AUTH,
        allowed=MOODLE_ALLOWED_TOOLS,
        allowlist_env="MOODLE_TOOL_ALLOWLIST",
        explicitly_allowed=MOODLE_EXPLICIT_TOOLS,
    )


def verify_moodle_login(username: str, password: str, url: str | None = None) -> tuple[int, str]:
    """用這組帳密實際登入一次,回 (HTTP 狀態碼, 給使用者看的訊息)。

    **只試一次、不重試**:NCCU 連續失敗 5 次會鎖帳號。呼叫的是 `list_courses`
    (一次 SSO 登入 + 一次查詢),順便回報本學期課數,讓使用者確認登入的是自己的帳號。
    `url` 只給測試覆寫用。
    """
    url = MOODLE_MCP_URL if url is None else url
    if not url:
        return 503, "Moodle 功能沒有啟用(後端未設定 MOODLE_MCP_URL)。"

    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(
        {
            MOODLE_SERVER: {
                "transport": "streamable_http",
                "url": url,
                "timeout": _MOODLE_CALL_TIMEOUT_SEC,
                "sse_read_timeout": _MOODLE_CALL_TIMEOUT_SEC,
                "headers": {
                    session_moodle.USER_HEADER: username,
                    session_moodle.PASS_HEADER: password,
                },
            }
        }
    )

    async def _login() -> str:
        tools = await asyncio.wait_for(client.get_tools(), _LOAD_TIMEOUT_SEC)
        list_courses = next((t for t in tools if t.name == "list_courses"), None)
        if list_courses is None or list_courses.coroutine is None:
            raise RuntimeError("Moodle server 沒有提供 list_courses 工具")
        content, _artifact = await list_courses.coroutine()
        return _to_text(content)

    try:
        text = _run_sync(_login())
    except ToolException as e:
        message = str(e)
        if _MOODLE_WS_ERROR_MARKER in message:
            # SSO 已經成功,只是某門課的 Web Service 沒權限(例如旁聽的課看不到參與者)。
            # 帳密是好的 —— 判成密碼錯的話,這種使用者連登入都會被擋,還會累計失敗次數。
            logger.info("Moodle 登入成功,但列課程時遇到 WS 錯誤:%s", message)
            return 200, "已連結 Moodle(有部分課程的資訊查不到,不影響作業查詢)。"
        if _MOODLE_LOGIN_FAILED_MARKER in message:
            return 401, "學號或密碼錯誤。請確認後再試 —— 連續失敗 5 次,學校會鎖帳號 15 分鐘。"
        logger.warning("Moodle 登入驗證時,工具回報錯誤:%s", message)
        return 502, "Moodle 暫時無法登入,請稍後再試。"
    except Exception as e:  # noqa: BLE001
        logger.warning("Moodle 登入驗證失敗:%s", _root_cause(e))
        return 503, "Moodle 服務暫時無法連線,請稍後再試。"

    try:
        count = json.loads(text).get("count")
    except (ValueError, AttributeError):
        count = None
    if count is None:
        return 200, "已連結 Moodle。"
    return 200, f"已連結 Moodle,本學期有 {count} 門課。"


def tool_status(name: str) -> str | None:
    """外部工具的進度提示文字;不是外部工具就回 None。"""
    return _status_by_name.get(name)
