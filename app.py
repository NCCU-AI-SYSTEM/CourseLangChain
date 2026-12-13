# Logging first: everything imported below may log while importing, and the lifespan's
# startup messages (device choice, CPU fallback preload) were lost while logging was only
# configured once main.py got imported by the first /api/ask.
from dotenv import load_dotenv

load_dotenv(override=True)

import observability  # noqa: E402

observability.setup()

import asyncio  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402

from fastapi import Body, FastAPI, HTTPException, Query  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
import anyio  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
from typing import Any  # noqa: E402

from observability.context import add_secret, question_fields, request_id, set_session  # noqa: E402
from observability.middleware import RequestContextMiddleware  # noqa: E402

from tools import (course_info, preference_order, preference_survival, session_moodle,  # noqa: E402
                   session_profile, session_schedule)
from tools.mcp_tools import moodle_enabled, verify_moodle_login  # noqa: E402

from langfuse import get_client  # noqa: E402
from langfuse.langchain import CallbackHandler  # noqa: E402

from paths import check_contract  # noqa: E402
from harness import AgentFailure  # noqa: E402
from utils import session_log  # noqa: E402

logger = logging.getLogger(__name__)

os.environ.setdefault(
    "LANGFUSE_BASE_URL", os.getenv("LANGFUSE_BASE_URL", "http://localhost:3000")
)
os.environ.setdefault("LANGFUSE_PUBLIC_KEY", os.getenv("LANGFUSE_PUBLIC_KEY") or "")
os.environ.setdefault("LANGFUSE_SECRET_KEY", os.getenv("LANGFUSE_SECRET_KEY") or "")

@asynccontextmanager
async def lifespan(_: FastAPI):
    """開機就驗資料契約 —— 讓它在啟動時大聲失敗,而不是等到第一個查詢才炸。

    也在這裡載入 course_search(course_struct schema、e5、GPU 上的重排):
    成品與這份程式的文件文字或向量模型對不上就拒絕啟動,裝置選擇與原因寫進 log。
    主引擎在 GPU 而且 SEARCH_CPU_FALLBACK=preload 時,接著載入 GPU 失敗時用的 CPU 引擎;
    它載入失敗只記 log,不擋啟動。
    """
    check_contract()
    from tools.retrieve import get_engine, preload_fallback

    get_engine()
    preload_fallback()
    _check_demo_cache_dir()
    await _warm_terms()
    yield


def _check_demo_cache_dir() -> None:
    """示範題快取開著時,開機記一行:這個行程會不會錄。部署端唯讀掛載,只重播;錄製用 ops.demo_cache rebuild。"""
    from utils.demo_cache import get_cache

    cache = get_cache()
    if cache.enabled:
        logger.info("demo cache on, %s", "records missing entries" if cache.writable()
                    else "directory read-only: replays only (record with python -m ops.demo_cache rebuild)")


async def _warm_terms() -> None:
    """啟動時先算好 /api/terms 的學期清單,第一個請求不必等。失敗只記 log,第一次請求時再試。"""
    try:
        terms = await asyncio.to_thread(session_schedule.available_terms)
        logger.info("terms cached", extra={"terms": [t["value"] for t in terms]})
    except Exception as e:  # noqa: BLE001 - a speed-up only; /api/terms retries on its first request
        logger.warning("terms warm-up failed (%s)", type(e).__name__)


app = FastAPI(lifespan=lifespan)
# Also answers unhandled exceptions (500 with the request id, traceback in the log and
# GlitchTip); see observability/middleware.py for why not app.exception_handler(Exception).
app.add_middleware(RequestContextMiddleware)
from routers.admin_sessions import router as admin_sessions_router  # noqa: E402
app.include_router(admin_sessions_router)

# 專題展留言板（GUESTBOOK=on 才有；展後刪 routers/guestbook.py 與這兩行）
from routers.guestbook import mount as mount_guestbook  # noqa: E402
mount_guestbook(app)


public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
secret_key = os.getenv("LANGFUSE_SECRET_KEY")
if public_key and secret_key:
    langfuse_handler = CallbackHandler()
    logger.info("Langfuse tracing enabled", extra={"langfuse_base_url": os.getenv("LANGFUSE_BASE_URL")})
else:
    langfuse_handler = None


def _failure_event(message: str, code: str) -> str:
    """The SSE event for a failed answer: a readable message, an error code and the request id.
    The front end shows it as an error with the request id."""
    payload = {"data": message, "error": code, "request_id": request_id.get()}
    return f"data: {json.dumps(payload)}\n\n"


def _error_event(exc: BaseException) -> str:
    """An exception outside the harness. Never str(exc): it can carry internal URLs, SQL or file
    paths; only the class name goes out."""
    name = type(exc).__name__
    return _failure_event(f"抱歉,系統發生錯誤,暫時無法處理您的要求。({name})", name)


def _meta_event() -> str:
    """First event of every answer: the request id, for the error message and bug reports.
    Front ends that do not know the "meta" type ignore it."""
    return f"data: {json.dumps({'type': 'meta', 'request_id': request_id.get()})}\n\n"


_agent = None


def get_agent():
    """單例。CourseLangGraph 內含掛了 checkpointer 的 brain_agent,
    每個 request 重建雖然不會弄丟記憶(brain_agent 是模組級的),但沒必要重複建。"""
    global _agent
    if _agent is None:
        from main import CourseLangGraph

        _agent = CourseLangGraph()
    return _agent


# SSE 心跳間隔(秒)。
#
# nginx 的 proxy_read_timeout 管的是「兩次讀取之間」最多沉默多久(本專案設 1200s),
# 不是請求總長度。astream 只在最後才送出答案,中間那段 LLM 推論可能整整沉默二十分鐘
# 以上 —— 連線會被 proxy 判定為死掉而切斷,使用者看到「連線中斷」。
#
# 以 `:` 開頭的行是 SSE 註解:EventSource 會直接忽略、不觸發 onmessage,
# 所以前端一行都不用改,而 proxy 看得到流量。
_HEARTBEAT_SEC = 15

# queue 的結束哨兵。用獨立物件而不是 None,因為 None 也可能是正常的 chunk。
_STREAM_DONE = object()


async def _pump_agent(agent, question: str, session_id: str | None, queue: asyncio.Queue):
    """把 agent 的輸出推進 queue。

    例外也一起推進去而不是在這裡處理 —— 消費端才知道該怎麼轉成 SSE 事件,
    錯誤處理集中在一個地方比較不會漏。
    """
    try:
        async for chunk in agent.astream(question, thread_id=session_id):
            await queue.put(chunk)
    except Exception as e:  # noqa: BLE001 — 轉交消費端統一處理
        await queue.put(e)
    finally:
        await queue.put(_STREAM_DONE)


# 排隊滿了(ASK_MAX_QUEUE)時的訊息與錯誤代碼
_BUSY_MESSAGE = "目前使用的人比較多，請稍後再試。"
_BUSY_CODE = "ask_busy"
_END_EVENT = f"data: {json.dumps({'data': 'SPECIAL_END_TOKEN'})}\n\n"


def _is_failure(event: str) -> bool:
    """失敗事件(帶 error 欄位);這種結束不算進預估秒數,也不錄進示範題快取。"""
    if not event.startswith("data: "):
        return False
    try:
        payload = json.loads(event[len("data: "):])
    except ValueError:
        return False
    return isinstance(payload, dict) and bool(payload.get("error"))


def _queue_event(ticket) -> str:
    """排隊中:前面還有幾人(正在回答的加上排在前面的)、大約幾秒(沒有最近的耗時可算就不給 eta_sec)。"""
    payload: dict = {"type": "queue", "ahead": ticket.people_ahead()}
    eta = ticket.eta_sec()
    if eta is not None:
        payload["eta_sec"] = eta
    return f"data: {json.dumps(payload)}\n\n"


async def _wait_turn(ticket):
    """排到名額之前,每次位置或預估一變、以及每 _HEARTBEAT_SEC 秒,送一次 queue 事件(也當心跳)。
    有排過隊的請求,拿到名額時再送一次 started。沒排隊就什麼都不送。"""
    if not ticket.waiting:
        return
    while ticket.waiting:
        ticket.changed.clear()
        yield _queue_event(ticket)
        await ticket.wait_change(_HEARTBEAT_SEC)
    yield f"data: {json.dumps({'type': 'queue', 'ahead': 0, 'started': True})}\n\n"


async def _has_history(agent, session_id: str) -> bool:
    """這個 session 已經有對話紀錄(不是第一輪)。讀不到就當作有,示範題快取不命中。"""
    try:
        state = await agent.brain_agent.aget_state({"configurable": {"thread_id": session_id}})
        return bool(state.values.get("messages"))
    except Exception as e:  # noqa: BLE001
        logger.warning("demo cache: could not read the thread state (%s)", type(e).__name__)
        return True


class _ClosingStreamingResponse(StreamingResponse):
    """關閉回應時一定關掉 generator,不等垃圾回收。

    斷線的取消落在 Starlette 的 send(用戶端讀得慢、寫入暫停)時,generator 停在 yield,
    Starlette 不會呼叫 aclose():它的 finally(還 Brain 名額)要等循環垃圾回收,可能好幾分鐘。"""

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                await self.body_iterator.aclose()


async def _demo_lookup(question: str, session_id: str | None):
    """(要重播的快取, 這題要不要錄)。DEMO_CACHE 沒開、不是示範題、不是第一輪、有個人資料都是 (None, False)。"""
    from utils.demo_cache import get_cache

    cache = get_cache()
    if not cache.eligible(question, session_id):
        return None, False
    agent = get_agent()
    if await _has_history(agent, session_id):
        return None, False
    entry = cache.load(question)
    if entry is None:
        return None, cache.writable()      # 唯讀(部署端)時不錄,照常回答
    # 錄下的那一輪對話(含工具結果)寫進這個 session,追問時模型讀到的上下文和真的答過一樣
    await agent.brain_agent.aupdate_state({"configurable": {"thread_id": session_id}},
                                          {"messages": cache.messages_for(entry, question)}, as_node="agent")
    return entry, False


async def _save_recording(recorder, question: str, session_id: str) -> None:
    """存示範題錄音。答題期間 session 可能變了(上傳修課資料、連 Moodle、加課、另一個分頁先問了一輪),
    存之前再檢查一次:仍符合條件、而且對話裡只有這一題,才存。"""
    from utils.demo_cache import get_cache

    try:
        agent = get_agent()
        config = {"configurable": {"thread_id": session_id}}
        messages = (await agent.brain_agent.aget_state(config)).values.get("messages", [])
        humans = sum(1 for m in messages if getattr(m, "type", "") == "human")
        if not get_cache().eligible(question, session_id) or humans != 1:
            recorder.rejected = recorder.rejected or "session_changed"

        async def read_messages():
            return messages

        await recorder.save(read_messages)
    except Exception as e:  # noqa: BLE001 - a recording never fails the answer
        logger.warning("demo cache recording failed (%s)", type(e).__name__)


async def generate_streaming(question: str, session_id: str | None = None):
    """Generator for streaming response（帶心跳，避免長時間沉默被 proxy 切斷）。

    示範題快取命中就重播,不排隊;否則先拿 Brain 的名額(utils/ask_gate.py),排隊時送 queue 事件。
    名額在 finally 歸還:答完、出錯、逾時、使用者關分頁或按停止(generator 被關閉或取消)都會走到。

    Anything that fails here (also before the agent starts, e.g. building it) is answered as
    an error event: the response has already started, so an exception escaping the
    generator would only reach uvicorn, which logs it without the request id or redaction.
    """
    from utils.ask_gate import QueueFull, get_gate
    from utils.demo_cache import get_cache

    yield _meta_event()
    try:
        entry, record = await _demo_lookup(question, session_id)
    except Exception as e:  # noqa: BLE001 - the cache is only a shortcut; answer as usual
        logger.warning("demo cache lookup failed (%s)", type(e).__name__)
        entry, record = None, False
    if entry is not None:
        async for event in get_cache().replay(entry):
            yield event
        return

    try:
        ticket = get_gate().join()
    except QueueFull:
        logger.warning("ask rejected: queue full")
        yield _failure_event(_BUSY_MESSAGE, _BUSY_CODE)
        yield _END_EVENT
        return

    recorder = None
    ok = False
    inner = None
    try:
        async for event in _wait_turn(ticket):
            yield event
        recorder = get_cache().recorder(question) if record else None   # 計時從拿到名額起算
        inner = _stream_answer(question, session_id)
        failed = False
        async for event in inner:
            if event == _END_EVENT:
                ok = not failed
                ticket.finish(ok)       # 答完就還名額,不等錄製
                if recorder and ok:
                    await _save_recording(recorder, question, session_id)   # 先存再送結束記號
            elif _is_failure(event):
                failed = True
            if recorder and not recorder.dropped:
                recorder.observe_safely(event)
            yield event
    except Exception as e:  # noqa: BLE001 - the response is already under way
        logger.error("agent stream failed", exc_info=e, extra=question_fields(question))
        yield _error_event(e)
        yield _END_EVENT
    finally:
        ticket.finish(ok)
        # closing the tab closes this generator; close the inner one now (its finally cancels
        # the agent task) instead of whenever the interpreter finalises it
        if inner is not None:
            await inner.aclose()


async def _stream_answer(question: str, session_id: str | None):
    agent = get_agent()
    queue: asyncio.Queue = asyncio.Queue()
    pump = asyncio.create_task(_pump_agent(agent, question, session_id, queue))

    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout=_HEARTBEAT_SEC)
            except asyncio.TimeoutError:
                yield ": keepalive\n\n"
                continue

            if item is _STREAM_DONE:
                break
            if isinstance(item, Exception):
                # astream 本身不 raise(L2),走到這裡代表 harness 之外出錯,例如建構 agent 失敗。
                # traceback 進 log(與 GlitchTip),前端只拿到類別名稱與 request id
                logger.error("agent stream failed", exc_info=item, extra=question_fields(question))
                yield _error_event(item)
                continue
            if isinstance(item, AgentFailure):
                # L2 擋下的失敗(逾時、步數超限、例外):data 是友善訊息,error 是錯誤代碼
                yield _failure_event(str(item), item.code)
                continue
            if not item:
                continue
            # dict = 側通道事件(進度提示 / 候選課程):原樣送出,不併進文字回覆
            if isinstance(item, dict):
                yield f"data: {json.dumps(item)}\n\n"
                continue
            yield f"data: {json.dumps({'data': str(item)})}\n\n"
    finally:
        # 使用者中途關掉分頁時 generator 會被 close(),這裡要把 agent 那條也停掉,
        # 否則它會繼續佔著 CPU 跑完整輪 —— 在本機那是好幾十分鐘的浪費。
        pump.cancel()

    if langfuse_handler:
        get_client().flush()
    yield f"data: {json.dumps({'data': 'SPECIAL_END_TOKEN'})}\n\n"


async def generate_non_streaming(question: str, session_id: str | None = None):
    """Generator for non-streaming response (single chunk). 一樣要拿 Brain 的名額,排隊時不送事件。"""
    from utils.ask_gate import QueueFull, get_gate

    yield _meta_event()
    try:
        ticket = get_gate().join()
    except QueueFull:
        yield _failure_event(_BUSY_MESSAGE, _BUSY_CODE)
        yield _END_EVENT
        return
    try:
        while ticket.waiting:
            ticket.changed.clear()
            await ticket.wait_change(_HEARTBEAT_SEC)
        try:
            # invoke 把逾時與失敗轉成一般文字,分不出來,所以非串流的耗時不算進預估
            # invoke 是同步的,整輪推論可能幾十秒到幾分鐘:放進 thread,別占住事件迴圈
            result = await asyncio.to_thread(get_agent().invoke, question, thread_id=session_id)
            yield f"data: {json.dumps({'data': result})}\n\n"
        except Exception as e:
            logger.error("agent invoke failed", exc_info=e, extra=question_fields(question))
            yield _error_event(e)
    finally:
        ticket.finish(ok=False)

    if langfuse_handler:
        get_client().flush()
    yield _END_EVENT


@app.get("/api/ask")
async def main(question: str = Query(..., pattern=r"\S"), stream: bool = True,
               session_id: str | None = None):
    """Chat endpoint supporting both streaming and non-streaming.

    Args:
        question: The user's question. Missing, empty or blank is a 422: nothing reaches the LLM.
        stream: If True, returns streaming SSE response. If False, returns single response.
        session_id: 對話識別碼。同一個 session_id 的多輪會共用上下文
            (追問「那第二門課的課綱?」要靠它)。不帶則視為一次性提問、無記憶。
    """
    _register_session(session_id)
    add_secret(question)
    logger.info("ask", extra={"stream": stream, **question_fields(question)})
    gen = (
        generate_streaming(question, session_id)
        if stream
        else generate_non_streaming(question, session_id)
    )
    gen = session_log.wrap_ask(gen, question, session_id)   # SESSION_LOG=on: record the turn for /admin
    return _ClosingStreamingResponse(
        gen,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# 課表面板 API —— 與 my_schedule_tool 共用同一份 session 狀態
# (面板手動改的、agent 改的,都是 tools/session_schedule 那份;衝堂規則也同一套)
# ---------------------------------------------------------------------------


def _schedule_payload(session_id: str) -> dict:
    courses = session_schedule.get_schedule(session_id)
    return {
        "session_id": session_id,
        "courses": session_schedule.to_dicts(courses),
        "total_credits": session_schedule.total_credits(courses),
    }


async def _schedule_payload_async(session_id: str) -> dict:
    """_schedule_payload 要用 psycopg2 查課,放進 thread,不卡事件迴圈。"""
    return await asyncio.to_thread(_schedule_payload, session_id)


def _register_session(session_id: str | None) -> None:
    """Session context for the logs: its hash, and its secrets to redact. The Moodle student id
    and password stored at login are secrets of every later request of the session too: an
    MCP error message in a later answer can carry them."""
    set_session(session_id)
    if session_id:
        add_secret(*session_moodle.secrets_for(session_id))


def _require_session(session_id: str | None) -> str:
    if not session_id:
        raise HTTPException(status_code=400, detail="缺少 session_id")
    _register_session(session_id)   # POST routes carry it in the body, which the middleware does not read
    return session_id


@app.post("/api/warmup", status_code=202)
async def warmup(payload: dict = Body(...)):
    """選課助理頁打開時呼叫一次:Brain 模型不在記憶體就在背景載入,第一題不必等十幾秒。

    立刻回應,不等載入。每個 session 最多一次;全域同時最多一個預熱、60 秒內不重複開始
    (utils/brain_warmup.py)。模型已載入時什麼都不送,不會重設它的閒置計時。"""
    raw = payload.get("session_id")
    if not isinstance(raw, str) or len(raw) > 128:
        raise HTTPException(status_code=400, detail="session_id 格式不對")
    session_id = _require_session(raw)
    try:
        from utils.brain_warmup import WARMUP

        status = WARMUP.request(session_id)
    except Exception as e:  # noqa: BLE001 - warming is only a speed-up; the page goes on without it
        logger.warning("warmup request failed (%s)", type(e).__name__)
        status = "error"
    logger.info("warmup request", extra={"warmup_status": status})
    return {"status": status}


@app.get("/api/demo")
async def get_demo():
    """示範題:DEMO_CACHE 開啟時回 ops/demo_questions.txt 的題目原文,前端做成按鈕,按下去的文字和快取一字不差。
    關閉時 questions 是空的。"""
    from utils.demo_cache import get_cache

    cache = get_cache()
    return {"enabled": cache.enabled, "questions": cache.questions if cache.enabled else []}


@app.get("/api/health")
async def get_health():
    """課程檢索實際選到的裝置(cuda / cpu)、重排開關與原因。

    fallback:route 是下一個請求會走的路(gpu、cpu、unavailable),gpu / cpu 兩層各自的
    冷卻狀態、連續失敗次數、最近一次失敗的種類與時間,各路徑服務過的請求數與最近一次退回的時間。
    只有種類與時間,不含提問內容與例外訊息。runtime 只說主引擎選了哪個裝置,目前實際走哪條路看 fallback。

    planner:規劃器的模型名稱、同時請求上限、進行中與排隊中的請求數、最近一次失敗的錯誤碼、原因與時間。
    不含端點網址與主機名稱。

    ask:/api/ask 的 Brain 名額(上限、執行中、排隊中、最近幾題的平均秒數、排隊滿被拒的次數)。
    demo_cache:示範題快取是否開啟;開啟時多帶快取鍵、題數、已有的快取數、命中與錄製次數(不含題目)。"""
    from course_search.planner_gate import get_gate
    from tools.retrieve import fallback_status, get_engine
    from utils.ask_gate import get_gate as get_ask_gate
    from utils.demo_cache import get_cache

    engine = get_engine()
    return {"runtime": engine.runtime.as_dict(),
            "courses": len(engine.bundle.catalog), "semester": engine.bundle.meta.get("semester"),
            "fallback": fallback_status(), "planner": get_gate().status(),
            "ask": get_ask_gate().status(), "demo_cache": get_cache().status()}


@app.get("/api/terms")
async def get_terms():
    """課表面板的學期選單:data.db 實際有資料的學期 + 目前系統鎖定的學期。

    面板讓使用者先選學期、再貼課程代碼,9 碼(全校課程查詢系統顯示的科目代號)才有辦法
    補成課表要用的 13 碼;順帶讓「這些是哪個學期的課」在畫面上看得見。

    學期清單在程序存活期間不變(資料包只經 ops.deploy 換,換完會重建 app),
    啟動時算一次存起來,不在每個請求裡查資料庫。
    """
    # 算過就直接回記憶體裡的;第一次(啟動時的預熱失敗才會走到)要查資料庫,放進 thread
    terms = session_schedule.cached_terms()
    if terms is None:
        terms = await asyncio.to_thread(session_schedule.available_terms)
    return {
        "terms": terms,
        "current": _current_term(),
    }


@app.get("/api/courses/{course_id}")
async def get_course(course_id: str):
    """課程詳細資料卡片:名稱、老師、時間、大綱各段落與官方連結。

    資料直接取自資料庫、不經 LLM —— 與候選課卡片同一個原則,課號不讓模型轉述。
    """
    course_id = course_id.strip().upper()
    if not course_info.COURSE_ID.match(course_id):
        raise HTTPException(
            status_code=400,
            detail="課程代碼格式不正確,應為 13 碼(4 碼學期加 9 碼科目代號)",
        )
    try:
        card = await asyncio.to_thread(course_info.fetch_card, course_id)
    except Exception as e:  # noqa: BLE001 — 資料庫沒開最常見,回可讀訊息而不是 500 堆疊
        # 細節(例外類別、連線字串、SQL)只進伺服器 log,不回給前端
        logger.exception("course card lookup failed for %s", course_id)
        raise HTTPException(
            status_code=503, detail="課程資料庫暫時無法查詢,請稍後再試"
        ) from e
    if card is None:
        raise HTTPException(status_code=404, detail=f"找不到課程代碼 {course_id}")
    return card


# 一次最多查幾門課的選上機率;志願序清單實務上不會超過這個數
_MAX_CHANCE_ITEMS = 100


# 這兩條路由自己驗型別、回固定訊息:FastAPI 的自動 422 會把輸入回寫進回應,
# 輸入是 1e999 或孤立 surrogate 時,序列化那份回應本身就會變成 500。
def _preference_items(payload: Any) -> list[dict]:
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise HTTPException(status_code=422, detail="items 必須是物件陣列")
    if len(items) > _MAX_CHANCE_ITEMS:
        raise HTTPException(status_code=400, detail=f"一次最多 {_MAX_CHANCE_ITEMS} 門課")
    return items


def _preference_text(item: dict, key: str) -> str:
    """字串欄位;沒給或 null 當空字串。"""
    value = item.get(key)
    if value is None:
        return ""
    if isinstance(value, str) and not any("\ud800" <= c <= "\udfff" for c in value):
        return value
    raise HTTPException(status_code=422, detail=f"{key} 必須是字串")


def _preference_model() -> preference_survival.ChanceModel:
    try:
        return preference_survival.get_model(preference_order.OFFICIAL_JSONL)
    except Exception:  # noqa: BLE001 — 資料檔壞掉:細節只進 log
        logger.exception("preference data cannot be loaded")
        raise HTTPException(status_code=503, detail="志願序資料暫時無法讀取") from None


@app.post("/api/preference/chances")
async def preference_chances(payload: Any = Body(...)):
    """志願序清單用:每門課排在第 rank 志願時的選上機率(官方分發結果的存活分析)。

    `items: [{course_id, time, rank}]`,rank 是清單裡的名次(第幾志願),不是填的數字 ——
    政大會把填的數字重新編成第 1、2、3…志願。不經 LLM,方法見 tools/preference_survival.py。

    沒有官方歷史的課(必修、選修、新開或改時段的班次)回 `available: false`,不給數字。
    """
    queries: list[tuple[str, str, int]] = []
    for item in _preference_items(payload):
        rank = item.get("rank")
        if not isinstance(rank, int) or isinstance(rank, bool):
            raise HTTPException(status_code=422, detail="rank 必須是整數")
        queries.append((_preference_text(item, "course_id"), _preference_text(item, "time"), rank))

    model = _preference_model()
    results = []
    for course_id, time, rank in queries:
        chance = model.chance(course_id, time, rank)
        if chance is None:
            results.append({"course_id": course_id, "rank": rank, "available": False})
            continue
        results.append({
            "course_id": course_id,
            "rank": rank,
            "available": True,
            "probability": round(chance.probability, 4),
            "label": preference_survival.describe(chance.probability),
            "terms": len(chance.history),
            "full_terms": chance.full_terms,
            "strictest": chance.strictest,
            "validated": chance.validated,
        })
    return {"items": results}


@app.post("/api/preference/optimize")
async def preference_optimize(payload: Any = Body(...)):
    """志願序建議:期望選上門數最大的排法(通識逐門相加、體育最多算一門)。

    `items: [{course_id, time}]` 依目前清單順序(第 1、2、3…志願)。沒有官方資料的課位置不動。
    只回建議,由使用者決定要不要套用 —— 清單的順序同時代表「最想上哪一門」,那是機率看不到的。
    """
    pairs = [(_preference_text(item, "course_id"), _preference_text(item, "time"))
             for item in _preference_items(payload)]
    if not pairs:
        raise HTTPException(status_code=400, detail="items 必須是非空陣列")

    model = _preference_model()
    # 8 門以內窮舉 40,320 種排法,放到 thread 裡算,別卡住其他請求
    plan = await asyncio.to_thread(preference_survival.optimize_order, model, pairs)
    return {
        "order": [pairs[i][0] for i in plan.order],
        "before": round(plan.before, 4),
        "after": round(plan.after, 4),
        "changed": plan.changed,
        "exact": plan.exact,
        "pinned": [pairs[i][0] for i in plan.pinned],
    }


@app.get("/api/schedule")
async def get_schedule(session_id: str | None = None):
    """取得這個 session 目前已排定的課表。"""
    return await _schedule_payload_async(_require_session(session_id))


@app.post("/api/schedule")
async def add_to_schedule(payload: dict = Body(...)):
    """加一門課。衝堂、或加入同一門課的另一個班時,自動移除舊的那幾門
    (回傳 removed 與 removed_reasons 讓前端照實提示使用者)。"""
    session_id = _require_session(payload.get("session_id"))
    # 面板可能只拿到 9 碼(使用者從全校課程查詢系統複製的科目代號),
    # 用選單選的學期補成 13 碼;13 碼原樣通過。
    course_id = session_schedule.normalize_course_id(
        payload.get("course_id"), payload.get("term")
    )
    if not course_id:
        raise HTTPException(status_code=400, detail="缺少 course_id")

    # add_course 與取課表都用 psycopg2 查課,整段放進同一個 thread,不卡事件迴圈
    result = await asyncio.to_thread(_add_course, session_id, course_id)
    if "error" in result:
        raise HTTPException(status_code=400, detail=result["error"])
    return result


def _add_course(session_id: str, course_id: str) -> dict:
    """成功回回應內容;失敗回 {"error": 訊息}。"""
    result = session_schedule.add_course(session_id, course_id)
    if not result["ok"]:
        return {"error": result["error"]}
    return {
        **_schedule_payload(session_id),
        "added": session_schedule.to_dicts([result["added"]])[0],
        "removed": session_schedule.to_dicts(result["removed"]),
        # {course_id: "same_name"|"conflict"} —— 前端據此決定提示措辭
        "removed_reasons": result.get("removed_reasons", {}),
        "already": result["already"],
    }


@app.delete("/api/schedule")
async def delete_from_schedule(session_id: str | None = None, course_id: str | None = None):
    """移除一門課;不給 course_id 則清空整份課表。"""
    session_id = _require_session(session_id)
    # remove_course / clear_schedule 要拿 session_schedule 的鎖,而 add_course 持鎖查資料庫,所以也放進 thread
    return await asyncio.to_thread(_delete_from_schedule, session_id, course_id)


def _delete_from_schedule(session_id: str, course_id: str | None) -> dict:
    if course_id:
        removed = session_schedule.remove_course(session_id, course_id)
    else:
        session_schedule.clear_schedule(session_id)
        removed = True
    return {**_schedule_payload(session_id), "removed": removed}


@app.post("/api/schedule/apply")
async def apply_schedule_plan(payload: dict = Body(...)):
    """一鍵套用一整份排課方案(聊天裡推薦的「方案 N」)。

    course_ids 來自 SSE 側通道的 `plans` 事件 —— 是 schedule_tool 排課當下的原始 id,
    完全沒經過 LLM 轉述,所以不會有抄錯 13 碼的問題。

    方案內部已由 scheduler 保證兩兩無衝堂、同名課只取一門,因此逐門加入時只可能撞到
    「課表裡原有的課」,那些照既有規則(同名課 / 衝堂)自動讓位 —— 與面板手動加課
    同一套規則,不另外發明。

    - `replace=true`:先清空再加,語意是「整張課表換成這個方案」
    - `replace=false`(預設):疊加在現有課表上

    單門課加失敗(例如撞到 MAX_COURSES 上限)不中斷整批,收進 `failed` 一起回報 ——
    半途拋 400 會留下一張加到一半的課表,使用者看不出停在哪裡。
    """
    session_id = _require_session(payload.get("session_id"))
    raw_ids = payload.get("course_ids")
    if not isinstance(raw_ids, list):
        raise HTTPException(status_code=400, detail="course_ids 必須是陣列")

    term = payload.get("term")
    course_ids: list[str] = []
    for raw in raw_ids:
        cid = session_schedule.normalize_course_id(raw, term)
        if cid and cid not in course_ids:
            course_ids.append(cid)
    if not course_ids:
        raise HTTPException(status_code=400, detail="缺少 course_ids")

    # 逐門加課每一門都查一次資料庫,整批放進 thread,不卡事件迴圈
    return await asyncio.to_thread(
        _apply_plan, session_id, course_ids, bool(payload.get("replace"))
    )


def _apply_plan(session_id: str, course_ids: list[str], replace: bool) -> dict:
    if replace:
        session_schedule.clear_schedule(session_id)

    applied: list[dict] = []
    failed: list[dict] = []
    removed: dict[str, dict] = {}
    removed_reasons: dict[str, str] = {}
    for cid in course_ids:
        result = session_schedule.add_course(session_id, cid)
        if not result["ok"]:
            failed.append({"course_id": cid, "error": result["error"]})
            continue
        applied.append(session_schedule.to_dicts([result["added"]])[0])
        for c in session_schedule.to_dicts(result["removed"]):
            removed[c["course_id"]] = c
        removed_reasons.update(result.get("removed_reasons", {}))

    # 方案內的課彼此不衝堂,所以理論上不會互相踢掉;仍把「最後仍在課表裡」的課從
    # 移除清單剔除,免得提示出現「已加入 X,已移除 X」這種自相矛盾的句子。
    applied_ids = {c["course_id"] for c in applied}
    return {
        **_schedule_payload(session_id),
        "applied": applied,
        "failed": failed,
        "removed": [c for cid, c in removed.items() if cid not in applied_ids],
        "removed_reasons": {
            k: v for k, v in removed_reasons.items() if k not in applied_ids
        },
    }


# ---------------------------------------------------------------------------
# 成績單 API —— 使用者自校務系統下載後上傳,用於個人化排課
#
# 隱私:上傳的原始 JSON **只在解析當下存在於記憶體**,解析完即丟棄——不寫檔、
# 不進資料庫、不寫暫存。只有去識別化結果(系級/已修課號/畢業缺口)留在 session
# 記憶體,程序重啟即清空,使用者也可隨時 DELETE 移除。
# ---------------------------------------------------------------------------

# 成績單 JSON 的大小上限(實際檔案約數十 KB,留寬裕餘量並擋住濫用)
MAX_RECORD_BYTES = 2 * 1024 * 1024


def _current_term() -> str:
    from paths import COURSE_SEMESTER, COURSE_YEAR

    return f"{COURSE_YEAR}{COURSE_SEMESTER}"


@app.get("/api/profile")
async def get_profile(session_id: str | None = None):
    """查詢這個 session 是否已上傳成績單(回摘要,不含任何個資)。"""
    session_id = _require_session(session_id)
    return session_profile.summary(session_profile.get_profile(session_id))


@app.post("/api/profile")
async def upload_profile(payload: dict = Body(...)):
    """上傳成績單 JSON。原始內容不落地,只保留去識別化的修課狀況。"""
    session_id = _require_session(payload.get("session_id"))
    record = payload.get("record")
    if record is None:
        raise HTTPException(status_code=400, detail="缺少 record(成績單 JSON 內容)")

    # 粗略擋住過大的輸入,避免記憶體被灌爆
    if len(json.dumps(record).encode("utf-8")) > MAX_RECORD_BYTES:
        raise HTTPException(status_code=413, detail="成績單檔案過大")

    try:
        profile = session_profile.set_profile(session_id, record, current_term=_current_term())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        # 只記例外類別:成績單內容不能進 log
        logger.warning("transcript parse failed", extra={"exc_type": type(e).__name__})
        raise HTTPException(status_code=400, detail="成績單解析失敗,請確認檔案格式") from None

    return session_profile.summary(profile)


@app.delete("/api/profile")
async def delete_profile(session_id: str | None = None):
    """移除這個 session 的修課資料。"""
    session_id = _require_session(session_id)
    existed = session_profile.clear_profile(session_id)
    return {"has_profile": False, "removed": existed}


# ── Moodle:每位使用者自己登入,帳密只存在記憶體(見 tools/session_moodle.py) ──────


@app.get("/api/moodle")
async def get_moodle(session_id: str | None = None):
    """這個 session 是否已連結 Moodle。不含密碼。"""
    session_id = _require_session(session_id)
    return {"enabled": moodle_enabled(), **session_moodle.summary(session_id)}


@app.post("/api/moodle")
async def login_moodle(payload: dict = Body(...)):
    """用 NCCU 學號密碼連結 Moodle。**先實際登入一次,成功才存**,錯的帳密不會留下來。"""
    session_id = _require_session(payload.get("session_id"))
    username = str(payload.get("username") or "").strip()
    password = str(payload.get("password") or "")
    add_secret(username, password)
    if not username or not password:
        raise HTTPException(status_code=400, detail="請輸入學號與密碼")
    if len(username) > 32 or len(password) > 128:
        raise HTTPException(status_code=400, detail="學號或密碼長度不正確")
    if session_moodle.too_many_failures(session_id):
        raise HTTPException(
            status_code=429,
            detail="登入失敗次數太多。為了避免學校鎖定你的帳號,請 15 分鐘後再試。",
        )

    # 驗證要走一次 NCCU SSO(數秒),丟到 thread 才不會卡住其他請求
    status, message = await asyncio.to_thread(verify_moodle_login, username, password)
    if status != 200:
        if status == 401:
            session_moodle.record_failure(session_id)
        raise HTTPException(status_code=status, detail=message)

    session_moodle.set_credentials(session_id, username, password)
    return {"enabled": True, **session_moodle.summary(session_id), "message": message}


@app.delete("/api/moodle")
async def logout_moodle(session_id: str | None = None):
    """登出:清掉這個 session 的 Moodle 帳密。"""
    session_id = _require_session(session_id)
    existed = session_moodle.clear_credentials(session_id)
    return {"enabled": moodle_enabled(), "connected": False, "removed": existed}


if __name__ == "__main__":
    import uvicorn

    # log_config=None: keep the JSON logging set up above; access_log=False: the middleware
    # writes the access line without the query string (which holds the question)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_config=None, access_log=False)
