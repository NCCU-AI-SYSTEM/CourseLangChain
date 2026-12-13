import asyncio
import json
import logging
import os
import threading
import time
import uuid

import fire
from dotenv import load_dotenv
from langfuse import get_client
from langfuse.langchain import CallbackHandler

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from agents import stream_progress as progress
from agents.answer_stream import AnswerGate
from agents.brain_agent import brain_agent
from agents.output_checks import TOOL_CALL_LEAK_MESSAGE as _TOOL_CALL_LEAK_MSG
from agents.output_checks import is_tool_call_text as _is_tool_call_text
from harness import (
    AgentFailure,
    EMPTY_MESSAGE,
    SafeAgentExecutor,
    describe_failure,
    check_output,
    sanitize_input,
)
from harness.grounding import (
    SAFE_FALLBACK_MSG,
    GroundingResult,
    build_evidence,
    ground_answer,
    human_texts,
    tool_outputs_from_messages,
)
from harness.zh_tw import to_traditional
from paths import OPENAI_API_KEY, OPENAI_BASE_URL, OPENAI_MODEL, STREAM_ANSWER, check_contract
from tools.mcp_tools import tool_status as mcp_tool_status
from tools.retrieve import parse_formatted_docs, retrieve_tool
from tools.schedule_tool import pop_plans, schedule_tool
from tools.search_progress import PLAN_EVENT, SEARCH_EVENT

load_dotenv(override=True)  # paths.py already did this; kept for direct runs

import observability  # noqa: E402
from observability.agent_callback import AgentTelemetry  # noqa: E402
from observability.context import answer_over, question_fields  # noqa: E402

observability.setup()   # app.py already did it; this covers running main.py as the CLI

# L1 擋下不安全輸入時回給使用者的訊息
_REJECT_MSG = "抱歉,您的輸入無法處理,請改用一般的課程查詢方式重新提問。"
# L3 驗證未通過時回給使用者的訊息。各驗證器自己的訊息(user_message)要透過
# harness.check_output 才拿得到;那個呼叫點由 P0-6(feat/output-validation)的 _finalize_answer 接上。
_INVALID_OUTPUT_MSG = "抱歉,這次的回答沒有通過系統檢查,請換個問法再試一次。"

# create_react_agent 裡「呼叫模型」那個節點的名稱。astream 只把這個節點的輸出當成回答;
# 開機時 _check_agent_node() 會確認 graph 裡真的有它,LangGraph 改名時才不會靜默失效。
AGENT_NODE = "agent"

# _stream_events 在模型的最終答案到了、開始 L3 核對之前送出的內部記號(不會送到前端)。
# astream 收到就把整體期限往後延 _GROUNDING_GRACE_SEC:核對要查一次當期資料庫,最壞約 4 秒
# (連線與查詢各 2 秒),答案已經生成了,不該因為整體逾時落在核對中途而丟掉。
_FINALIZING = object()
_GROUNDING_GRACE_SEC = 8.0

os.environ.setdefault(
    "LANGFUSE_BASE_URL", os.getenv("LANGFUSE_BASE_URL", "http://localhost:3000")
)
os.environ.setdefault("LANGFUSE_PUBLIC_KEY", os.getenv("LANGFUSE_PUBLIC_KEY") or "")
os.environ.setdefault("LANGFUSE_SECRET_KEY", os.getenv("LANGFUSE_SECRET_KEY") or "")

# Handlers and levels are set once in observability.logging_setup (JSON, on root), so the
# loggers in tools/ and harness/ are covered too.
logger = logging.getLogger("CourseLangGraph")

public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
secret_key = os.getenv("LANGFUSE_SECRET_KEY")
if public_key and secret_key:
    langfuse_handler = CallbackHandler()
    logger.info("Langfuse tracing enabled", extra={"langfuse_base_url": os.getenv("LANGFUSE_BASE_URL")})
else:
    langfuse_handler = None
    logger.info("Langfuse tracing off (no credentials)")


# on_tool_start 時送給前端的進度文字。刻意做成「工具名 → 人話」的對照表:
# 工具名不外流,前端只拿到可以直接顯示的句子,也就不必跟著後端的工具清單一起改。
# 對照不到的工具就不送——寧可不顯示進度,也不要把內部名稱漏出去。
_TOOL_STATUS = {
    retrieve_tool.name: "正在查詢課程…",   # 不寫死:工具改名時 import 會先炸,不會靜默失效
    "course_info_tool": "正在讀課程資料…",
    schedule_tool.name: "正在排課…",   # 同上:側通道也靠這個名字,不能靜默失效
    "my_schedule_tool": "正在更新你的課表…",
    "preference_order_tool": "正在查歷年志願序…",
    "user_profile_tool": "正在讀取修課紀錄…",
}


def _check_tool_status_keys() -> None:
    """確保 _TOOL_STATUS 的每個 key 都是實際註冊的工具名。

    工具一旦改名,進度提示只會安靜地不再出現 —— 畫面上沒有任何錯誤可循,
    而側通道的候選課程也會跟著消失。寧可在開機時大聲失敗。
    """
    from tools.registry import all_tools

    known = {getattr(t, "name", "") for t in all_tools()}
    unknown = sorted(set(_TOOL_STATUS) - known)
    if unknown:
        raise RuntimeError(
            f"_TOOL_STATUS 含有未註冊的工具名:{unknown}。"
            "工具可能被改名或移除,請同步更新 main.py 的對照表。"
        )


def _check_agent_node(graph) -> None:
    """確認 graph 有 AGENT_NODE 這個節點。

    astream 只把這個節點的 LLM 輸出當成回答;節點一旦改名,所有回答都會被濾掉,
    使用者每題都只拿到保底訊息。和 _check_tool_status_keys 一樣,寧可開機就失敗。
    """
    nodes = set(graph.get_graph().nodes)
    if AGENT_NODE not in nodes:
        raise RuntimeError(
            f"brain_agent 沒有 {AGENT_NODE!r} 節點(實際:{sorted(nodes)})。"
            "LangGraph 可能改了 create_react_agent 的節點名,請同步更新 main.py 的 AGENT_NODE。"
        )


def _tool_output_text(event: dict) -> str:
    """取 on_tool_end 事件裡的工具回傳文字。

    langgraph 依版本可能給 ToolMessage 物件或原始 str,兩種都要能取到內容。
    """
    output = (event.get("data") or {}).get("output")
    return str(getattr(output, "content", output) or "")


# ── L3 grounding(P0-6):最終答案送出前,課號與課程屬性要對得上工具輸出 ───────────
# 串流與非串流共用 `_finalize_answer`:先 grounding,再跑 harness 的 L3 登記表(check_output:
# 衝堂、system prompt 洩漏、工具呼叫外洩、外部連結改寫)。串流路徑的最終答案本來就整段一次送出
# (見 _stream_events 的 on_chat_model_end),所以先驗證再送不犧牲串流體驗。
#
# 對不上時送一個側通道事件給前端(前端不認得的 type 會忽略,可先上線):
#   {"type": "validation", "status": "corrected" | "replaced",
#    "message": "<可直接顯示的一句話>", "issues": [{"code": ..., "course": ...}]}
# 通過時不送。issues 的 course 是課名或課號,不含使用者問句。
_VALIDATION_MESSAGES = {
    "corrected": "部分課程資訊已依課程資料庫更正。",
    "replaced": "原本的回覆有對不上課程資料的內容,已改用課程資料庫的結果。",
}


def _validation_event(status: str, issues: list[dict]) -> dict:
    return {"type": "validation", "status": status, "message": _VALIDATION_MESSAGES[status], "issues": issues}


def _log_grounding(result: GroundingResult, n_ids: int, n_facts: int) -> None:
    """只記核對結果;不記使用者問句、回覆全文、session id。課號是公開資料。"""
    if result.status == "ok":
        return
    codes: dict[str, int] = {}
    for issue in result.issues:
        codes[issue.code] = codes.get(issue.code, 0) + 1
    unknown_ids = sorted({i.course for i in result.issues if i.code == "unknown_course_id"})
    logger.warning(
        "answer grounding: status=%s issues=%s unknown_ids=%s rows=%d dropped=%d evidence_ids=%d facts=%d",
        result.status, codes, unknown_ids, result.rows_total, result.rows_dropped, n_ids, n_facts,
        extra={"grounding_status": result.status, "issue_codes": codes},
    )


def _existing_course_ids(ids: list[str]) -> set[str]:
    """當期資料庫裡確實存在的課號(取代 harness-v2 的 V2 course_id_grounding,已移除)。"""
    from tools.session_schedule import existing_course_ids

    return existing_course_ids(ids)


def _current_term_code() -> str:
    """contract.yaml 的學年學期,例如 1151。外部工具給的課號只有往期的才不查當期資料庫。"""
    from paths import COURSE_SEMESTER, COURSE_YEAR

    return f"{COURSE_YEAR}{COURSE_SEMESTER}"


def _finalize_answer(
    content: str,
    thread_outputs: list[tuple[str, str]],
    turn_outputs: list[tuple[str, str]],
    user_input: str,
) -> tuple[str, dict | None]:
    """簡轉繁 → grounding → L3 登記表。回 (要送出的文字, validation 事件或 None)。

    任何一步拋例外都 fail closed:回保守句,不讓沒核對過的內容出去。
    """
    # 先轉再核對:grounding 與 L3 看到的就是最後要送的文字。只記被轉的字數,不記原文。
    # 有轉換時回傳的文字和原文不同,_store_validated_answer 會把對話歷史改成繁體版,這是要的。
    content, n_converted = to_traditional(content)
    if n_converted:
        logger.info("answer zh_tw filter: converted=%d", n_converted, extra={"zh_tw_converted": n_converted})
    try:
        evidence = build_evidence(thread_outputs, turn_outputs, user_input)
        result = ground_answer(content, evidence, existing_ids=_existing_course_ids, current_term=_current_term_code())
    except Exception as e:  # noqa: BLE001
        # 只記例外型別:堆疊的區域變數裡有使用者提問與回覆原文(Sentry 會帶出區域變數)
        logger.error("answer grounding crashed: %s", type(e).__name__)
        return SAFE_FALLBACK_MSG, _validation_event("replaced", [{"code": "grounding_error", "course": ""}])
    _log_grounding(result, len(evidence.ids), len(evidence.facts))
    issues = [{"code": i.code, "course": i.course} for i in result.issues]

    # context 的 user_input 給登記表的規則用;規則可能讀它判斷什麼是使用者自己說的
    verdict = check_output(result.output, context={"user_input": user_input})
    if not verdict.ok:
        logger.warning("output rejected by L3: %s", verdict.failed)
        message = verdict.user_message or _INVALID_OUTPUT_MSG
        return message, _validation_event("replaced", issues + [{"code": "l3_rejected", "course": ""}])
    # verdict.output 經過改寫器(例如拿掉外部連結);改寫不算課程資訊的更正,不送 validation 事件
    if result.status == "ok":
        return verdict.output, None
    return verdict.output, _validation_event(result.status, issues)


class CourseLangGraph:
    def __init__(self, cli: bool = False) -> None:
        # 資料成品與 contract.yaml 必須對得上,否則寧可不啟動(memo,每個 process 一次)
        check_contract()
        _check_tool_status_keys()
        _check_agent_node(brain_agent)
        self.brain_agent = brain_agent
        # L2:把 ReAct graph 包進安全外殼(step / timeout / exception 防護)
        self.executor = SafeAgentExecutor(brain_agent)
        logger.info("Brain Agent (ReAct) ready,三層 harness 已啟用。")

    def _base_config(self, thread_id: str | None = None,
                     telemetry: AgentTelemetry | None = None) -> RunnableConfig:
        """組 LangGraph config。

        thread_id 是對話記憶的鍵:同一個 thread_id 的多輪才會共用歷史。
        沒帶時發一個一次性 id——agent 掛了 checkpointer,少了 thread_id 會直接 raise,
        用一次性 id 等同「這輪無記憶」,比讓呼叫端炸掉好。
        """
        # 標成 RunnableConfig(TypedDict)而非普通 dict:LangChain 的 astream_events /
        # invoke 都要求這個型別,傳普通 dict 執行期雖然可行,但型別檢查器會報錯。
        callbacks: list = [h for h in (langfuse_handler, telemetry) if h is not None]
        config: RunnableConfig = {"callbacks": callbacks} if callbacks else {}
        config["configurable"] = {"thread_id": thread_id or f"ephemeral-{uuid.uuid4()}"}
        return config

    def invoke(self, user_input: str, thread_id: str | None = None) -> str:
        # L1:輸入清理
        text, is_safe = sanitize_input(user_input)
        if not is_safe:
            logger.warning("input rejected by L1 sanitizer", extra=question_fields(user_input))
            return _REJECT_MSG

        # L2:安全外殼執行(永不 raise)
        telemetry = AgentTelemetry()
        config = self._base_config(thread_id, telemetry)
        result = self.executor.run(text, config=config)
        output = result["output"]
        logger.info("agent done", extra={"stream": False, "steps": result["steps"],
                                         "elapsed_sec": result["elapsed_sec"], "agent_error": result["error"],
                                         **telemetry.summary()})
        if result["error"]:
            return output  # 已是友善訊息

        # L3:grounding(課號、時間、學分、老師)+ 登記表(衝堂、洩漏、外部連結)
        user_text = "\n".join(result.get("user_inputs") or [text])
        checked, _ = _finalize_answer(output, result.get("tool_outputs") or [],
                                      result.get("turn_tool_outputs") or [], user_text)
        if checked != output:
            self._store_validated_answer(config, output, checked)
        return checked

    @staticmethod
    def _replacement(messages: list, original: str, answer: str) -> dict | None:
        """把最後一則 AI 訊息換成送出的版本(add_messages 依 id 取代,不是追加)。

        只在那則訊息就是被核對的原始答案時才換:graph 還沒把最終答案寫進 checkpointer 就被取消時,
        最後一則 AI 訊息會是帶 tool_calls 的那則,換掉會弄壞對話歷史。
        """
        last = next((m for m in reversed(messages) if getattr(m, "type", None) == "ai"), None)
        if last is None or not getattr(last, "id", None):
            return None
        content = getattr(last, "content", "")
        text = content if isinstance(content, str) else "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
        if text.strip() != original.strip():
            return None
        return {"messages": [AIMessage(content=answer, id=last.id)]}

    def _store_validated_answer(self, config: RunnableConfig, original: str, answer: str) -> None:
        """checkpointer 要存使用者看到的版本,下一輪模型才不會讀到被更正前的課號與屬性。"""
        try:
            messages = self.brain_agent.get_state(config).values.get("messages", [])
            update = self._replacement(messages, original, answer)
            if update:
                self.brain_agent.update_state(config, update)
        except Exception as e:  # noqa: BLE001
            logger.warning("grounding: could not store the validated answer (%s)", type(e).__name__)

    async def _astore_validated_answer(self, config: RunnableConfig, original: str, answer: str) -> None:
        try:
            state = await self.brain_agent.aget_state(config)
            update = self._replacement(state.values.get("messages", []), original, answer)
            if update:
                await self.brain_agent.aupdate_state(config, update)
        except Exception as e:  # noqa: BLE001
            logger.warning("grounding: could not store the validated answer (%s)", type(e).__name__)

    async def _thread_context(
        self, config: RunnableConfig, turn_outputs: list[tuple[str, str]], user_input: str
    ) -> tuple[list[tuple[str, str]], str]:
        """(整個 thread 的工具輸出, 使用者說過的話)。

        state 裡本輪的 ToolMessage 與 turn_outputs 重複,只取最後一則使用者訊息之前的。
        讀不到 state(例如沒有 checkpointer)時只用本輪的,證據變少只會讓核對更嚴,不會放行。
        """
        try:
            state = await self.brain_agent.aget_state(config)
            messages = (state.values or {}).get("messages", [])
            thread, turn = tool_outputs_from_messages(messages)
            history, earlier = thread[: len(thread) - len(turn)], human_texts(messages)
        except Exception:  # noqa: BLE001
            logger.warning("grounding: could not read thread state, using this turn's tool outputs only")
            history, earlier = [], []
        texts = earlier if user_input in earlier else [*earlier, user_input]
        return history + turn_outputs, "\n".join(texts)

    async def _answer_gate(self, config: RunnableConfig, turn_outputs: list[tuple[str, str]],
                           user_input: str) -> AnswerGate | None:
        """這次 Brain 呼叫的送出閘門。證據在呼叫開始時就齊了(工具都跑完了)。

        草稿的核對不查當期資料庫(existing_ids=None):只出現在回顯裡的課號因此一律停送,
        最終答案照樣查。建不起來就回 None,這次呼叫不送草稿。
        """
        try:
            from tools.registry import all_tools

            thread_outputs, user_text = await self._thread_context(config, list(turn_outputs), user_input)
            evidence = build_evidence(thread_outputs, list(turn_outputs), user_text)
            term = _current_term_code()

            def ground(prefix: str) -> tuple[str, str, int]:
                r = ground_answer(prefix, evidence, existing_ids=None, current_term=term)
                return r.status, r.output, r.rows_dropped

            def check(draft: str) -> tuple[bool, str]:
                v = check_output(draft, context={"user_input": user_text})
                return v.ok, v.output

            return AnswerGate(ground=ground, check=check, tool_names=[getattr(t, "name", "") for t in all_tools()])
        except Exception as e:  # noqa: BLE001 - 沒有草稿只是變回整段送出
            logger.warning("answer stream gate unavailable (%s)", type(e).__name__)
            return None

    async def astream(self, user_input: str, thread_id: str | None = None):
        """逐段產出回覆。

        yield 兩種型別,呼叫端(app.py)要分開處理:
        - `str`:**最終答案**的完整文字(不是逐 token;ReAct 中間那幾則帶
          tool_calls 的訊息刻意不送,否則模型把工具呼叫寫成文字時會顯示在畫面上)
        - `dict`:側通道事件
          - `{"type": "status", "text": ...}`:工具開始執行的進度提示(不含工具名)。舊前端只認這個,
            照送;新前端改看 progress
          - `{"type": "progress", "stage": ..., "text": ...}`:回答過程的一句話,text 可直接顯示
            (繁中、全形標點、不含工具名與主機名)。stage:
            - `warming`:Brain 模型不在記憶體,正在載入;多帶 `eta_sec`(約幾秒)。/api/ps 明確查到沒有任何
              模型載入、而且本輪第一次 Brain 呼叫還沒回來時才送(查詢結果先到就取代第一句 thinking,
              後到就補在後面);查不到、列了別的模型都不送
            - `thinking`:Brain 開始一次呼叫(第一次「正在理解你的問題」,之後「看資料想下一步」)
            - `note`:Brain 呼叫工具前自己寫的那句話,只取第一句、最多 60 字,像工具呼叫的不送
            - `tool`:工作進度的一句人話,用模板把工具參數翻出來(agents/progress_phrases.py),
              例:正在查「統計學」的評分方式、正在把 11 門候選課拼成不衝堂的課表。課程檢索會送兩句:
              開始時「正在讀懂你想找什麼樣的課」,規劃器讀完、檢索之前再送「正在找星期三的機器學習相關的課」。
              多帶 `course`(bool),是課程工具(檢索、課程資料、排課)時為 true,前端據此挑等待語
            - `tool_done`:工具結束,結果摘要(例:找到 10 門候選課、排出 3 個方案);沒什麼好說的不送
          - `{"type": "search", "conditions": [...], "funnel": [...], "relaxed": [...], "rank": str,
            "shown": int}`:一次課程檢索的篩選過程,在該次的 courses 之前送(見 tools/search_progress.py)。
            conditions 是 `{label, text}`(星期/星期三、主題/機器學習);funnel 是 `{text, left}`,
            從「全部課程」起,依序經過硬性限制與每個條件後剩幾門;relaxed 是 `{label, left}`,
            依放寬順序,放寬該項後剩幾門;rank 是排序方式的一句話;shown 是列出幾門
          - `{"type": "courses", "courses": [...]}`:候選課程,course_id 直接取自
            工具輸出、不經 LLM 轉述
          - `{"type": "plans", "plans": [...]}`:排課方案(含每門課的 course_id),
            前端據此提供「一鍵套用整份方案」;方案編號與回覆文字裡的「方案 N」一致
          - `{"type": "validation", ...}`:最終答案經 L3 更正或換掉時才送,緊接在文字之後
            (格式見 `_validation_event`)
          - `{"type": "answer_delta", "text": ...}`:STREAM_ANSWER=on 時,最終答案生成中的草稿,前端接在已收到的
            草稿後面、標示核對中。只含過了送出閘門的完整行(agents/answer_stream.py):工具呼叫的文字、
            system prompt 片段、對不上課程資料的列不會出現。最後那則 `str` 才是權威版本,前端拿它整段取代草稿
          - `{"type": "answer_retract"}`:送過草稿後,那次 Brain 呼叫最後變成工具呼叫,或這一題逾時、失敗、
            沒有答案;前端清掉草稿。off 時兩種都不送

        app.py 在這些事件之外還會送(不經過 astream):
          - `{"type": "meta", "request_id": ...}`:每次回答的第一個事件
          - `{"type": "queue", "ahead": int, "eta_sec": int}`:Brain 名額滿了、正在排隊(utils/ask_gate.py)。
            ahead 是前面還有幾人(正在回答的加上排在前面的);eta_sec 約幾秒,沒有最近的耗時可算時不帶。
            位置或預估一變、以及每 15 秒送一次;輪到時送 `{"type": "queue", "ahead": 0, "started": true}`,
            之後才開始送上面這些事件。排隊已滿時不排,改送錯誤事件(error 為 `ask_busy`)
          - 示範題快取命中(utils/demo_cache.py)時,上面這些事件是錄好的重播,順序相同、節奏壓縮

        **永不 raise**(呼叫端取消除外):逾時、步數超限、例外都轉成一則友善的 `str`。
        """
        # L1:輸入清理(串流路徑同樣先擋)
        text, is_safe = sanitize_input(user_input)
        if not is_safe:
            logger.warning("input rejected by L1 sanitizer (stream)", extra=question_fields(user_input))
            yield _REJECT_MSG
            return
        telemetry = AgentTelemetry()
        started = time.monotonic()
        # _stream_events 填:first_llm_at(Brain 第一次回應的 monotonic 時間)、brain_state(/api/ps)
        stats: dict = {}
        leaked_tool_call = False
        # 這一題結束(答完、使用者按停止、L2 逾時)時 set:工具執行緒不會跟著取消,還在排隊的
        # 規劃器請求看到它就不送出(course_search/planner_gate.py)。工具執行緒複製這個 context。
        over = threading.Event()
        answer_over.set(over)

        # L2:和 invoke 路徑同一組保證 —— 步數上限(recursion_limit)、整體逾時、
        # 例外轉成友善訊息、沒有答案時給保底訊息。最終答案是一次整段送出(不是逐 token),
        # 所以逾時不會切斷「已經送到一半」的回答;已送出的側通道事件(進度、候選課程)
        # 本來就是完整的,保留不影響正確性。
        #
        # 逾時只計在「等下一個事件」上,不包住 yield:yield 時呼叫端在做什麼不歸我們管,
        # 而且在 async generator 裡跨 yield 包 asyncio.timeout,取消可能落在呼叫端那邊。
        events = self._stream_events(text, thread_id, telemetry, stats)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.executor.timeout_sec
        answered = False
        drafting = False   # 送過 answer_delta、還沒收到最終答案或收回
        error_code: str | None = None
        try:
            while True:
                try:
                    chunk = await asyncio.wait_for(
                        anext(events), timeout=max(0.0, deadline - loop.time())
                    )
                except StopAsyncIteration:
                    break
                if chunk is _FINALIZING:
                    deadline = max(deadline, loop.time() + _GROUNDING_GRACE_SEC)
                    continue
                if isinstance(chunk, dict) and chunk.get("type") in ("answer_delta", "answer_retract"):
                    drafting = chunk["type"] == "answer_delta"
                if isinstance(chunk, str):
                    answered = True
                    drafting = False
                    # _stream_events 攔下工具呼叫外洩時送的是這則訊息(observability 的 telemetry 欄位)
                    leaked_tool_call = leaked_tool_call or chunk == _TOOL_CALL_LEAK_MSG
                yield chunk
        except Exception as e:  # noqa: BLE001 — 包含逾時(TimeoutError)與 GraphRecursionError
            logger.exception("agent stream failed", extra=question_fields(text))
            message, error_code = describe_failure(e)
            logger.warning("agent stream ended with error=%s", error_code)
            if drafting:
                yield _RETRACT   # 畫面上的草稿沒經過完整 L3,失敗時不能留著
            # 標明是失敗,app.py 才會送成錯誤事件(前端顯示錯誤編號);模型沒回答的保底訊息不是失敗
            yield AgentFailure(message, error_code)
            return
        finally:
            over.set()
            await events.aclose()
            # 每一輪記一次,成功、失敗、使用者中途離開都算
            first_llm = stats.get("first_llm_at")
            logger.info("agent done", extra={"stream": True, "elapsed_sec": round(time.monotonic() - started, 2),
                                             "first_llm_sec": round(first_llm - started, 2) if first_llm else None,
                                             "brain_state": stats.get("brain_state", progress.UNKNOWN),
                                             "agent_error": error_code, "leaked_tool_call": leaked_tool_call,
                                             **telemetry.summary()})

        if not answered:
            # 模型最後一輪什麼都沒說(小模型偶爾如此)。invoke 路徑在這種情況也是回這句;
            # 串流若什麼都不送,前端只會停在進度提示,看起來像當掉。
            logger.warning("agent stream produced no final answer")
            if drafting:
                yield _RETRACT
            yield EMPTY_MESSAGE

    async def _stream_events(self, text: str, thread_id: str | None, telemetry: AgentTelemetry,
                             stats: dict | None = None):
        """`astream` 的事件處理:把 LangGraph 事件轉成要送出的 chunk。

        逾時與例外由 `astream` 處理,這裡只管「哪些事件要送、送什麼」。stats 收 log 用的量測
        (first_llm_at、brain_state)。
        """
        stats = {} if stats is None else stats
        brain_calls = 0
        tool_calls = 0
        names: dict[str, str] = {}   # course_id -> 課名,給進度句用(本輪查到的課)
        first_brain_done = False
        brain_state: str | None = None   # /api/ps 的結果,還沒回來是 None
        # 最終答案送出前跑 L3(_finalize_answer:grounding 加 check_output),模型把工具呼叫
        # 寫成文字當答案時直接換成固定訊息,不必核對。
        config: RunnableConfig = {
            **self._base_config(thread_id, telemetry),
            "recursion_limit": self.executor.recursion_limit,
        }
        seen_ids: set[str] = set()
        running_tools: set[str] = set()  # run_id of tools that have started but not ended
        turn_outputs: list[tuple[str, str]] = []  # (工具名, 輸出) — L3 grounding 的本輪證據
        stored: tuple[str, str] | None = None  # (模型原本的答案, 送出的版本),graph 跑完後寫回 checkpointer
        gate: AnswerGate | None = None   # STREAM_ANSWER=on 時,這次 Brain 呼叫的送出閘門
        # 和 Brain 的第一次呼叫同時查 /api/ps,誰都不等誰:結果當成一個事件併進來(_with_brain_state),
        # 只決定要不要送「正在喚醒模型」。查詢慢或失敗都不影響其他事件與答案。
        warm = asyncio.create_task(progress.brain_state(OPENAI_BASE_URL, OPENAI_MODEL, OPENAI_API_KEY))
        merged = None
        try:
            graph_events = self.brain_agent.astream_events(
                {"messages": [{"role": "user", "content": text}]},
                config=config,
                version="v2",
            )
            merged = _with_brain_state(graph_events, warm)
            async for event in merged:
                kind = event.get("event")
                if kind == _BRAIN_STATE:
                    brain_state = stats["brain_state"] = event["state"]
                    # 第一次呼叫已經開始、還沒回來時才補送;還沒開始的話,開始時送 warming 取代 thinking
                    if brain_state == progress.COLD and brain_calls and not first_brain_done:
                        yield _warming()
                    continue
                if kind == "on_tool_start":
                    running_tools.add(event.get("run_id"))
                elif kind == "on_tool_end":
                    running_tools.discard(event.get("run_id"))
                    turn_outputs.append((event.get("name") or "", _tool_output_text(event)))
                if kind in ("on_chat_model_start", "on_chat_model_stream", "on_chat_model_end") and running_tools.intersection(
                        event.get("parent_ids") or ()):
                    # 工具內部若自己透過 LangChain 呼叫 LLM,也會觸發
                    # on_chat_model_end,而且沒有 tool_calls —— 不攔的話那段輸出會被當成答案送出
                    continue
                is_brain = (event.get("metadata") or {}).get("langgraph_node") == AGENT_NODE
                if kind == "on_chat_model_start" and is_brain:
                    if brain_calls == 0 and brain_state == progress.COLD:
                        # 「理解問題」那句省掉:模型載入的十幾秒裡最上面那行要一直是這句
                        yield _warming()
                    else:
                        yield _progress("thinking", progress.thinking_text(brain_calls))
                    brain_calls += 1
                    if gate is not None and gate.started:
                        yield _RETRACT   # 上一次呼叫沒有正常結束(沒有 on_chat_model_end)就開始下一次
                    gate = None
                    if STREAM_ANSWER:
                        gate = await self._answer_gate(config, turn_outputs, text)
                    continue
                if kind == "on_chat_model_stream" and is_brain:
                    if gate is not None:
                        chunk = (event.get("data") or {}).get("chunk")
                        # 先轉繁體再進閘門:最終答案在 _finalize_answer 開頭也是先轉,閘門的 V3、grounding 要看同一份字
                        # (to_traditional 逐字,分段轉換等於整段轉換)
                        delta = gate.feed(to_traditional(_content_text(getattr(chunk, "content", "")))[0])
                        if delta:
                            yield {"type": "answer_delta", "text": delta}
                    continue
                if kind == "on_chat_model_end" and is_brain:
                    first_brain_done = True
                    stats.setdefault("first_llm_at", time.monotonic())
                    msg = (event.get("data") or {}).get("output")
                    if gate is not None and gate.started and getattr(msg, "tool_calls", None):
                        yield _RETRACT   # 送出的草稿其實是工具呼叫前的說明
                    gate = None
                    if getattr(msg, "tool_calls", None):
                        note = progress.note_text(getattr(msg, "content", ""), _is_tool_call_text)
                        # 原文也要過:note_text 會把標點改成全形、收空白,改過的字可能比對不到 prompt
                        if note and _shown(note) and _shown(_content_text(getattr(msg, "content", ""))):
                            yield _progress("note", note)
                if kind == "on_chat_model_end":
                    # 只送「最終答案」那一則。ReAct 迴圈裡每一次 LLM 呼叫都會產生文字,
                    # 但帶 tool_calls 的那些是過程,不該進畫面 —— 小模型常把工具呼叫
                    # 寫成 ```json {"name": ...} 這種文字,先前會原樣顯示給使用者。
                    #
                    # 也只認 agent 節點的呼叫:工具內部呼叫的 LLM
                    # 一樣會發出 on_chat_model_end,而且沒有 tool_calls,不過濾的話
                    # 那段輸出會被當成回答的一部分送到畫面上。
                    #
                    # 代價:最終答案不再逐字串流,而是一次到位。在本機(CPU-only,單次
                    # 呼叫以分鐘計)這個取捨划算 —— 等待期間的「還活著」訊號由
                    # on_tool_start 的進度提示與前端計時器負責,不必靠中間文字。
                    if (event.get("metadata") or {}).get("langgraph_node") != AGENT_NODE:
                        continue
                    msg = (event.get("data") or {}).get("output")
                    if msg is not None and not getattr(msg, "tool_calls", None):
                        content = getattr(msg, "content", "") or ""
                        if isinstance(content, list):  # 有些 provider 回結構化 content
                            content = "".join(
                                part.get("text", "") if isinstance(part, dict) else str(part)
                                for part in content
                            )
                        if content.strip():
                            if _is_tool_call_text(content):
                                logger.warning(
                                    "模型把工具呼叫當成最終答案輸出,已攔下不顯示給使用者"
                                )
                                yield _TOOL_CALL_LEAK_MSG
                            else:
                                yield _FINALIZING
                                thread_outputs, user_text = await self._thread_context(config, turn_outputs, text)
                                # 核對要查資料庫(同步的 psycopg2),丟到執行緒才不會卡住其他 SSE 連線;
                                # to_thread 會複製 contextvars,observability 的 request_id 跟得過去
                                answer, validation = await asyncio.to_thread(
                                    _finalize_answer, content, thread_outputs, turn_outputs, user_text
                                )
                                if answer != content:
                                    # 先記下再 yield:客戶端在這裡斷線時 generator 會停在 yield,不會往下走
                                    stored = (content, answer)
                                yield answer
                                if validation:
                                    yield validation
                elif kind == "on_tool_start":
                    # 進度提示。ReAct 在 CPU-only 下一題要數分鐘,中間必須讓使用者
                    # 看得出還在跑;但顯示的是人話,不是工具名。
                    # 外部 MCP 工具不在對照表裡(名字由對方決定),依來源給通用提示
                    name = event.get("name") or ""
                    status = _TOOL_STATUS.get(name) or mcp_tool_status(name)
                    if status:
                        yield {"type": "status", "text": status}
                    labels = {**_TOOL_STATUS, **({name: status} if status else {})}
                    try:
                        _remember_names(names, event.get("data"))
                        line = progress.tool_text(name, event.get("data"), labels, names, tool_calls)
                    except Exception as e:  # noqa: BLE001 - a display bug must not end the answer
                        logger.warning("progress line skipped (bug, %s) for %s", type(e).__name__, name)
                        line = labels.get(name)
                    tool_calls += 1
                    if line and _shown(line) and _shown(_args_text(event.get("data"))):
                        # course:前端的等待語可以說在翻課程資料;其他工具(Moodle、修課紀錄…)用中性的句子
                        yield {**_progress("tool", line), "course": name in progress.COURSE_TOOLS}
                elif kind == "on_custom_event" and event.get("name") == PLAN_EVENT:
                    # 規劃器讀完句子、檢索之前:「正在找星期三下午的機器學習相關的課」
                    text_ = (event.get("data") or {}).get("text")
                    if isinstance(text_, str) and text_ and _shown(text_):
                        yield {**_progress("tool", text_), "course": True}
                elif kind == "on_custom_event" and event.get("name") == SEARCH_EVENT:
                    # retrieve_tool 檢索完、回傳之前送的篩選過程(tools/search_progress.py)
                    data = event.get("data")
                    if isinstance(data, dict) and _shown_all(data):
                        yield {"type": "search", **data}
                elif kind == "on_tool_end" and event.get("name") == retrieve_tool.name:
                    # 側通道:候選課程直接取自工具輸出,不經 LLM 轉述,前端據此畫
                    # 「加入課表」按鈕——徹底避開模型抄錯 13 碼 course_id 的風險。
                    # 排課時同一輪可能查兩次,用 seen_ids 去重。
                    output = _tool_output_text(event)
                    found = parse_formatted_docs(output)
                    names.update({c["course_id"]: c["name"] for c in found if c.get("name")})
                    fresh = [c for c in found if c["course_id"] not in seen_ids]
                    if fresh:
                        seen_ids.update(c["course_id"] for c in fresh)
                        yield {"type": "courses", "courses": fresh}
                    line = progress.tool_done_text(retrieve_tool.name, output, courses=len(found),
                                                   failed=_tool_failed(event))
                    if line:
                        yield _progress("tool_done", line)
                elif kind == "on_tool_end" and event.get("name") == schedule_tool.name:
                    # 側通道:排課方案的結構化版本(含 course_id),前端據此畫「套用此方案」。
                    # 給模型讀的 Markdown 刻意沒有 id,所以這裡不是解析工具輸出,而是拿
                    # 那串輸出當鑰匙,把工具排課當下就備好的結構化方案領出來
                    # (見 tools/schedule_tool.py 的 _PLAN_CACHE)。
                    output = _tool_output_text(event)
                    plans = pop_plans(output)
                    if plans:
                        yield {"type": "plans", "plans": plans}
                    line = progress.tool_done_text(schedule_tool.name, output, plans=len(plans or []),
                                                   failed=_tool_failed(event))
                    if line:
                        yield _progress("tool_done", line)
                elif kind == "on_tool_end":
                    line = progress.tool_done_text(event.get("name") or "", _tool_output_text(event),
                                                   failed=_tool_failed(event))
                    if line:
                        yield _progress("tool_done", line)

        finally:
            warm.cancel()
            if merged is not None:
                # async for 不會替我們關:沒關的話讀 graph 的 task 會在背景把整輪跑完
                await merged.aclose()
            if stored is not None:
                # 要等 graph 跑完:最終那則 AI 訊息在 on_chat_model_end 時還沒寫進 checkpointer。
                # 客戶端斷線或整體逾時(generator 被關掉或取消)時也要寫回,shield 讓寫回不被取消打斷。
                await asyncio.shield(self._astore_validated_answer(config, *stored))

_RETRACT = {"type": "answer_retract"}


def _args_text(data: object) -> str:
    """工具參數的原文(進度句會把它們放進「」),給 _shown 檢查。"""
    args = (data or {}).get("input") if isinstance(data, dict) else None
    try:
        return json.dumps(args, ensure_ascii=False) if args is not None else ""
    except (TypeError, ValueError):
        return str(args)


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return []


def _shown_all(data: object) -> bool:
    """篩選過程(search 事件)的條件來自規劃器,規劃器讀的是模型寫的查詢句:每個字串與全部接起來都要過 V3。"""
    texts = _strings(data)
    return all(_shown(t) for t in texts) and _shown("\n".join(texts))


def _shown(text: str) -> bool:
    """進度句裡有模型寫的字(工具前的說明、工具參數),送出前跟最終答案一樣過 V3;檢查不在就不送。"""
    from agents.output_checks import prompt_leak_check

    check = prompt_leak_check()
    try:
        # 原文與轉成繁體的都要過:模型用簡體字照抄 prompt 時,原文比對不到
        return check is not None and check(text)[0] and check(to_traditional(text)[0])[0]
    except Exception:  # noqa: BLE001 - 檢查出錯就不送這一句,答案不受影響
        return False


def _content_text(content: object) -> str:
    """chunk 或訊息的 content:字串,或部分 provider 給的結構化清單。"""
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return content if isinstance(content, str) else ""


def _progress(stage: str, text: str) -> dict:
    return {"type": "progress", "stage": stage, "text": text}


def _warming() -> dict:
    return {**_progress("warming", progress.WARM_TEXT), "eta_sec": progress.WARM_ETA_SEC}


def _remember_names(names: dict[str, str], data: object) -> None:
    """Course ids in the tool's arguments that this answer has not seen: their names from the catalogue."""
    args = (data or {}).get("input") if isinstance(data, dict) else None
    if not isinstance(args, dict):
        return
    from agents.progress_phrases import split_ids

    for key in ("course_ids", "course_id"):
        for cid in split_ids(args.get(key))[:10]:
            if cid not in names:
                name = progress.course_name(cid)
                if name:
                    names[cid] = name


def _tool_failed(event: dict) -> bool:
    return getattr((event.get("data") or {}).get("output"), "status", None) == "error"


# _with_brain_state 併進來的內部事件(不送前端):{"event": _BRAIN_STATE, "state": loaded|cold|unknown}
_BRAIN_STATE = "brain_state"


class _GraphFailed:
    def __init__(self, exc: BaseException):
        self.exc = exc


async def _with_brain_state(graph_events, warm: asyncio.Task):
    """The graph's events plus one {"event": _BRAIN_STATE} when the /api/ps check finishes, in arrival order.

    The graph is read by its own task into a queue, so neither side waits for the other: a slow check
    delays no event, and the check's result arrives while the first Brain call is still loading the model
    (no graph event comes in those seconds). Exceptions from the graph are raised here as before; closing
    this generator (answer done, client gone, timeout) cancels the reader and the check."""
    queue: asyncio.Queue = asyncio.Queue()
    end = object()

    async def read():
        try:
            async for e in graph_events:
                await queue.put(e)
        except asyncio.CancelledError:
            raise
        except BaseException as e:  # noqa: BLE001 - handed to the consumer, which raises it
            await queue.put(_GraphFailed(e))
            return
        await queue.put(end)

    def checked(task: asyncio.Task) -> None:
        if not task.cancelled():
            state = progress.UNKNOWN if task.exception() else task.result()
            queue.put_nowait({"event": _BRAIN_STATE, "state": state})

    warm.add_done_callback(checked)
    reader = asyncio.create_task(read())
    try:
        while True:
            item = await queue.get()
            if item is end:
                return
            if isinstance(item, _GraphFailed):
                raise item.exc
            yield item
    finally:
        warm.remove_done_callback(checked)
        reader.cancel()
        try:
            await reader
        except BaseException:  # noqa: BLE001 - the reader's cancellation or its last failure
            pass
        aclose = getattr(graph_events, "aclose", None)
        if aclose is not None:
            await aclose()


async def main():
    agent = CourseLangGraph(cli=True)
    # 整個 REPL 共用一個 thread_id,多輪追問才接得起來(輸入 new 可開新對話)
    thread_id = f"cli-{uuid.uuid4()}"
    while True:
        query = input("User: ")
        if query.lower() in ["exit", "quit", "q"]:
            break
        if query.lower() == "new":
            thread_id = f"cli-{uuid.uuid4()}"
            print("(已開始新對話,先前的上下文不再沿用)\n")
            continue
        print("Bot:")
        result = agent.invoke(query, thread_id=thread_id)
        print(result)
        print()
    if langfuse_handler:
        get_client().flush()


if __name__ == "__main__":
    fire.Fire(main)
