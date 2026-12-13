"""Progress lines for the answer stream: what the agent is doing, in words the student can read.

main.py's astream sends them as {"type": "progress", "stage": ..., "text": ...} (format in its
docstring). Everything here is built from what the run already has: the tool's name and arguments,
the tool's output, the text the model wrote next to its tool calls. No extra LLM call. The only
outside call is brain_state(): one GET of Ollama's /api/ps on the Brain's own endpoint, with a short
timeout, so the student can be told the model is being loaded; any failure there is "unknown" and
nothing is shown.

Tool names never reach the student: an unknown tool gets the generic line or none.
"""
from __future__ import annotations

import asyncio
import logging
import re

import httpx

logger = logging.getLogger(__name__)

# ── model loading (Ollama unloads an idle model; loading it again takes about 16 s) ──────────────
WARM_ETA_SEC = 15
WARM_TEXT = f"正在喚醒模型（約 {WARM_ETA_SEC} 秒）…"
_PS_TIMEOUT_SEC = 1.5
LOADED, COLD, UNKNOWN = "loaded", "cold", "unknown"


def ps_url(base_url: str) -> str | None:
    """Ollama's /api/ps next to an OpenAI-compatible base URL (…/v1); None when it is not one."""
    base = (base_url or "").strip().rstrip("/")
    if not base.endswith("/v1"):
        return None
    return base.removesuffix("/v1") + "/api/ps"


def _same_model(a: str, b: str) -> bool:
    norm = lambda s: (s or "").strip().removesuffix(":latest")  # noqa: E731
    return bool(norm(a)) and norm(a) == norm(b)


_warned_mismatch = False


def model_state(payload: object, model: str) -> str:
    """LOADED when /api/ps lists the model, COLD only when it lists no model at all, UNKNOWN otherwise.

    A list with other names is UNKNOWN, not COLD: behind a proxy or with another tag spelling
    (gemma4:31b vs gemma4:31b-it-q4_K_M) every answer would otherwise claim the model is waking up."""
    global _warned_mismatch
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        return UNKNOWN
    models = [m for m in payload["models"] if isinstance(m, dict)]
    if not models:
        return COLD
    if any(_same_model(m.get("name", ""), model) or _same_model(m.get("model", ""), model) for m in models):
        return LOADED
    if not _warned_mismatch:
        _warned_mismatch = True
        logger.warning("brain state: /api/ps lists %d models, none named like OPENAI_MODEL; "
                       "the warming line stays off", len(models))
    return UNKNOWN


async def brain_state(base_url: str, model: str | None, api_key: str | None = None) -> str:
    """Whether the Brain model is in memory. Never raises; the key goes only to the Brain's own endpoint."""
    url = ps_url(base_url)
    if not url or not model:
        return UNKNOWN
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with asyncio.timeout(_PS_TIMEOUT_SEC), httpx.AsyncClient(timeout=_PS_TIMEOUT_SEC) as client:
            resp = await client.get(url, headers=headers)
        if resp.status_code != 200:
            return UNKNOWN
        return model_state(resp.json(), model)
    except Exception as e:  # noqa: BLE001 - display only; the answer goes on
        logger.debug("brain state check failed (%s)", type(e).__name__)
        return UNKNOWN


# ── the agent's steps ─────────────────────────────────────────────────────────
# Course tools: the frontend's waiting lines may say it is looking through course data only for these
COURSE_TOOLS = frozenset({"retrieve_tool", "course_info_tool", "schedule_tool"})
FIRST_THOUGHT = "正在理解你的問題…"
NEXT_THOUGHT = "正在看剛拿到的資料，想下一步…"
_NOTE_MAX = 60
_ARG_MAX = 30


def thinking_text(call_index: int) -> str:
    """call_index: 0 for the Brain's first call this turn."""
    return FIRST_THOUGHT if call_index == 0 else NEXT_THOUGHT


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _count_ids(value: object) -> int:
    if isinstance(value, list):
        return len([v for v in value if str(v).strip()])
    return len([v for v in re.split(r"[,，、\s]+", str(value or "")) if v])


def _args(data: object) -> dict:
    """on_tool_start's input: the tool arguments, minus the injected config."""
    raw = (data or {}).get("input") if isinstance(data, dict) else None
    return {k: v for k, v in raw.items() if k != "config"} if isinstance(raw, dict) else {}


def tool_text(name: str, data: object, labels: dict[str, str], names: dict[str, str] | None = None,
              n: int = 0) -> str | None:
    """The line for a tool that is starting, in words a person would use (agents.progress_phrases).
    labels: tool name -> the existing status sentence, for tools without a template (MCP tools).
    names: course_id -> course name known so far; n: which tool call of the answer this is (picks a wording)."""
    from agents import progress_phrases as say

    args, names = _args(data), names or {}
    if name == "retrieve_tool":
        return say.retrieve_start(n)
    if name == "course_info_tool":
        return say.course_info(args, names, n)
    if name == "schedule_tool":
        return say.schedule(args, n)
    if name == "my_schedule_tool":
        return say.my_schedule(args, names, n)
    if name == "preference_order_tool":
        return say.preference(args, n)
    if name == "user_profile_tool":
        return say.profile(n)
    return labels.get(name)


def course_name(course_id: str) -> str | None:
    """A course's name from the search engine's catalogue when it is already loaded (never loads it)."""
    try:
        import tools.retrieve as retrieve

        engine = retrieve._engine
        c = engine.course(course_id) if engine is not None else None
        return c.course.name if c is not None else None
    except Exception:  # noqa: BLE001 - display only
        return None


def tool_done_text(name: str, output: str, courses: int | None = None, plans: int | None = None,
                   failed: bool = False) -> str | None:
    """The line for a tool that finished, from its output; None when there is nothing worth saying.
    failed: the ToolMessage's status is error (ToolNode's own error messages start with Error:)."""
    if failed or output.lstrip()[:5].lower() == "error":
        return "這一步沒有拿到資料"
    if name == "retrieve_tool":
        return f"找到 {courses} 門候選課" if courses else "沒有找到完全符合的課"
    if name == "schedule_tool":
        return f"排出 {plans} 個方案" if plans else "這些課排不出符合條件的課表"
    if name == "course_info_tool":
        return "課程資料讀好了"
    return None


# A sentence that names a tool, an id or any English word, or carries markup or reasoning tags, is not
# shown: the student reads Chinese sentences only (我先用 retrieve_tool 查 would leak a tool name).
_NOTE_BLOCK = re.compile(r"[A-Za-z_]{3,}|[<>{}`\[\]=|]|\d{9,}")
_HAN = re.compile(r"[\u4e00-\u9fff]")
_FULL_WIDTH = str.maketrans({",": "，", "?": "？", "!": "！", ":": "：", ";": "；", "(": "（", ")": "）"})


def note_text(content: object, is_tool_call_text) -> str | None:
    """What the model wrote next to its tool calls (ReAct's 'I will look up…'), shortened to one line.
    None when empty, a tool call written as text, or not a plain Chinese sentence."""
    if isinstance(content, list):
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    text = str(content or "").strip()
    if not text or is_tool_call_text(text):
        return None
    first = re.split(r"(?<=[。！？!?])|\n", text, maxsplit=1)[0].strip()
    if _NOTE_BLOCK.search(first) or len(_HAN.findall(first)) < max(2, len(first) // 2):
        return None
    return _clip(first.translate(_FULL_WIDTH), _NOTE_MAX) or None
