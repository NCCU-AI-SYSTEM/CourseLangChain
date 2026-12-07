"""OpenAI-compatible /chat/completions client for the planner, with a JSON-schema reply.

The Brain Agent talks through LangChain (utils/llm.py); the planner needs one plain request
with response_format and no tool calling, so it has this small urllib client instead. Settings
come from paths.py (PLANNER_*), defaulting to the agent's endpoint. course_search.planner_gate limits
how many calls run at once and turns a failed one into a busy error.

From scheduling_test v5.0（2dd2834） src/llm/openai_http.py, with ChatResult and
parse_json_object from src/llm/ollama_http.py.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass


_MIN_ATTEMPT_SEC = 1.0


@dataclass
class ChatResult:
    content: str
    tool_calls: list[dict]
    seconds: float
    prompt_tokens: int
    output_tokens: int
    eval_seconds: float
    error: str = ""
    prompt_seconds: float = 0.0
    # what failed, without the error text (which can hold a host name): timeout, connection, http_<code>,
    # error; "" on success. planner_gate picks the error code and logs by it.
    kind: str = ""


def failure_kind(e: BaseException) -> str:
    if isinstance(e, urllib.error.HTTPError):
        return f"http_{e.code}"
    if isinstance(e, urllib.error.URLError) and isinstance(e.reason, BaseException):
        e = e.reason
    if isinstance(e, TimeoutError):                  # socket.timeout is TimeoutError since 3.10
        return "timeout"
    if isinstance(e, (urllib.error.URLError, ConnectionError, OSError)):
        return "connection"
    return "error"


def parse_json_object(text: str) -> dict | None:
    """First JSON object in a reply. Some endpoints ignore response_format and wrap the
    object in a ```json fence, so plain json.loads is not enough."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group())
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) else None


def chat(model: str, messages: list[dict], *, fmt: dict | str | None = None, temperature: float = 0.0,
         timeout: float | None = None, connect_retries: int = 1, options: dict | None = None,
         **_ignored) -> ChatResult:
    """options (Ollama runtime options) have no equivalent on these endpoints and are dropped.

    timeout (default PLANNER_TIMEOUT) bounds the whole call. Only a connection error (refused, reset,
    name not found) is retried, connect_retries times, with what is left of the timeout. A timeout is
    not retried: the endpoint is busy and a retry would double the wait. An HTTP error is not either.
    """
    from paths import PLANNER_API_KEY, PLANNER_BASE_URL, PLANNER_EXTRA, PLANNER_TIMEOUT

    deadline = time.monotonic() + (PLANNER_TIMEOUT if timeout is None else timeout)

    base = PLANNER_BASE_URL.rstrip("/")
    body: dict = {"model": model, "messages": messages, "stream": False, "temperature": temperature}
    if isinstance(fmt, dict):
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": fmt}}
    elif fmt == "json":
        body["response_format"] = {"type": "json_object"}
    body |= PLANNER_EXTRA
    headers = {"Content-Type": "application/json"}
    if PLANNER_API_KEY:
        headers["Authorization"] = f"Bearer {PLANNER_API_KEY}"
    data = json.dumps(body).encode()
    for attempt in range(connect_retries + 1):
        t0 = time.time()
        try:
            req = urllib.request.Request(f"{base}/chat/completions", data=data, headers=headers)
            with urllib.request.urlopen(req, timeout=max(deadline - time.monotonic(), 0.1)) as r:
                d = json.loads(r.read())
            usage = d.get("usage") or {}
            msg = (d.get("choices") or [{}])[0].get("message") or {}
            seconds = time.time() - t0
            return ChatResult(msg.get("content") or "", msg.get("tool_calls") or [], seconds,
                              usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), seconds)
        except urllib.error.HTTPError as e:
            return ChatResult("", [], time.time() - t0, 0, 0, 0, error=f"HTTP {e.code}", kind=failure_kind(e))
        except Exception as e:  # noqa: BLE001 - the caller turns it into a busy error; record why
            kind = failure_kind(e)
            if kind == "connection" and attempt < connect_retries and deadline - time.monotonic() >= _MIN_ATTEMPT_SEC:
                continue
            return ChatResult("", [], time.time() - t0, 0, 0, 0, error=repr(e)[:200], kind=kind)
    return ChatResult("", [], 0, 0, 0, 0, error="retries exhausted", kind="error")
