"""OpenAI-compatible /chat/completions client for the planner, with a JSON-schema reply.

The Brain Agent talks through LangChain (utils/llm.py); the planner needs one plain request
with response_format and no tool calling, so it has this small urllib client instead. Settings
come from paths.py (PLANNER_*), defaulting to the agent's endpoint; course_search.planner_route passes
each endpoint's own (base_url, api_key, extra, timeout) to send the request to the primary or the fallback.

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
    # error; "" on success. planner_route routes, counts and logs by it.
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
         timeout: float | None = None, retries: int = 2, options: dict | None = None,
         base_url: str | None = None, api_key: str | None = None, extra: dict | None = None,
         **_ignored) -> ChatResult:
    """options (Ollama runtime options) have no equivalent on these endpoints and are dropped.
    base_url, api_key and extra default to PLANNER_BASE_URL, PLANNER_API_KEY and PLANNER_EXTRA.

    timeout (default PLANNER_TIMEOUT) bounds the whole call, 429 retries included: each attempt
    gets what is left of it, and a retry is made only if at least _MIN_ATTEMPT_SEC is left after
    its back-off (a retry with less would almost surely time out).
    """
    from paths import PLANNER_API_KEY, PLANNER_BASE_URL, PLANNER_EXTRA, PLANNER_TIMEOUT

    deadline = time.monotonic() + (PLANNER_TIMEOUT if timeout is None else timeout)

    base = (PLANNER_BASE_URL if base_url is None else base_url).rstrip("/")
    api_key = PLANNER_API_KEY if api_key is None else api_key
    body: dict = {"model": model, "messages": messages, "stream": False, "temperature": temperature}
    if isinstance(fmt, dict):
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": fmt}}
    elif fmt == "json":
        body["response_format"] = {"type": "json_object"}
    body |= PLANNER_EXTRA if extra is None else extra
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(body).encode()
    for attempt in range(retries + 1):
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
            backoff = 2 * 2 ** attempt
            if e.code == 429 and attempt < retries and deadline - (time.monotonic() + backoff) >= _MIN_ATTEMPT_SEC:
                time.sleep(backoff)
                continue
            return ChatResult("", [], time.time() - t0, 0, 0, 0, error=f"HTTP {e.code}", kind=failure_kind(e))
        except Exception as e:  # noqa: BLE001 - the planner falls back to the raw query; record why
            return ChatResult("", [], time.time() - t0, 0, 0, 0, error=repr(e)[:200], kind=failure_kind(e))
    return ChatResult("", [], 0, 0, 0, 0, error="retries exhausted", kind="error")
