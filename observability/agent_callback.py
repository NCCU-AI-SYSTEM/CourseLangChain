"""Brain Agent telemetry: how long each tool and model call took, and what failed.

Never logs inputs or outputs: tool results include Moodle course data and grades, and
model messages contain the student's question. A tool that answers "ERROR: ..." (the
tools' contract instead of raising) is logged as a tool error by name only.

One instance per request (main.py builds it with the request's config), so it can also
count what happened for the summary line at the end of the request.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger("agent")


def _text(output: Any) -> str:
    content = getattr(output, "content", output)
    return content if isinstance(content, str) else ""


def error_kind(error: BaseException) -> str:
    """timeout / connect / http_<status> / the exception class name."""
    name = type(error).__name__
    if "Timeout" in name or isinstance(error, TimeoutError):
        return "timeout"
    if "Connection" in name or isinstance(error, ConnectionError):
        return "connect"
    status = getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)
    return f"http_{status}" if status else name


def _model_name(serialized: dict | None, kwargs: dict) -> str | None:
    meta = kwargs.get("metadata") or {}
    params = (serialized or {}).get("kwargs") or {}
    return meta.get("ls_model_name") or params.get("model_name") or params.get("model")


class AgentTelemetry(BaseCallbackHandler):
    def __init__(self) -> None:
        self._started: dict[UUID, tuple[str, float]] = {}
        self._lock = threading.Lock()     # tools of one request can run on several threads
        self.tool_calls = 0
        self.tool_errors = 0
        self.llm_calls = 0
        self.llm_errors = 0

    def _count(self, name: str) -> None:
        with self._lock:
            setattr(self, name, getattr(self, name) + 1)

    def _start(self, run_id: UUID, name: str) -> None:
        with self._lock:
            self._started[run_id] = (name, time.monotonic())

    def _finish(self, run_id: UUID) -> tuple[str, int]:
        with self._lock:
            name, t0 = self._started.pop(run_id, ("?", time.monotonic()))
        return name, round((time.monotonic() - t0) * 1000)

    # ── tools ──
    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        self._count("tool_calls")
        self._start(run_id, (serialized or {}).get("name") or kwargs.get("name") or "?")

    def on_tool_end(self, output, *, run_id, **kwargs):
        tool, ms = self._finish(run_id)
        if _text(output).lstrip().startswith("ERROR:"):
            self._count("tool_errors")
            logger.warning("tool returned an error", extra={"tool": tool, "duration_ms": ms, "tool_error": True})
        else:
            logger.info("tool done", extra={"tool": tool, "duration_ms": ms})

    def on_tool_error(self, error, *, run_id, **kwargs):
        tool, ms = self._finish(run_id)
        self._count("tool_errors")
        logger.warning("tool raised", extra={"tool": tool, "duration_ms": ms, "exc_type": type(error).__name__})

    # ── models ──
    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self._count("llm_calls")
        self._start(run_id, _model_name(serialized, kwargs) or "?")

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        self._count("llm_calls")
        self._start(run_id, _model_name(serialized, kwargs) or "?")

    def on_llm_end(self, response, *, run_id, **kwargs):
        model, ms = self._finish(run_id)
        fields: dict[str, Any] = {"model": model, "duration_ms": ms}
        usage = (getattr(response, "llm_output", None) or {}).get("token_usage") or {}
        if usage:
            fields["prompt_tokens"] = usage.get("prompt_tokens")
            fields["completion_tokens"] = usage.get("completion_tokens")
        logger.info("llm done", extra=fields)

    def on_llm_error(self, error, *, run_id, **kwargs):
        model, ms = self._finish(run_id)
        self._count("llm_errors")
        logger.warning("llm failed", extra={"model": model, "duration_ms": ms, "kind": error_kind(error),
                                            "exc_type": type(error).__name__})

    def summary(self) -> dict:
        return {"tool_calls": self.tool_calls, "tool_errors": self.tool_errors,
                "llm_calls": self.llm_calls, "llm_errors": self.llm_errors}
