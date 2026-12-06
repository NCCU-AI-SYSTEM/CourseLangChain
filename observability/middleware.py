"""Request id, request context and the access log line, as plain ASGI middleware.

Plain ASGI rather than Starlette's BaseHTTPMiddleware, which wraps the response body
in its own stream and interferes with the SSE heartbeat of /api/ask.

- X-Request-ID: taken from the request when it is a plausible id (nginx sends one),
  otherwise generated; set on the response so the browser and nginx see the same id.
- The access line has method, route, status and duration, never the query string:
  /api/ask carries the question there.
- Unhandled exceptions are answered here, not by FastAPI's exception_handler(Exception):
  that one lives in ServerErrorMiddleware, outside this middleware, where the request id
  is already gone and the response would not carry X-Request-ID.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from urllib.parse import parse_qs

from observability import context

logger = logging.getLogger("access")
error_logger = logging.getLogger("app")

_ERROR_BODY = "系統發生錯誤,請稍後再試"


def _header(scope, name: bytes) -> str | None:
    for key, value in scope.get("headers") or ():
        if key == name:
            return value.decode("latin-1")
    return None


def _session_from_query(scope) -> str | None:
    values = parse_qs(scope.get("query_string", b"").decode("latin-1")).get("session_id")
    return values[0] if values else None


class RequestContextMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = _header(scope, b"x-request-id")
        rid: str = incoming if incoming and context.valid_request_id(incoming) else context.new_request_id()
        session_id = _session_from_query(scope)
        tokens = (context.request_id.set(rid), context.route.set(scope.get("path")),
                  context.session_hash.set(context.hash_text(session_id)),
                  context._secrets.set(()))   # this request's secrets start empty
        context.add_secret(session_id)
        start = time.monotonic()
        status: int | None = None
        events = 0

        async def send_wrapper(message):
            nonlocal status, events
            if message["type"] == "http.response.start":
                status = message["status"]
                message = {**message, "headers": [*message.get("headers", []), (b"x-request-id", rid.encode())]}
            elif message["type"] == "http.response.body":
                events += (message.get("body") or b"").count(b"\n\n")
            await send(message)

        disconnected = False
        try:
            await self.app(scope, receive, send_wrapper)
        except asyncio.CancelledError:   # the client went away mid-stream
            disconnected = True
            raise
        except Exception as exc:
            error_logger.error("unhandled error", exc_info=exc)
            if status is not None:
                # The response already started (a stream): end the body and stop here. Re-raising
                # would only make uvicorn log the traceback again, after the context (request
                # id, secrets to redact) has been reset.
                try:
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
                except Exception:  # noqa: BLE001 - the client may be gone already
                    pass
                return
            status = 500
            body = json.dumps({"detail": _ERROR_BODY, "request_id": rid}, ensure_ascii=False).encode()
            await send({"type": "http.response.start", "status": 500,
                        "headers": [(b"content-type", b"application/json"),
                                    (b"content-length", str(len(body)).encode()),
                                    (b"x-request-id", rid.encode())]})
            await send({"type": "http.response.body", "body": body})
        finally:
            template = getattr(scope.get("route"), "path", None) or scope.get("path")
            fields = {"method": scope.get("method"), "route": template,
                      "status": 499 if disconnected and status in (None, 200) else status,
                      "duration_ms": round((time.monotonic() - start) * 1000)}
            if events and scope.get("path") == "/api/ask":
                fields["sse_events"] = events
            if disconnected:
                fields["disconnected"] = True
            logger.info("request", extra=fields)
            for var, token in zip((context.request_id, context.route, context.session_hash, context._secrets), tokens):
                var.reset(token)
