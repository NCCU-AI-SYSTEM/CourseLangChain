"""Error reports to GlitchTip (Sentry protocol). Off unless SENTRY_DSN is set.

Without SENTRY_DSN the SDK is not even imported, so nothing changes and nothing is sent.

What is never sent: request bodies (Moodle password, transcript), the query string
(/api/ask carries the question), cookies and auth headers, stack frame local variables
(login_moodle holds the password in one), and the user. Every event is tagged with the
request id the browser shows, so a student's report leads to the event.

Pinned to sentry-sdk 2.x: 3.0 replaced send_default_pii and include_local_variables with
data_collection; move both when upgrading.
"""
from __future__ import annotations

import logging
import os

from observability import context

SENTRY_DSN = os.getenv("SENTRY_DSN", "")
SENTRY_ENVIRONMENT = os.getenv("SENTRY_ENVIRONMENT", "production")
SENTRY_RELEASE = os.getenv("SENTRY_RELEASE") or None

_DROP_HEADERS = {"authorization", "cookie", "x-api-key"}

# Fields the SDK or this module fills in, never user text: GlitchTip groups, filters and alerts
# on them, so a question that happens to read "error" or "python" must not replace them.
# tags and contexts are kept whole, so they must never carry user text: set_tag() and
# set_context() take only values this code produces (request_id, session_hash, route,
# search_backend); a question, a session id or Moodle data put there would not be redacted.
_EVENT_FIXED = {"event_id", "timestamp", "start_timestamp", "level", "logger", "platform", "environment",
                "release", "dist", "server_name", "sdk", "tags", "contexts", "modules", "fingerprint",
                "transaction", "transaction_info", "type"}
_EXCEPTION_FIXED = {"type", "module", "mechanism"}
_BREADCRUMB_FIXED = {"timestamp", "level", "category", "type"}


def _redact_fields(value: dict, fixed: set[str]) -> dict:
    return {k: v if k in fixed else context.redact_obj(v) for k, v in value.items()}


def _redact_event(event: dict) -> dict:
    """redact_obj on the free text of an event; the fixed fields stay as they are."""
    out = _redact_fields(event, _EVENT_FIXED | {"exception", "breadcrumbs"})
    exc = event.get("exception")
    if isinstance(exc, dict) and isinstance(exc.get("values"), list):
        out["exception"] = {**exc, "values": [_redact_fields(v, _EXCEPTION_FIXED) if isinstance(v, dict)
                                              else context.redact_obj(v) for v in exc["values"]]}
    elif exc is not None:
        out["exception"] = context.redact_obj(exc)
    crumbs = event.get("breadcrumbs")
    if isinstance(crumbs, dict) and isinstance(crumbs.get("values"), list):
        out["breadcrumbs"] = {**crumbs, "values": [_redact_fields(c, _BREADCRUMB_FIXED) if isinstance(c, dict)
                                                   else context.redact_obj(c) for c in crumbs["values"]]}
    elif crumbs is not None:
        out["breadcrumbs"] = context.redact_obj(crumbs)
    return out


def scrub(event: dict, hint: dict | None = None) -> dict:
    """before_send / before_breadcrumb: remove what must not leave the server; add context tags."""
    request = event.get("request")
    if isinstance(request, dict):
        for key in ("query_string", "data", "cookies", "env"):
            request.pop(key, None)
        if isinstance(request.get("url"), str):
            request["url"] = request["url"].split("?", 1)[0]
        headers = request.get("headers")
        if isinstance(headers, dict):
            request["headers"] = {k: v for k, v in headers.items() if k.lower() not in _DROP_HEADERS}
    event.pop("user", None)
    tags = event.setdefault("tags", {})
    if isinstance(tags, dict):
        tags.update(context.current())
        tags.setdefault("search_backend", os.getenv("SEARCH_BACKEND", ""))
    # exception values, messages and breadcrumbs can carry the question or a DSN password.
    # Walk the plain values: a serialised event has escaped quotes, newlines and (with the
    # default ensure_ascii) every non-ASCII character, so a Chinese question would not match.
    return _redact_event(event)


def _scrub_breadcrumb(crumb: dict, hint: dict | None = None) -> dict:
    data = crumb.get("data")
    if isinstance(data, dict) and isinstance(data.get("url"), str):   # outgoing http breadcrumbs
        data["url"] = data["url"].split("?", 1)[0]
        data.pop("http.query", None)
    return _redact_fields(crumb, _BREADCRUMB_FIXED)


def init_sentry(dsn: str, transport=None) -> None:
    """sentry_sdk.init with the privacy settings; the tests pass a transport that only collects.

    Integrations are listed, not auto-enabled: sentry-sdk would otherwise turn on one per
    installed package it knows, and OpenAIAgentsIntegration imports a package named agents,
    which here is this repo's agents/ (brain_agent.py builds the Brain Agent at import time:
    LLM and MCP set up during startup, and the app fails to start when either is down).
    """
    import sentry_sdk
    from sentry_sdk.integrations.fastapi import FastApiIntegration
    from sentry_sdk.integrations.logging import LoggingIntegration
    from sentry_sdk.integrations.starlette import StarletteIntegration

    sentry_sdk.init(
        dsn=dsn,
        environment=SENTRY_ENVIRONMENT,
        release=SENTRY_RELEASE,
        send_default_pii=False,
        include_local_variables=False,
        max_request_body_size="never",
        traces_sample_rate=0,
        before_send=scrub,
        before_breadcrumb=_scrub_breadcrumb,
        auto_enabling_integrations=False,
        # WARNING and up as breadcrumbs (context for an error), ERROR and up as events
        integrations=[LoggingIntegration(level=logging.WARNING, event_level=logging.ERROR),
                      StarletteIntegration(), FastApiIntegration()],
        transport=transport,
    )


def setup_sentry() -> bool:
    """Returns True when error reporting is on."""
    if not SENTRY_DSN:
        return False
    init_sentry(SENTRY_DSN)
    logging.getLogger(__name__).info("error reporting on", extra={"sentry_environment": SENTRY_ENVIRONMENT})
    return True
