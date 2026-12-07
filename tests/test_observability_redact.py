"""Redaction with secrets that JSON escapes or that are not ASCII. Standard library only.

    uv run python -m tests.test_observability_redact

A secret must disappear from log lines and error reports whatever characters it holds:
Chinese (json.dumps escapes it as \\uXXXX by default), quotes, backslashes, newlines and tabs
(JSON escapes them), and wherever it sits: the message, an extra field, a traceback, an
exception value or a breadcrumb in an error report. Also in the escaped forms other code
produces before we see the text: repr() (KeyError, %r), json.dumps and URL quoting.
"""
from __future__ import annotations

import io
import json
import logging
from urllib.parse import quote, quote_plus

from tests._runner import run

from observability import context
from observability.logging_setup import JsonFormatter
from observability.sentry_setup import _scrub_breadcrumb, scrub

SECRETS = [
    "我想問統計學的課，學號 111222333",
    'line one\nline two "quoted" \\ backslash\tand tab',
    "PWSECRET-日本語-密碼",
]


def _with_secrets(fn):
    token = context._secrets.set(())
    try:
        context.add_secret(*SECRETS)
        return fn()
    finally:
        context._secrets.reset(token)


def leak_forms(secret: str) -> dict[str, str]:
    """A secret as written and in the escaped forms it takes inside other text."""
    return {
        "raw": secret,
        "repr": repr(secret)[1:-1],
        "json": json.dumps(secret, ensure_ascii=False)[1:-1],
        "json ascii": json.dumps(secret)[1:-1],
        "url": quote(secret),
        "url plus": quote_plus(secret),
    }


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in _strings(k) + _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return []


def _assert_clean(text: str, where: str, parsed=None) -> None:
    """No form of any secret in the serialised text, nor in any string value once parsed."""
    haystacks = [text] + _strings(parsed if parsed is not None else [])
    for secret in SECRETS:
        for form_name, form in leak_forms(secret).items():
            assert not any(form in h for h in haystacks), f"secret in {where} ({form_name})"


def test_log_line_redacts_message_extra_and_traceback():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    log = logging.getLogger("redact.test")
    log.addHandler(handler)
    log.propagate = False

    def emit():
        log.warning("asked: %s", SECRETS[0], extra={"note": SECRETS[1], "nested": {"k": [SECRETS[2]]}})
        try:
            raise RuntimeError("upstream said: " + SECRETS[1] + " / " + SECRETS[2])
        except RuntimeError:
            log.exception("failed")

    try:
        _with_secrets(emit)
    finally:
        log.removeHandler(handler)
    out = stream.getvalue()
    lines = [json.loads(x) for x in out.splitlines()]
    _assert_clean(out, "log lines", lines)
    assert "<redacted>" in lines[0]["msg"] and "<redacted>" in lines[1]["traceback"]


def test_log_line_redacts_repr_and_url_quoted_forms():
    """KeyError's message is the repr of its key (newlines and backslashes escaped); an HTTP
    client error carries the URL with the query percent-encoded."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    log = logging.getLogger("redact.test.forms")
    log.addHandler(handler)
    log.propagate = False

    def emit():
        for secret in SECRETS:
            try:
                raise KeyError(secret)
            except KeyError:
                log.exception("lookup failed")
        log.error("GET http://mcp/search?q=%s&p=%s failed", quote_plus(SECRETS[0]), quote(SECRETS[2]))

    try:
        _with_secrets(emit)
    finally:
        log.removeHandler(handler)
    out = stream.getvalue()
    lines = [json.loads(x) for x in out.splitlines()]
    _assert_clean(out, "log lines", lines)
    assert len(lines) == len(SECRETS) + 1


def test_scrub_redacts_chinese_in_exceptions_messages_and_extra():
    event = {
        "exception": {"values": [{"type": "RuntimeError", "value": "查詢失敗: " + SECRETS[0]},
                                 {"type": "KeyError", "value": repr(SECRETS[1])}]},
        "logentry": {"message": "agent stream failed %s", "params": [SECRETS[2]]},
        "extra": {"note": SECRETS[1]},
        "breadcrumbs": {"values": [{"message": "asked " + SECRETS[0], "data": {"x": SECRETS[2]}}]},
    }
    out = _with_secrets(lambda: scrub(event))
    _assert_clean(json.dumps(out, ensure_ascii=False), "error report (unicode)", out)
    _assert_clean(json.dumps(out), "error report (ascii)")
    assert out["exception"]["values"][0]["type"] == "RuntimeError"


def test_scrub_breadcrumb_redacts_unicode():
    crumb = {"message": "tool said " + SECRETS[0], "data": {"url": "http://x/y?q=" + SECRETS[2]}}
    out = _with_secrets(lambda: _scrub_breadcrumb(crumb))
    _assert_clean(json.dumps(out, ensure_ascii=False), "breadcrumb", out)


def test_short_values_are_not_registered():
    """ASCII under 4 characters, or CJK under 3, is too likely to occur by chance."""
    token = context._secrets.set(())
    try:
        context.add_secret("abc", "a\nb", "微積", "", None)
        assert context._secrets.get() == ()
    finally:
        context._secrets.reset(token)


def test_three_character_cjk_question_is_redacted():
    """A question with Chinese, Japanese or Korean characters is a secret from 3 characters on
    (微積分 is a whole question); plain ASCII still needs 4."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    log = logging.getLogger("redact.test.cjk")
    log.addHandler(handler)
    log.propagate = False
    token = context._secrets.set(())
    try:
        context.add_secret("微積分", "ab統")
        try:
            raise RuntimeError("找不到課程: 微積分 / ab統")
        except RuntimeError:
            log.exception("search failed for %r", "微積分")
    finally:
        context._secrets.reset(token)
        log.removeHandler(handler)
    out = stream.getvalue()
    line = json.loads(out)
    for secret in ("微積分", "ab統"):
        for form_name, form in leak_forms(secret).items():
            assert form not in out and not any(form in v for v in _strings(line)), f"{secret} ({form_name})"
    assert "<redacted>" in line["msg"] and "<redacted>" in line["traceback"]


def test_dsn_passwords_with_at_slash_or_no_user():
    cases = {
        "postgresql://postgres:p@ss/w0rd@db:5432/academic": "postgresql://postgres:***@db:5432/academic",
        "redis://:onlypw@cache:6379/0": "redis://:***@cache:6379/0",
        "http://u:simple@h/x": "http://u:***@h/x",
        "'postgresql://u:pw@db'": "'postgresql://u:***@db'",
        "https://u:pw@host/api?email=a@example.com": "https://u:***@host/api?email=a@example.com",
        # no credentials: a port, then an @ in the path or query, is left alone
        "https://host:8000/api?email=a@example.com": "https://host:8000/api?email=a@example.com",
        "https://host:8000/users/a@b": "https://host:8000/users/a@b",
        "http://host:80#frag@x": "http://host:80#frag@x",
    }
    for raw, want in cases.items():
        got = context.redact(f"connect {raw} failed")
        assert got == f"connect {want} failed", got



def test_fixed_log_fields_are_never_redacted():
    """Only msg, traceback and the extras are redacted. A question that happens to equal a level,
    a logger name or a route must not turn the level of that request's lines into <redacted>
    (filters and alerts by level would miss them)."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    log = logging.getLogger("fixedlog")
    log.addHandler(handler)
    log.propagate = False
    log.setLevel(logging.INFO)
    tokens = (context._secrets.set(()), context.request_id.set("req-fixed-0001"), context.route.set("/api/ask"))
    try:
        context.add_secret("INFO", "ERROR", "fixedlog", "req-fixed-0001", "/api/ask", "GET /x")
        log.info("asked INFO", extra={"method": "GET", "status": 200, "duration_ms": 5,
                                      "question_hash": "abcdef012345", "note": "say ERROR"})
        try:
            raise RuntimeError("upstream ERROR")
        except RuntimeError:
            log.exception("failed GET /x")
    finally:
        for var, token in zip((context._secrets, context.request_id, context.route), tokens):
            var.reset(token)
        log.removeHandler(handler)
    info, error = (json.loads(x) for x in stream.getvalue().splitlines())
    assert (info["level"], error["level"]) == ("INFO", "ERROR")
    assert info["logger"] == error["logger"] == "fixedlog"
    assert info["request_id"] == "req-fixed-0001" and info["route"] == "/api/ask"
    assert info["method"] == "GET" and info["status"] == 200 and info["question_hash"] == "abcdef012345"
    assert error["exc_type"] == "RuntimeError" and info["ts"]
    # the free text is still redacted
    assert info["msg"] == "asked <redacted>" and info["note"] == "say <redacted>"
    assert error["msg"] == "failed <redacted>" and "upstream ERROR" not in error["traceback"]


def test_fixed_event_fields_are_never_redacted():
    """Same for error reports: level, logger, platform, tags, the exception type and breadcrumb
    level/category stay as they are (GlitchTip groups and filters on them)."""
    event = {
        "level": "error", "logger": "app", "platform": "python", "environment": "production",
        "tags": {"request_id": "req-fixed-0002", "route": "/api/ask"},
        "exception": {"values": [{"type": "KeyError", "module": None, "value": "'python error'",
                                  "mechanism": {"type": "logging", "handled": True}}]},
        "logentry": {"message": "agent stream failed: error", "params": []},
        "breadcrumbs": {"values": [{"level": "warning", "category": "app", "type": "log",
                                    "message": "python warning"}]},
    }
    token = context._secrets.set(())
    try:
        context.add_secret("error", "python", "KeyError", "production", "warning", "logging")
        out = scrub(event)
    finally:
        context._secrets.reset(token)
    assert (out["level"], out["logger"], out["platform"], out["environment"]) == ("error", "app", "python", "production")
    exc = out["exception"]["values"][0]
    assert exc["type"] == "KeyError" and exc["mechanism"] == {"type": "logging", "handled": True}
    assert "python" not in exc["value"] and "error" not in exc["value"]
    assert out["logentry"]["message"] == "agent stream failed: <redacted>"
    crumb = out["breadcrumbs"]["values"][0]
    assert (crumb["level"], crumb["category"], crumb["type"]) == ("warning", "app", "log")
    assert crumb["message"] == "<redacted> <redacted>"
    crumb_out = None
    token = context._secrets.set(())
    try:
        context.add_secret("warning", "python")
        crumb_out = _scrub_breadcrumb({"level": "warning", "category": "python", "message": "python said warning"})
    finally:
        context._secrets.reset(token)
    assert crumb_out["level"] == "warning" and crumb_out["category"] == "python"
    assert crumb_out["message"] == "<redacted> said <redacted>"

if __name__ == "__main__":
    run(globals())
