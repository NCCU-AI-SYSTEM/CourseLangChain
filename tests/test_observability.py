"""Logging and error reporting: JSON lines, request id, SSE errors, and what must never be logged.

    uv run python -m tests.test_observability

Goes through the real app with a fake Brain Agent (TestClient without `with`, so no lifespan
and no database). The privacy checks send known strings as the question, the session id,
the Moodle password and the transcript, then assert none of them is in any log line or in
an error report after scrubbing.
"""
from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import threading

from tests._runner import run

import observability
from observability import context
from observability.agent_callback import AgentTelemetry, error_kind
from observability.logging_setup import JsonFormatter
from observability.sentry_setup import scrub

observability.setup()

SECRET_Q = "QSECRET-我的學號是123456789"
SECRET_SESSION = "SESSIONSECRET-0f3c"
SECRET_PASSWORD = "PWSECRET-hunter2"  # gitleaks:allow (fake value the privacy tests look for)
SECRET_TRANSCRIPT = "TRANSCRIPTSECRET-微積分A+"


class Capture:
    """Collects formatted JSON lines from the root logger while active."""

    def __init__(self) -> None:
        self.stream = io.StringIO()
        self.handler = logging.StreamHandler(self.stream)
        self.handler.setFormatter(JsonFormatter())

    def __enter__(self):
        logging.getLogger().addHandler(self.handler)
        return self

    def __exit__(self, *exc):
        logging.getLogger().removeHandler(self.handler)

    @property
    def text(self) -> str:
        return self.stream.getvalue()

    def records(self) -> list[dict]:
        return [json.loads(line) for line in self.text.splitlines() if line.strip()]


class FakeAgent:
    """Stands in for CourseLangGraph: yields one status event and an answer, or raises."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    async def astream(self, question, thread_id=None):
        logging.getLogger("fake.agent").info("agent working")
        yield {"type": "status", "text": "正在查詢課程…"}
        if self.fail:
            raise RuntimeError("db at postgresql://user:dbpass@nccu-postgres/academic refused " + SECRET_Q)
        yield "答案"

    def invoke(self, question, thread_id=None):
        if self.fail:
            raise RuntimeError("internal detail " + SECRET_Q)
        return "答案"


def _client(agent):
    from fastapi.testclient import TestClient

    import app as app_module
    app_module._agent = agent
    return TestClient(app_module.app, raise_server_exceptions=False)


def _events(body: str) -> list[dict]:
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: ")]


# ── formatter and setup ──

def test_json_lines_carry_the_request_context():
    with Capture() as cap:
        logging.getLogger("t").info("outside")
        token = context.request_id.set("req-12345678")
        try:
            logging.getLogger("t").warning("inside", extra={"duration_ms": 12})
        finally:
            context.request_id.reset(token)
    outside, inside = cap.records()
    assert "request_id" not in outside
    assert inside["request_id"] == "req-12345678" and inside["duration_ms"] == 12
    assert inside["level"] == "WARNING" and inside["ts"]


def test_exceptions_get_type_and_traceback():
    with Capture() as cap:
        try:
            raise ValueError("boom")
        except ValueError:
            logging.getLogger("t").exception("failed")
    rec = cap.records()[0]
    assert rec["exc_type"] == "ValueError" and "Traceback" in rec["traceback"]


def test_setup_replaces_uvicorn_access_log():
    root = logging.getLogger()
    assert any(isinstance(h.formatter, JsonFormatter) for h in root.handlers)
    assert logging.getLogger("uvicorn.access").disabled
    assert logging.getLogger("httpx").level == logging.WARNING


def test_sentry_not_loaded_without_dsn():
    env = {k: v for k, v in os.environ.items() if k != "SENTRY_DSN"}
    code = "import observability, sys; observability.setup(); print('sentry_sdk' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "False", out.stdout


# ── request id ──

def test_request_id_is_accepted_echoed_and_replaced_when_invalid():
    client = _client(FakeAgent())
    r = client.get("/api/health", headers={"X-Request-ID": "abcdef0123456789"})
    assert r.headers["x-request-id"] == "abcdef0123456789"
    r = client.get("/api/health", headers={"X-Request-ID": "bad id\nwith newline"})
    assert r.headers["x-request-id"] != "bad id\nwith newline"
    assert context.valid_request_id(r.headers["x-request-id"])


def test_access_line_has_route_not_query():
    client = _client(FakeAgent())
    with Capture() as cap:
        client.get("/api/schedule", params={"session_id": SECRET_SESSION})
    access = [r for r in cap.records() if r["logger"] == "access"]
    assert access and access[-1]["route"] == "/api/schedule" and access[-1]["status"] == 200
    assert SECRET_SESSION not in cap.text
    assert access[-1]["session_hash"] == context.hash_text(SECRET_SESSION)


# ── SSE ──

def test_stream_starts_with_meta_event():
    client = _client(FakeAgent())
    r = client.get("/api/ask", params={"question": "你好", "session_id": "s1"})
    events = _events(r.text)
    assert events[0]["type"] == "meta" and events[0]["request_id"] == r.headers["x-request-id"]
    assert events[-1] == {"data": "SPECIAL_END_TOKEN"}


def test_stream_error_is_logged_and_not_leaked():
    client = _client(FakeAgent(fail=True))
    with Capture() as cap:
        r = client.get("/api/ask", params={"question": SECRET_Q, "session_id": SECRET_SESSION})
    rid = r.headers["x-request-id"]
    events = _events(r.text)
    # what the browser gets when the agent fails mid-stream: meta, the progress event that was
    # already sent, one generic error (class name and request id only), then the end marker
    assert [e.get("type") or ("error" if "error" in e else e.get("data")) for e in events] == \
        ["meta", "status", "error", "SPECIAL_END_TOKEN"], events
    err = events[2]
    assert err["error"] == "RuntimeError" and err["request_id"] == rid
    assert err["data"].startswith("抱歉,系統發生錯誤") and set(err) == {"data", "error", "request_id"}
    for leaked in ("dbpass", "postgresql://", SECRET_Q, "refused"):
        assert leaked not in r.text, f"{leaked!r} reached the browser"
    failed = [x for x in cap.records() if x["msg"] == "agent stream failed"]
    assert failed and failed[0]["request_id"] == rid and "Traceback" in failed[0]["traceback"]
    assert failed[0]["question_hash"] == context.hash_text(SECRET_Q)
    # the log keeps the traceback, with the question and the DSN password redacted
    assert "<redacted>" in failed[0]["traceback"] and "postgres:***@" not in SECRET_Q
    for leaked in (SECRET_Q, "dbpass", SECRET_SESSION):
        assert leaked not in cap.text, f"{leaked!r} appeared in the log"
    agent_line = [x for x in cap.records() if x["logger"] == "fake.agent"]
    assert agent_line and agent_line[0]["request_id"] == rid, "request id not carried into the agent task"


def test_non_stream_error_is_logged_and_not_leaked():
    client = _client(FakeAgent(fail=True))
    with Capture() as cap:
        r = client.get("/api/ask", params={"question": "q", "stream": "false"})
    assert "internal detail" not in r.text
    assert any(x["msg"] == "agent invoke failed" for x in cap.records())


def test_unhandled_route_error_returns_request_id_only():
    import app as app_module

    @app_module.app.get("/api/_boom_for_test")
    async def _boom():
        raise RuntimeError("secret internals " + SECRET_PASSWORD)

    client = _client(FakeAgent())
    with Capture() as cap:
        r = client.get("/api/_boom_for_test")
    assert r.status_code == 500 and r.json()["request_id"] == r.headers["x-request-id"]
    assert SECRET_PASSWORD not in r.text
    logged = [x for x in cap.records() if x["msg"] == "unhandled error"]
    assert logged and logged[0].get("exc_type") == "RuntimeError"
    assert logged[0]["request_id"] == r.headers["x-request-id"], "the error line lost the request id"
    access = [x for x in cap.records() if x["logger"] == "access"]
    assert access[-1]["status"] == 500


# ── privacy ──

def test_no_secret_reaches_the_logs():
    client = _client(FakeAgent(fail=True))
    with Capture() as cap:
        client.get("/api/ask", params={"question": SECRET_Q, "session_id": SECRET_SESSION})
        client.post("/api/moodle", json={"session_id": SECRET_SESSION, "username": "111222333",
                                         "password": SECRET_PASSWORD})
        client.post("/api/profile", json={"session_id": SECRET_SESSION,
                                          "record": {"garbage": SECRET_TRANSCRIPT}})
    for secret in (SECRET_Q, SECRET_SESSION, SECRET_PASSWORD, SECRET_TRANSCRIPT, "111222333", "dbpass"):
        assert secret not in cap.text, f"{secret!r} appeared in the logs"


def test_scrub_removes_request_data_and_user():
    event = {
        "request": {"url": f"http://x/api/ask?question={SECRET_Q}", "query_string": f"question={SECRET_Q}",
                    "data": {"password": SECRET_PASSWORD}, "cookies": {"a": "b"},
                    "headers": {"Authorization": "Bearer t", "Cookie": "c", "User-Agent": "ua"}},
        "user": {"id": SECRET_SESSION},
    }
    token = context.request_id.set("req-abcdefgh")
    try:
        out = json.dumps(scrub(event), ensure_ascii=False)
    finally:
        context.request_id.reset(token)
    for secret in (SECRET_Q, SECRET_PASSWORD, SECRET_SESSION, "Bearer t"):
        assert secret not in out, secret
    assert '"request_id": "req-abcdefgh"' in out and '"User-Agent": "ua"' in out


def test_redact_secrets_and_dsn_passwords():
    token = context._secrets.set(())
    try:
        context.add_secret(SECRET_Q, "abc")      # too short: not registered (would mangle text)
        text = f"failed for {SECRET_Q} at postgresql://postgres:s3cr3t@db:5432/academic abc"
        out = context.redact(text)
    finally:
        context._secrets.reset(token)
    assert SECRET_Q not in out and "s3cr3t" not in out
    assert "postgresql://postgres:***@db:5432/academic" in out and out.endswith(" abc")


# ── agent telemetry ──

def test_tool_errors_are_logged_by_name_only():
    from uuid import uuid4

    t = AgentTelemetry()
    run_id = uuid4()
    with Capture() as cap:
        t.on_tool_start({"name": "moodle_grades"}, SECRET_Q, run_id=run_id)
        t.on_tool_end("ERROR: 登入失敗 " + SECRET_TRANSCRIPT, run_id=run_id)
    rec = [x for x in cap.records() if x["logger"] == "agent"][-1]
    assert rec["tool"] == "moodle_grades" and rec["tool_error"] is True and rec["level"] == "WARNING"
    assert SECRET_TRANSCRIPT not in cap.text and SECRET_Q not in cap.text
    assert t.summary()["tool_errors"] == 1


def test_llm_error_kinds():
    class APITimeoutError(Exception):
        pass

    class HTTPErr(Exception):
        status_code = 503

    assert error_kind(APITimeoutError()) == "timeout"
    assert error_kind(ConnectionError()) == "connect"
    assert error_kind(HTTPErr()) == "http_503"


def test_harness_thread_keeps_the_request_id():
    from harness.agent_wrapper import SafeAgentExecutor

    seen = {}

    class Graph:
        def invoke(self, payload, config=None):
            seen["rid"] = context.request_id.get()
            seen["thread"] = threading.current_thread().name
            return {"messages": []}

    token = context.request_id.set("req-thread-01")
    try:
        SafeAgentExecutor(Graph()).run("q")
    finally:
        context.request_id.reset(token)
    assert seen["rid"] == "req-thread-01" and seen["thread"] != threading.current_thread().name



# ── review round 2: special characters, Sentry end to end, later requests, early failures ──

SPECIAL_Q = '統計學\n第二行 "引號" \\ 反斜線\t定位'


def _leak_forms(secret: str) -> dict[str, str]:
    """A secret as written and in the escaped forms it takes inside other text."""
    from urllib.parse import quote, quote_plus

    return {"raw": secret, "repr": repr(secret)[1:-1], "json": json.dumps(secret, ensure_ascii=False)[1:-1],
            "json ascii": json.dumps(secret)[1:-1], "url": quote(secret), "url plus": quote_plus(secret)}


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in _strings(k) + _strings(v)]
    if isinstance(value, (list, tuple)):
        return [s for v in value for s in _strings(v)]
    return []


def _assert_no_leak(secrets, where: str, text: str, parsed) -> None:
    """No form of any secret in the serialised text, nor in any string value once parsed."""
    haystacks = [text] + _strings(parsed)
    for secret in secrets:
        for name, form in _leak_forms(secret).items():
            assert not any(form in h for h in haystacks), f"{secret!r} ({name}) reached {where}"


class FailingAgentWith(FakeAgent):
    """Fails with a message that quotes the given strings, like an upstream error would.
    exc=KeyError gives the repr form (KeyError's message is the repr of its key)."""

    def __init__(self, *quoted: str, exc: type[Exception] = RuntimeError) -> None:
        super().__init__(fail=True)
        self.quoted = quoted
        self.exc = exc

    async def astream(self, question, thread_id=None):
        yield {"type": "status", "text": "正在查詢課程…"}
        raise self.exc("upstream echoed: " + " | ".join(self.quoted))


def test_special_characters_never_reach_the_log():
    for exc in (RuntimeError, KeyError):
        client = _client(FailingAgentWith(SPECIAL_Q, exc=exc))
        with Capture() as cap:
            client.get("/api/ask", params={"question": SPECIAL_Q, "session_id": SECRET_SESSION})
        _assert_no_leak((SPECIAL_Q, SECRET_SESSION), f"the log ({exc.__name__})", cap.text, cap.records())
        assert any("<redacted>" in x.get("traceback", "") for x in cap.records())


def test_three_character_chinese_question_never_reaches_the_log():
    client = _client(FailingAgentWith("微積分"))
    with Capture() as cap:
        client.get("/api/ask", params={"question": "微積分"})
    _assert_no_leak(("微積分",), "the log", cap.text, cap.records())
    assert any("<redacted>" in x.get("traceback", "") for x in cap.records())

def test_moodle_credentials_are_redacted_in_later_requests():
    from tools import session_moodle

    user, pw = "112233445", 'Moodle"Pw\\密碼\nx'
    session_moodle.set_credentials(SECRET_SESSION, user, pw)
    try:
        for exc in (RuntimeError, KeyError):
            client = _client(FailingAgentWith(user, pw, exc=exc))
            with Capture() as cap:
                client.get("/api/ask", params={"question": "列出我的課", "session_id": SECRET_SESSION})
            _assert_no_leak((user, pw), f"the log ({exc.__name__})", cap.text, cap.records())
    finally:
        session_moodle.clear_credentials(SECRET_SESSION)


def test_failure_before_the_agent_starts_is_answered_in_the_stream():
    import app as app_module

    client = _client(FakeAgent())
    original = app_module.get_agent

    def broken():
        raise RuntimeError("cannot build the agent " + SECRET_Q)

    app_module.get_agent = broken
    try:
        with Capture() as cap:
            r = client.get("/api/ask", params={"question": SECRET_Q})
    finally:
        app_module.get_agent = original
    events = _events(r.text)
    assert [e.get("type") or ("error" if "error" in e else e.get("data")) for e in events] == \
        ["meta", "error", "SPECIAL_END_TOKEN"], events
    failed = [x for x in cap.records() if x["msg"] == "agent stream failed"]
    assert failed and failed[0]["request_id"] == r.headers["x-request-id"]
    assert SECRET_Q not in cap.text and SECRET_Q not in r.text


def test_mcp_worker_thread_keeps_the_request_context():
    from tools.mcp_tools import _run_sync

    async def coro():
        return context.request_id.get(), context.redact("x " + SECRET_PASSWORD)

    token = context.request_id.set("req-mcp-0001")
    secrets = context._secrets.set(())
    try:
        context.add_secret(SECRET_PASSWORD)
        rid, cleaned = _run_sync(coro())
    finally:
        context._secrets.reset(secrets)
        context.request_id.reset(token)
    assert rid == "req-mcp-0001" and SECRET_PASSWORD not in cleaned


def test_text_to_sql_logs_only_the_reply_length():
    from tools.text_to_sql import _invoke_logged

    class LLM:
        def invoke(self, prompt):
            class R:
                content = "WHERE name LIKE '%" + SECRET_Q + "%'"
            return R()

    with Capture() as cap:
        _invoke_logged(LLM(), "prompt", "test")
    assert SECRET_Q not in cap.text and "WHERE" not in cap.text


def test_sentry_init_does_not_import_the_app_agents():
    """sentry-sdk auto-enables integrations for installed packages. OpenAIAgentsIntegration
    imports a package named agents, which here is this repo's agents/ (brain_agent.py builds
    the Brain Agent at import time). Error reporting must not build the agent, nor need any
    OPENAI_* setting: run in a clean interpreter without them."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OPENAI_", "SENTRY_"))}
    code = (
        "import sys\n"
        "from sentry_sdk.transport import Transport\n"
        "class Drop(Transport):\n"
        "    def capture_envelope(self, envelope): pass\n"
        "from observability.sentry_setup import init_sentry\n"
        "init_sentry('http://public@glitchtip.invalid/1', transport=Drop)\n"
        "import sentry_sdk\n"
        "names = sorted(i for i in sentry_sdk.get_client().integrations)\n"
        "print('agents' in sys.modules, 'agents.brain_agent' in sys.modules, ','.join(names))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    imported_agents, imported_brain, names = out.stdout.strip().splitlines()[-1].split(" ")
    assert imported_agents == "False" and imported_brain == "False", out.stdout
    enabled = set(names.split(","))
    assert {"logging", "starlette", "fastapi"} <= enabled, enabled
    assert not enabled & {"openai_agents", "openai", "langchain", "langgraph"}, enabled

def test_sentry_events_end_to_end():
    """Real sentry_sdk with a transport that only collects: what GlitchTip would receive.

    Four requests, failing in three different places, with secrets in Chinese and with a
    newline, quotes, a backslash and a tab: the agent echoing the question (RuntimeError) and
    its repr (KeyError) plus a DSN password; the agent echoing the Moodle credentials stored at
    login; and get_agent failing before the agent starts. Checked both as parsed events and as
    the serialised envelope that would go over the wire.
    """
    import sentry_sdk
    from sentry_sdk.transport import Transport

    import app as app_module
    from observability.sentry_setup import init_sentry
    from tools import session_moodle

    events: list[dict] = []
    wire: list[str] = []

    class Collect(Transport):
        def capture_envelope(self, envelope):
            wire.append(envelope.serialize().decode("utf-8"))
            for item in envelope.items:
                if item.type == "event" and isinstance(item.payload.json, dict):
                    events.append(item.payload.json)

        def flush(self, timeout, callback=None):
            return None

    user, pw = "112233445", 'Moodle"Pw\\密碼\nx'
    original_get_agent = app_module.get_agent

    def broken():
        raise RuntimeError("cannot build the agent for " + SPECIAL_Q)

    init_sentry("http://public@glitchtip.invalid/1", transport=Collect)
    session_moodle.set_credentials(SECRET_SESSION, user, pw)
    rids = []
    try:
        for exc in (RuntimeError, KeyError):
            client = _client(FailingAgentWith(SPECIAL_Q, "postgresql://u:dbpass@db/x", exc=exc))
            rids.append(client.get("/api/ask", params={"question": SPECIAL_Q, "session_id": SECRET_SESSION})
                        .headers["x-request-id"])
        client = _client(FailingAgentWith(user, pw))
        rids.append(client.get("/api/ask", params={"question": "列出我的課程", "session_id": SECRET_SESSION})
                    .headers["x-request-id"])
        app_module.get_agent = broken
        rids.append(client.get("/api/ask", params={"question": SPECIAL_Q, "session_id": SECRET_SESSION})
                    .headers["x-request-id"])
        sentry_sdk.flush()
    finally:
        app_module.get_agent = original_get_agent
        session_moodle.clear_credentials(SECRET_SESSION)
        # switch reporting off again; no auto-enabled integrations here either (see the test above)
        sentry_sdk.init(dsn=None, auto_enabling_integrations=False)
    errors = [e for e in events if e.get("level") == "error" or e.get("exception")]
    assert errors, "no error event reached the transport"
    _assert_no_leak((SPECIAL_Q, SECRET_SESSION, "dbpass", user, pw), "GlitchTip", "\n".join(wire), events)
    tagged = {(e.get("tags") or {}).get("request_id") for e in errors}
    assert set(rids) <= tagged, f"request_id tag missing: {set(rids) - tagged}"
    for e in errors:
        req = e.get("request") or {}
        assert "query_string" not in req and "data" not in req and "cookies" not in req
        assert "?" not in str(req.get("url", "")) and "user" not in e


if __name__ == "__main__":
    run(globals())
