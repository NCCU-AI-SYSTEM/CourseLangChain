"""course_search.planner_gate: the one planner endpoint, its concurrency limit and its busy errors.

    uv run python -m tests.test_cs_planner_gate

The planner is qwen on one shared server, nothing else (2026/12/07). At most PLANNER_MAX_CONCURRENT requests go
to it at once; the others queue up to PLANNER_QUEUE_WAIT seconds. A request that gets no slot, or that
qwen does not answer with JSON in time, raises PlannerBusy / PlannerUnavailable: the student gets a
busy message, never a search on the raw sentence. No endpoint here is real, except one stalled socket.
"""
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time

import course_search.planner_gate as G
from course_search.llm import ChatResult
from tests._runner import raises, run

GOOD = '{"need": "統計", "named_course": null, "named_teacher": null, "unit": [], "prefs": [], "intents": ["search"]}'
MSGS = [{"role": "user", "content": "週三下午的統計"}]


def _ok(content=GOOD):
    return ChatResult(content, [], 0.01, 0, 0, 0)


def _fail(kind):
    return ChatResult("", [], 0.01, 0, 0, 0, error=f"err {kind}", kind=kind)


class FakeChat:
    """chat() stand-in: reply is a ChatResult or a callable returning one; calls are kept."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def __call__(self, model, messages, **kw):
        self.calls.append({"model": model, **kw})
        return self.reply() if callable(self.reply) else self.reply


def _gate(fake, **kw):
    return G.PlannerGate("qwen3.8-flash-next", chat_fn=fake, **({"max_concurrent": 2, "queue_wait": 1.0} | kw))


# ── answers and failures ─────────────────────────────────────────────────────


def test_a_json_reply_is_returned():
    fake = FakeChat(_ok())
    res = _gate(fake).chat(MSGS, fmt={"type": "object"})
    assert res.content == GOOD and fake.calls[0]["model"] == "qwen3.8-flash-next"


def test_model_argument_overrides_the_default_model():
    fake = FakeChat(_ok())
    _gate(fake).chat(MSGS, model="other")
    assert fake.calls[0]["model"] == "other"


def test_qwen_timeout_is_busy():
    with raises(G.PlannerBusy):
        _gate(FakeChat(_fail("timeout"))).chat(MSGS)


def test_errors_and_bad_json_are_unavailable():
    for reply, kind in ((_fail("http_500"), "http_500"), (_fail("connection"), "connection"),
                        (_ok("抱歉，我無法回答"), "bad_json"), (_fail("error"), "error")):
        try:
            _gate(FakeChat(reply)).chat(MSGS)
        except G.PlannerUnavailable as e:
            assert e.kind == kind and e.failure_code == "planner_unavailable", (kind, e.kind)
        else:
            raise AssertionError(f"{kind}: no PlannerUnavailable")


def test_failures_carry_the_code_and_the_student_message():
    busy, down = G.PlannerBusy("queue_full", 15.0), G.PlannerUnavailable("http_500", 0.1)
    assert busy.failure_code == "planner_busy" and down.failure_code == "planner_unavailable"
    assert "忙碌" in busy.user_message and "請稍後再試" in down.user_message
    assert "http_500" in str(down) and "queue_full" in str(busy)    # for the log, not for the student


def test_a_crashing_chat_function_is_unavailable_and_frees_its_slot():
    def boom():
        raise RuntimeError("bug")

    gate = _gate(FakeChat(boom), max_concurrent=1, queue_wait=0.01)
    for _ in range(3):
        with raises(G.PlannerUnavailable):
            gate.chat(MSGS)
    assert gate.status()["in_flight"] == 0


# ── concurrency limit and queue ─────────────────────────────────────────────


def _blocking(gate_event, state=None, lock=None):
    def reply():
        if state is not None:
            with lock:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
        gate_event.wait(5)
        if state is not None:
            with lock:
                state["now"] -= 1
        return _ok()
    return reply


def _wait_for(cond, seconds=2.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_at_most_max_concurrent_requests_reach_qwen():
    release, lock, state = threading.Event(), threading.Lock(), {"now": 0, "peak": 0}
    gate = _gate(FakeChat(_blocking(release, state, lock)), max_concurrent=2, queue_wait=5.0)
    results = []
    threads = [threading.Thread(target=lambda: results.append(gate.chat(MSGS))) for _ in range(4)]
    for t in threads:
        t.start()
    assert _wait_for(lambda: gate.status()["in_flight"] == 2 and gate.status()["waiting"] == 2)
    release.set()
    for t in threads:
        t.join(5)
    assert state["peak"] == 2 and len(results) == 4 and gate.status()["waiting"] == 0


def test_a_queued_request_gets_the_freed_slot():
    release = threading.Event()
    gate = _gate(FakeChat(_blocking(release)), max_concurrent=1, queue_wait=3.0)
    first = threading.Thread(target=gate.chat, args=(MSGS,))
    first.start()
    assert _wait_for(lambda: gate.status()["in_flight"] == 1)
    threading.Timer(0.2, release.set).start()
    t0 = time.monotonic()
    res = gate.chat(MSGS)                                  # queues, then gets the slot
    first.join(5)
    assert res.content == GOOD and 0.1 < time.monotonic() - t0 < 2.5


def test_queue_wait_over_is_busy_without_calling_qwen():
    release = threading.Event()
    fake = FakeChat(_blocking(release))
    gate = _gate(fake, max_concurrent=1, queue_wait=0.1)
    first = threading.Thread(target=gate.chat, args=(MSGS,))
    first.start()
    assert _wait_for(lambda: gate.status()["in_flight"] == 1)
    t0 = time.monotonic()
    try:
        gate.chat(MSGS)
    except G.PlannerBusy as e:
        assert e.kind == "queue_full"
    else:
        raise AssertionError("no PlannerBusy")
    took = time.monotonic() - t0
    release.set()
    first.join(5)
    assert 0.08 < took < 1.0 and len(fake.calls) == 1
    s = gate.status()
    assert s["last_failure"]["code"] == "planner_busy" and s["last_failure"]["kind"] == "queue_full"
    assert s["last_failure"]["at"] and s["waiting"] == 0


def _in_turn(fn, event):
    """Run fn in a copied context whose answer-over event is `event`, like a tool thread of one answer."""
    import contextvars

    from observability import context

    ctx = contextvars.copy_context()
    ctx.run(context.answer_over.set, event)
    return ctx.run(fn)


def test_a_queued_request_of_a_stopped_answer_is_never_sent():
    """LOW-1 (p16): the student pressed stop or L2 timed out while the request queued. The tool thread
    keeps waiting (cancelling the task does not stop it); when it gets the slot it must not call the planner."""
    release, over = threading.Event(), threading.Event()
    fake = FakeChat(_blocking(release))
    gate = _gate(fake, max_concurrent=1, queue_wait=5.0)
    first = threading.Thread(target=gate.chat, args=(MSGS,))
    first.start()
    assert _wait_for(lambda: gate.status()["in_flight"] == 1)
    out = {}

    def queued():
        try:
            gate.chat(MSGS)
        except G.PlannerFailure as e:
            out["exc"] = e

    second = threading.Thread(target=lambda: _in_turn(queued, over))
    second.start()
    assert _wait_for(lambda: gate.status()["waiting"] == 1)
    t0 = time.monotonic()
    over.set()                                             # the answer ended
    second.join(2)
    left = time.monotonic() - t0
    release.set()
    first.join(5)
    assert isinstance(out.get("exc"), G.PlannerCancelled) and left < 1.0, (out, left)
    assert len(fake.calls) == 1 and gate.status()["waiting"] == 0 and gate.status()["in_flight"] == 0
    assert gate.status()["last_failure"] is None           # not a planner failure


def test_a_slot_freed_after_the_answer_ended_is_not_used():
    release, over = threading.Event(), threading.Event()
    fake = FakeChat(_blocking(release))
    gate = _gate(fake, max_concurrent=1, queue_wait=5.0)
    first = threading.Thread(target=gate.chat, args=(MSGS,))
    first.start()
    assert _wait_for(lambda: gate.status()["in_flight"] == 1)
    over.set()
    release.set()                                          # the slot frees at the same time
    with raises(G.PlannerCancelled):
        _in_turn(lambda: gate.chat(MSGS), over)
    first.join(5)
    assert len(fake.calls) == 1 and gate.status()["in_flight"] == 0


def test_a_full_queue_is_busy_at_once():
    """LOW-5 (p16): each queued request holds an executor thread; past PLANNER_MAX_QUEUE it does not queue."""
    release = threading.Event()
    fake = FakeChat(_blocking(release))
    gate = _gate(fake, max_concurrent=1, queue_wait=5.0, max_queue=1)
    threads = [threading.Thread(target=gate.chat, args=(MSGS,)) for _ in range(2)]
    for t in threads:
        t.start()
        time.sleep(0.05)
    assert _wait_for(lambda: gate.status()["in_flight"] == 1 and gate.status()["waiting"] == 1)
    t0 = time.monotonic()
    try:
        gate.chat(MSGS)
    except G.PlannerBusy as e:
        assert e.kind == "queue_limit"
    else:
        raise AssertionError("no PlannerBusy")
    took = time.monotonic() - t0
    release.set()
    for t in threads:
        t.join(5)
    assert took < 0.1 and gate.status()["max_queue"] == 1 and len(fake.calls) == 2


def test_server_overload_codes_are_busy():
    """LOW-3 (p16): 429 and 503 mean the server is loaded, like a timeout."""
    for kind in ("http_429", "http_503"):
        with raises(G.PlannerBusy):
            _gate(FakeChat(_fail(kind))).chat(MSGS)
    with raises(G.PlannerUnavailable):
        _gate(FakeChat(_fail("http_500"))).chat(MSGS)


def test_a_crashing_client_logs_only_the_exception_type():
    """LOW-2 (p16): an exception message can hold the URL or the question; only the class goes to the log."""
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    log = logging.getLogger("course_search.planner_gate")
    log.addHandler(handler)

    def boom():
        raise RuntimeError("http://secret-lab-host:18080 週三下午的統計")

    try:
        with raises(G.PlannerUnavailable):
            _gate(FakeChat(boom)).chat(MSGS)
    finally:
        log.removeHandler(handler)
    text = " ".join(r.getMessage() + str(r.exc_info) + str(getattr(r, "exc_text", "")) for r in records)
    assert "RuntimeError" in text and "secret-lab-host" not in text and "統計" not in text, text
    assert all(r.exc_info is None for r in records)


# ── the real client: timeout, connection retry, extra body ──────────────────


def test_a_stalled_qwen_is_busy_after_the_timeout_without_a_retry():
    """The TCP handshake completes and no reply comes (every llama.cpp slot stuck)."""
    import course_search.llm as L
    import paths

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    orig = (paths.PLANNER_BASE_URL, paths.PLANNER_TIMEOUT)
    paths.PLANNER_BASE_URL, paths.PLANNER_TIMEOUT = f"http://127.0.0.1:{srv.getsockname()[1]}/v1", 0.5
    t0 = time.monotonic()
    try:
        with raises(G.PlannerBusy):
            G.PlannerGate("qwen", chat_fn=L.chat, max_concurrent=2, queue_wait=1.0).chat(MSGS)
    finally:
        paths.PLANNER_BASE_URL, paths.PLANNER_TIMEOUT = orig
        srv.close()
    assert time.monotonic() - t0 < 1.5                     # one attempt of 0.5 s, not two


# ── health and logs: no host, no question ───────────────────────────────────


def test_status_has_model_counts_and_last_failure_but_no_host():
    import paths

    orig = paths.PLANNER_BASE_URL
    paths.PLANNER_BASE_URL = "http://secret-lab-host.example.edu:18080/v1"
    try:
        gate = _gate(FakeChat(_fail("connection")))
        before = gate.status()
        with raises(G.PlannerUnavailable):
            gate.chat(MSGS)
        after = gate.status()
    finally:
        paths.PLANNER_BASE_URL = orig
    assert before == {"model": "qwen3.8-flash-next", "max_concurrent": 2, "in_flight": 0, "waiting": 0,
                      "max_queue": 20, "queue_wait": 1.0, "last_failure": None}, before
    assert after["last_failure"]["code"] == "planner_unavailable" and after["last_failure"]["kind"] == "connection"
    assert "secret-lab-host" not in json.dumps(after)


def test_failure_log_has_code_kind_and_time_but_not_the_question():
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    log = logging.getLogger("course_search.planner_gate")
    log.addHandler(handler)
    try:
        with raises(G.PlannerBusy):
            _gate(FakeChat(_fail("timeout"))).chat(MSGS)
    finally:
        log.removeHandler(handler)
    lines = [r.getMessage() for r in records if r.levelno == logging.WARNING]
    assert len(lines) == 1 and "planner_busy" in lines[0] and "timeout" in lines[0], lines
    assert "統計" not in lines[0]


def test_health_endpoint_reports_the_planner():
    from fastapi.testclient import TestClient

    import app as app_module
    import tools.retrieve as R

    class Engine:
        runtime = type("RT", (), {"device": "cpu", "as_dict": lambda self: {"device": "cpu"}})()
        bundle = type("B", (), {"catalog": [], "meta": {"semester": "115-1"}})()

    orig_engine, orig_gate = R._engine, G._gate
    R._engine, G._gate = Engine(), _gate(FakeChat(_ok()))
    try:
        body = TestClient(app_module.app).get("/api/health").json()
    finally:
        R._engine, G._gate = orig_engine, orig_gate
    assert body["planner"]["model"] == "qwen3.8-flash-next" and body["planner"]["in_flight"] == 0, body


# ── plan_open goes through the gate ─────────────────────────────────────────


def test_plan_open_returns_the_plan_or_raises():
    from course_search.planner_open import plan_open

    orig = G._gate
    try:
        G._gate = _gate(FakeChat(_ok()))
        plan, res = plan_open("週三下午的統計", "qwen3.8-flash-next", set())
        assert plan.need == "統計" and not res.error
        G._gate = _gate(FakeChat(_fail("timeout")))
        with raises(G.PlannerBusy):
            plan_open("統計", "q", set())
    finally:
        G._gate = orig


# ── settings ────────────────────────────────────────────────────────────────


def _read(code: str, **env):
    base = {k: v for k, v in os.environ.items() if not k.startswith("PLANNER")}
    return subprocess.run([sys.executable, "-c", code], env=base | env, capture_output=True, text=True)


_SETTINGS = ("import json, paths as P; print(json.dumps([P.PLANNER_MODEL, P.PLANNER_BASE_URL, P.PLANNER_API_KEY, "
             "P.PLANNER_EXTRA, P.PLANNER_TIMEOUT, P.PLANNER_MAX_CONCURRENT, P.PLANNER_QUEUE_WAIT, P.PLANNER_MAX_QUEUE]))")


def test_planner_settings_defaults_and_values():
    out = _read(_SETTINGS, OPENAI_BASE_URL="http://agent.local/v1", OPENAI_API_KEY="sk-agent")
    assert out.returncode == 0, out.stderr[-400:]
    assert json.loads(out.stdout) == ["gemma4:e4b", "http://agent.local/v1", "sk-agent", {"reasoning_effort": "none"},
                                      15.0, 2, 15.0, 20]
    out = _read(_SETTINGS, OPENAI_API_KEY="", PLANNER_MODEL="qwen3.8-flash-next", PLANNER_BASE_URL="http://lab:18080/v1",
                PLANNER_EXTRA='{"chat_template_kwargs": {"enable_thinking": false}}', PLANNER_TIMEOUT="8",
                PLANNER_MAX_CONCURRENT="3", PLANNER_QUEUE_WAIT="0", PLANNER_MAX_QUEUE="0")
    assert out.returncode == 0, out.stderr[-400:]
    assert json.loads(out.stdout) == ["qwen3.8-flash-next", "http://lab:18080/v1", "",
                                      {"chat_template_kwargs": {"enable_thinking": False}}, 8.0, 3, 0.0, 0]


def test_empty_planner_settings_mean_the_default():
    """Compose passes ${X:-}: a variable missing from .env arrives as an empty string."""
    names = ("PLANNER_MODEL", "PLANNER_BASE_URL", "PLANNER_API_KEY", "PLANNER_EXTRA", "PLANNER_TIMEOUT",
             "PLANNER_MAX_CONCURRENT", "PLANNER_QUEUE_WAIT", "PLANNER_MAX_QUEUE")
    out = _read(_SETTINGS, OPENAI_BASE_URL="http://agent.local/v1", OPENAI_API_KEY="sk-agent", **{n: "" for n in names})
    assert out.returncode == 0, out.stderr[-400:]
    assert json.loads(out.stdout) == ["gemma4:e4b", "http://agent.local/v1", "sk-agent", {"reasoning_effort": "none"},
                                      15.0, 2, 15.0, 20]


def test_the_agent_key_only_goes_to_the_agent_endpoint():
    """An empty PLANNER_API_KEY borrows OPENAI_API_KEY only when the planner uses the agent's endpoint.
    On another host (qwen on its own server) it stays empty: the Brain Agent's key, maybe a cloud API key,
    must not be sent as a Bearer token to a different machine (p1C, 2026/12/07)."""
    code = "import paths as P; print(repr(P.PLANNER_API_KEY))"
    same = _read(code, OPENAI_BASE_URL="http://agent.local/v1", OPENAI_API_KEY="sk-agent")
    other = _read(code, OPENAI_BASE_URL="http://agent.local/v1", OPENAI_API_KEY="sk-agent",
                  PLANNER_BASE_URL="http://lab:18080/v1", PLANNER_API_KEY="")
    own = _read(code, OPENAI_API_KEY="sk-agent", PLANNER_BASE_URL="http://lab:18080/v1", PLANNER_API_KEY="sk-lab")
    explicit_same = _read(code, OPENAI_BASE_URL="http://agent.local/v1", OPENAI_API_KEY="sk-agent",
                          PLANNER_BASE_URL="http://agent.local/v1/")
    assert [r.stdout.strip() for r in (same, other, own, explicit_same)] == \
        ["'sk-agent'", "''", "'sk-lab'", "'sk-agent'"], [r.stdout + r.stderr[-200:] for r in (same, other, own)]


def test_bad_planner_settings_refuse_to_start():
    for name, bad in (("PLANNER_MAX_CONCURRENT", "0"), ("PLANNER_MAX_CONCURRENT", "1.5"),
                      ("PLANNER_QUEUE_WAIT", "-1"), ("PLANNER_TIMEOUT", "0"), ("PLANNER_MAX_QUEUE", "-1"),
                      ("PLANNER_EXTRA", "[1]"), ("PLANNER_EXTRA", "{not json")):
        r = _read("import paths", **{name: bad})
        assert r.returncode != 0 and name in r.stderr, (name, bad, r.stderr[-300:])


if __name__ == "__main__":
    run(globals())
