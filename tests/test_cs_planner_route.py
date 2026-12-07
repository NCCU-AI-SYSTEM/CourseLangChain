"""course_search.planner_route: the primary planner endpoint with a fallback endpoint behind it.

    uv run python -m tests.test_cs_planner_route

The primary (qwen on <cslab>) answers when it can; a timeout, an HTTP error, a refused connection or
a reply without a JSON object sends the same request to the fallback (e4b on nccu-ollama). Several
failures in a row cool the primary down, and at most PLANNER_MAX_CONCURRENT requests go to it at once.
No endpoint here is real: the fakes stand in for chat(), except one stalled socket.
"""
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time

import course_search.planner_route as PR
from course_search.cooldown import Cooldown
from course_search.llm import ChatResult
from tests._runner import run

GOOD = '{"need": "統計", "named_course": null, "named_teacher": null, "unit": [], "prefs": [], "intents": ["search"]}'
MSGS = [{"role": "user", "content": "週三下午的統計"}]


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _ep(name, **kw):
    base = dict(model=f"{name}-model", base_url=f"http://{name}.invalid/v1", api_key="", extra={}, timeout=8.0)
    return PR.Endpoint(name=name, **(base | kw))


class FakeChat:
    """chat() stand-in. behaviour[name] is a reply string, an error kind, or a callable; calls are kept."""

    def __init__(self, **behaviour):
        self.behaviour, self.calls = behaviour, []
        self._lock = threading.Lock()

    def __call__(self, model, messages, *, fmt=None, timeout=None, base_url=None, api_key=None, extra=None, **_):
        name = base_url.split("//")[1].split(".")[0]
        with self._lock:
            self.calls.append({"name": name, "model": model, "timeout": timeout, "extra": extra})
        b = self.behaviour[name]
        if callable(b):
            return b()
        if b.startswith("kind:"):
            kind = b[5:]
            return ChatResult("", [], 0.01, 0, 0, 0, error=f"err {kind}", kind=kind)
        return ChatResult(b, [], 0.01, 0, 0, 0)

    def names(self):
        return [c["name"] for c in self.calls]


def _router(fake, fallback=True, after=3, seconds=60, clock=None, **kw):
    cd = Cooldown(after, seconds, clock=clock or Clock(), name="planner primary")
    return PR.PlannerRouter(_ep("primary"), _ep("fallback", timeout=20.0) if fallback else None,
                            cooldown=cd, chat_fn=fake, **kw)


# ── the primary answers ──────────────────────────────────────────────────────


def test_primary_answers_and_fallback_is_not_called():
    fake = FakeChat(primary=GOOD, fallback=GOOD)
    r = _router(fake).chat(MSGS, fmt={"type": "object"})
    assert r.route == "primary" and r.reason == "ok" and r.result.content == GOOD
    assert fake.names() == ["primary"]
    assert fake.calls[0]["timeout"] == 8.0 and fake.calls[0]["model"] == "primary-model"


def test_model_argument_overrides_the_primary_model_only():
    fake = FakeChat(primary="kind:timeout", fallback=GOOD)
    _router(fake).chat(MSGS, model="qwen3.8-flash-next")
    assert [c["model"] for c in fake.calls] == ["qwen3.8-flash-next", "fallback-model"]


# ── failures send the request to the fallback ───────────────────────────────


def test_timeout_falls_back_with_the_fallback_timeout():
    fake = FakeChat(primary="kind:timeout", fallback=GOOD)
    r = _router(fake).chat(MSGS)
    assert r.route == "fallback" and r.reason == "timeout" and r.result.content == GOOD and not r.result.error
    assert fake.names() == ["primary", "fallback"] and fake.calls[1]["timeout"] == 20.0


def test_http_error_falls_back():
    fake = FakeChat(primary="kind:http_500", fallback=GOOD)
    r = _router(fake).chat(MSGS)
    assert (r.route, r.reason) == ("fallback", "http_500")


def test_reply_without_json_falls_back():
    fake = FakeChat(primary="抱歉，我無法回答", fallback=GOOD)
    r = _router(fake).chat(MSGS)
    assert (r.route, r.reason) == ("fallback", "bad_json") and r.result.content == GOOD


def test_both_failing_is_one_failed_result_naming_both_reasons():
    fake = FakeChat(primary="kind:timeout", fallback="not json")
    r = _router(fake).chat(MSGS)
    assert r.route == "failed" and r.reason == "timeout"
    assert r.result.error == "primary timeout; fallback bad_json", r.result.error


def test_without_a_fallback_the_primary_failure_is_returned():
    fake = FakeChat(primary="kind:connection")
    r = _router(fake, fallback=False).chat(MSGS)
    assert r.route == "failed" and r.reason == "connection" and r.result.error == "err connection"
    assert fake.names() == ["primary"]


def test_a_crashing_chat_function_counts_as_a_failure_not_an_exception():
    def boom():
        raise RuntimeError("bug")

    fake = FakeChat(primary=boom, fallback=GOOD)
    r = _router(fake).chat(MSGS)
    assert (r.route, r.reason) == ("fallback", "error")


# ── the endpoints' own settings ─────────────────────────────────────────────


def test_each_endpoint_sends_its_own_extra_body():
    import urllib.request

    import course_search.llm as L

    bodies = {}

    class Resp:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return self.data

    def fake_urlopen(req, timeout):
        body = json.loads(req.data)
        bodies[req.full_url.split("//")[1].split(".")[0]] = body
        if "primary" in req.full_url:
            raise TimeoutError("timed out")
        return Resp(json.dumps({"choices": [{"message": {"content": GOOD}}]}).encode())

    qwen = {"chat_template_kwargs": {"enable_thinking": False}}
    router = PR.PlannerRouter(_ep("primary", extra=qwen), _ep("fallback", extra={"reasoning_effort": "none"}),
                              cooldown=Cooldown(3, 60, name="planner primary"), chat_fn=L.chat)
    orig = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        r = router.chat(MSGS, fmt={"type": "object"})
    finally:
        urllib.request.urlopen = orig
    assert r.route == "fallback" and r.reason == "timeout", (r.route, r.reason, r.result.error)
    assert bodies["primary"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in bodies["primary"]
    assert bodies["fallback"]["reasoning_effort"] == "none" and "chat_template_kwargs" not in bodies["fallback"]


def test_a_stalled_primary_gives_up_after_its_own_timeout():
    """The TCP handshake completes and no reply comes (a hung llama.cpp slot): the primary's
    timeout, not the fallback's, bounds the wait."""
    import course_search.llm as L

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    primary = PR.Endpoint("primary", "qwen", f"http://127.0.0.1:{srv.getsockname()[1]}/v1", "", {}, 0.5)
    fallback_calls = []

    def chat_fn(model, messages, **kw):
        if model == "e4b":
            fallback_calls.append(kw["timeout"])
            return ChatResult(GOOD, [], 0.01, 0, 0, 0)
        return L.chat(model, messages, **kw)

    router = PR.PlannerRouter(primary, PR.Endpoint("fallback", "e4b", "http://fb.invalid/v1", "", {}, 20.0),
                              cooldown=Cooldown(3, 60, name="planner primary"), chat_fn=chat_fn)
    t0 = time.monotonic()
    try:
        r = router.chat(MSGS)
    finally:
        srv.close()
    assert time.monotonic() - t0 < 2.5
    assert (r.route, r.reason) == ("fallback", "timeout") and fallback_calls == [20.0], (r.reason, r.result.error)


# ── cooldown ────────────────────────────────────────────────────────────────


def test_failures_in_a_row_cool_the_primary_down():
    clock = Clock()
    fake = FakeChat(primary="kind:timeout", fallback=GOOD)
    router = _router(fake, after=2, seconds=60, clock=clock)
    router.chat(MSGS)
    router.chat(MSGS)                                       # second failure starts the cooldown
    assert fake.names().count("primary") == 2
    r = router.chat(MSGS)
    assert (r.route, r.reason) == ("fallback", "cooldown") and fake.names().count("primary") == 2
    assert router.status()["route"] == "fallback" and router.status()["primary"]["in_cooldown"] is True

    clock.t += 61                                           # over: one request probes the primary
    fake.behaviour["primary"] = GOOD
    r = router.chat(MSGS)
    assert r.route == "primary" and fake.names().count("primary") == 3
    assert router.status()["route"] == "primary" and router.status()["primary"]["failures"] == 0


def test_a_success_resets_the_failure_count():
    fake = FakeChat(primary="kind:timeout", fallback=GOOD)
    router = _router(fake, after=2)
    router.chat(MSGS)
    fake.behaviour["primary"] = GOOD
    router.chat(MSGS)
    fake.behaviour["primary"] = "kind:timeout"
    router.chat(MSGS)
    assert router.status()["primary"]["in_cooldown"] is False


def test_bad_json_counts_toward_the_cooldown():
    """A proxy answering 200 with an HTML page is as broken as one that times out."""
    fake = FakeChat(primary="<html>502</html>", fallback=GOOD)
    router = _router(fake, after=2)
    router.chat(MSGS)
    router.chat(MSGS)
    assert router.chat(MSGS).reason == "cooldown"


def test_cooldown_without_a_fallback_still_tries_the_primary():
    """Nothing else can answer, so skipping the primary would only turn a slow answer into none."""
    fake = FakeChat(primary="kind:timeout")
    router = _router(fake, fallback=False, after=1)
    router.chat(MSGS)
    router.chat(MSGS)
    assert fake.names() == ["primary", "primary"]


def test_cooldown_start_is_one_warning_and_skips_are_not_warnings():
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    log = logging.getLogger("course_search.planner_route")
    log.addHandler(handler)
    log.setLevel(logging.DEBUG)
    try:
        router = _router(FakeChat(primary="kind:timeout", fallback=GOOD), after=2)
        for _ in range(5):
            router.chat(MSGS)
    finally:
        log.removeHandler(handler)
    warned = [r.getMessage() for r in records if r.levelno == logging.WARNING]
    assert len(warned) == 2 and "cooldown started" in warned[1], warned


# ── concurrency limit ───────────────────────────────────────────────────────


def test_at_most_max_concurrent_requests_reach_the_primary():
    gate, lock = threading.Event(), threading.Lock()
    state = {"now": 0, "peak": 0}

    def slow():
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        gate.wait(5)
        with lock:
            state["now"] -= 1
        return ChatResult(GOOD, [], 0.5, 0, 0, 0)

    fake = FakeChat(primary=slow, fallback=GOOD)
    router = _router(fake, max_concurrent=2, queue_wait=0.05)
    results = []
    threads = [threading.Thread(target=lambda: results.append(router.chat(MSGS))) for _ in range(2)]
    for t in threads:
        t.start()
    for _ in range(100):                                    # both holding a primary slot
        if state["now"] == 2:
            break
        time.sleep(0.01)
    assert router.status()["in_flight"] == 2
    third = router.chat(MSGS)                               # waits 0.05 s, then the fallback
    gate.set()
    for t in threads:
        t.join(5)
    assert (third.route, third.reason) == ("fallback", "busy")
    assert state["peak"] == 2 and [r.route for r in results] == ["primary", "primary"]
    assert router.status()["in_flight"] == 0


def test_busy_is_not_a_failure():
    """A full primary is load, not a broken endpoint: it must not cool the primary down."""
    gate = threading.Event()
    fake = FakeChat(primary=lambda: (gate.wait(5), ChatResult(GOOD, [], 0, 0, 0, 0))[1], fallback=GOOD)
    router = _router(fake, max_concurrent=1, queue_wait=0.01, after=1)
    t = threading.Thread(target=router.chat, args=(MSGS,))
    t.start()
    time.sleep(0.05)
    assert router.chat(MSGS).reason == "busy"
    gate.set()
    t.join(5)
    assert router.status()["primary"]["failures"] == 0


def test_a_slot_freed_within_the_queue_wait_is_used():
    gate = threading.Event()

    def slow():
        gate.wait(5)
        return ChatResult(GOOD, [], 0.2, 0, 0, 0)

    fake = FakeChat(primary=slow, fallback=GOOD)
    router = _router(fake, max_concurrent=1, queue_wait=2.0)
    t = threading.Thread(target=router.chat, args=(MSGS,))
    t.start()
    time.sleep(0.05)
    threading.Timer(0.1, gate.set).start()
    r = router.chat(MSGS)
    t.join(5)
    assert r.route == "primary", r.reason


def test_the_slot_is_released_when_the_primary_raises():
    def boom():
        raise RuntimeError("bug")

    fake = FakeChat(primary=boom, fallback=GOOD)
    router = _router(fake, max_concurrent=1, queue_wait=0.01, after=99)
    for _ in range(3):
        assert router.chat(MSGS).reason == "error"
    assert router.status()["in_flight"] == 0


# ── status, logs and tags carry no host name and no question ────────────────


def test_status_names_the_route_and_no_host():
    router = PR.PlannerRouter(
        PR.Endpoint("primary", "qwen3.8-flash-next", "http://secret-lab-host.example.edu:18080/v1", "sk-1", {}, 8.0),
        PR.Endpoint("fallback", "gemma4:e4b", "http://nccu-ollama:11434/v1", "", {}, 20.0),
        cooldown=Cooldown(3, 60, name="planner primary"),
        chat_fn=lambda model, messages, **kw: (ChatResult("", [], 0, 0, 0, 0, error="x", kind="timeout")
                                               if model.startswith("qwen") else ChatResult(GOOD, [], 0, 0, 0, 0)))
    router.chat(MSGS)
    s = router.status()
    text = json.dumps(s)
    assert "secret-lab-host" not in text and "nccu-ollama" not in text and "sk-1" not in text, text
    assert s["route"] == "primary" and s["primary_model"] == "qwen3.8-flash-next"
    assert s["fallback_model"] == "gemma4:e4b" and s["max_concurrent"] == 2
    assert s["served"] == {"primary": 0, "fallback": 1, "failed": 0}
    assert s["last_fallback_reason"] == "timeout" and s["last_fallback_at"]


def test_health_fallback_carries_the_planner_state():
    """/api/health's fallback block (tools.retrieve.fallback_status) says which planner endpoint the next
    request tries and whether the primary cools down; still no host name."""
    import tools.retrieve as R

    router = PR.PlannerRouter(
        PR.Endpoint("primary", "qwen3.8-flash-next", "http://secret-lab-host.example.edu:18080/v1", "", {}, 8.0),
        PR.Endpoint("fallback", "gemma4:e4b", "http://nccu-ollama:11434/v1", "", {}, 20.0),
        cooldown=Cooldown(1, 60, clock=Clock(), name="planner primary"),
        chat_fn=lambda model, messages, **kw: ChatResult("", [], 0, 0, 0, 0, error="x", kind="timeout"))
    orig = PR._router
    PR._router = router
    try:
        before = R.fallback_status()["planner"]
        router.chat(MSGS)
        after = R.fallback_status()
    finally:
        PR._router = orig
    assert before["route"] == "primary" and before["primary"]["in_cooldown"] is False
    assert after["planner"]["route"] == "fallback" and after["planner"]["primary"]["in_cooldown"] is True
    assert "secret-lab-host" not in json.dumps(after) and "nccu-ollama" not in json.dumps(after)


def test_route_log_has_route_reason_and_time_but_not_the_question():
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    log = logging.getLogger("course_search.planner_route")
    log.addHandler(handler)
    log.setLevel(logging.DEBUG)
    try:
        _router(FakeChat(primary="kind:timeout", fallback=GOOD)).chat(MSGS)
    finally:
        log.removeHandler(handler)
    lines = [r.getMessage() for r in records]
    assert any("route=fallback" in m and "reason=timeout" in m and "s" in m for m in lines), lines
    assert not any("統計" in m for m in lines), lines


def test_route_goes_into_the_log_context_and_error_tags():
    from observability import context

    def one():
        _router(FakeChat(primary="kind:http_503", fallback=GOOD)).chat(MSGS)
        return context.current()

    from contextvars import Context

    fields, after = Context().run(lambda: (one(), context.current()))
    assert fields.get("planner_route") == "fallback" and fields.get("planner_reason") == "http_503", fields
    assert "planner_route" not in Context().run(context.current)   # a new request starts without it


# ── plan_open goes through the router ───────────────────────────────────────


def test_plan_open_uses_the_router_and_the_fallback_reply_becomes_the_plan():
    from course_search.planner_open import plan_open

    fake = FakeChat(primary="kind:timeout", fallback=GOOD)
    orig = PR._router
    PR._router = _router(fake)
    try:
        plan, res = plan_open("週三下午的統計", "qwen3.8-flash-next", set())
    finally:
        PR._router = orig
    assert plan.ok and plan.need == "統計" and not res.error
    assert [c["model"] for c in fake.calls] == ["qwen3.8-flash-next", "fallback-model"]


def test_plan_open_with_both_failing_is_a_planner_failure():
    from course_search.planner_open import plan_open

    orig = PR._router
    PR._router = _router(FakeChat(primary="kind:timeout", fallback="kind:connection"))
    try:
        plan, res = plan_open("統計", "q", set())
    finally:
        PR._router = orig
    assert not plan.ok and res.error == "primary timeout; fallback connection"


# ── settings from the environment ───────────────────────────────────────────


def _read(code: str, **env):
    base = {k: v for k, v in os.environ.items() if not k.startswith("PLANNER_")}
    return subprocess.run([sys.executable, "-c", code], env=base | env, capture_output=True, text=True)


def test_router_settings_from_env():
    code = ("import json, course_search.planner_route as PR; r = PR.get_router(); "
            "print(json.dumps([r.primary.model, r.primary.timeout, r.primary.extra, "
            "r.fallback and [r.fallback.model, r.fallback.timeout, r.fallback.extra], "
            "r.max_concurrent, r.queue_wait, r.cooldown.after, r.cooldown.seconds]))")
    out = _read(code)
    assert out.returncode == 0, out.stderr[-400:]
    # no fallback configured: one endpoint, as before
    assert json.loads(out.stdout) == ["gemma4:e4b", 20.0, {"reasoning_effort": "none"}, None, 2, 1.0, 3, 60.0]
    out = _read(code, PLANNER_MODEL="qwen3.8-flash-next", PLANNER_TIMEOUT="8",
                PLANNER_EXTRA='{"chat_template_kwargs": {"enable_thinking": false}}',
                PLANNER_FALLBACK_MODEL="gemma4:e4b", PLANNER_FALLBACK_BASE_URL="http://nccu-ollama:11434/v1",
                PLANNER_MAX_CONCURRENT="3", PLANNER_QUEUE_WAIT="0", PLANNER_COOLDOWN_AFTER="2",
                PLANNER_COOLDOWN="0")
    assert out.returncode == 0, out.stderr[-400:]
    assert json.loads(out.stdout) == ["qwen3.8-flash-next", 8.0, {"chat_template_kwargs": {"enable_thinking": False}},
                                      ["gemma4:e4b", 20.0, {"reasoning_effort": "none"}], 3, 0.0, 2, 0.0]


def test_empty_router_settings_mean_the_default():
    """-all's compose passes ${X:-}: a variable missing from .env arrives as an empty string."""
    code = ("import json, paths as P; print(json.dumps([P.PLANNER_FALLBACK_MODEL, P.PLANNER_FALLBACK_BASE_URL, "
            "P.PLANNER_FALLBACK_API_KEY, P.PLANNER_FALLBACK_EXTRA, P.PLANNER_FALLBACK_TIMEOUT, "
            "P.PLANNER_MAX_CONCURRENT, P.PLANNER_QUEUE_WAIT, P.PLANNER_COOLDOWN_AFTER, P.PLANNER_COOLDOWN, "
            "P.PLANNER_EXTRA, P.PLANNER_TIMEOUT]))")
    names = ("PLANNER_FALLBACK_MODEL", "PLANNER_FALLBACK_BASE_URL", "PLANNER_FALLBACK_API_KEY", "PLANNER_FALLBACK_EXTRA",
             "PLANNER_FALLBACK_TIMEOUT", "PLANNER_MAX_CONCURRENT", "PLANNER_QUEUE_WAIT", "PLANNER_COOLDOWN_AFTER",
             "PLANNER_COOLDOWN", "PLANNER_EXTRA", "PLANNER_TIMEOUT")
    out = _read(code, OPENAI_BASE_URL="http://agent.local/v1", OPENAI_API_KEY="sk-agent", **{n: "" for n in names})
    assert out.returncode == 0, out.stderr[-400:]
    assert json.loads(out.stdout) == ["", "http://agent.local/v1", "sk-agent", {"reasoning_effort": "none"}, 20.0,
                                      2, 1.0, 3, 60.0, {"reasoning_effort": "none"}, 20.0]


def test_bad_router_settings_refuse_to_start():
    for name, bad in (("PLANNER_MAX_CONCURRENT", "0"), ("PLANNER_MAX_CONCURRENT", "1.5"),
                      ("PLANNER_QUEUE_WAIT", "-1"), ("PLANNER_FALLBACK_TIMEOUT", "0"),
                      ("PLANNER_COOLDOWN_AFTER", "0"), ("PLANNER_FALLBACK_EXTRA", "[1]"),
                      ("PLANNER_EXTRA", "{not json")):
        r = _read("import paths", **{name: bad})
        assert r.returncode != 0 and name in r.stderr, (name, bad, r.stderr[-300:])


if __name__ == "__main__":
    run(globals())
