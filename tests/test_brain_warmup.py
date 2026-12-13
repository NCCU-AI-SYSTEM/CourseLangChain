"""開頁預熱:模型不在就在背景載入,每個 session 一次,全域同時一個、載入 60 秒內不重複,不重設已載入模型的閒置計時。

跑:`uv run python -m tests.test_brain_warmup`(在 CourseLangChain/ 下)
不需要 LLM:/api/ps 與載入都換成假的,或用 httpx 的 MockTransport。
"""
from __future__ import annotations

import asyncio
import json

import httpx
from fastapi.testclient import TestClient

from tests._runner import run
from utils import brain_warmup as W
from utils import ollama_state as ollama


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _warmup(state: str, loads: list, clock=None, hold: asyncio.Event | None = None):
    async def check(*a):
        return state

    async def load(base, model, key):
        loads.append((base, model, key))
        if hold is not None:
            await hold.wait()
        return "loaded"

    return W.Warmup("http://brain:1/v1", "gemma4:31b", "k", clock=clock or _Clock(), check=check, load=load)


def test_cold_model_is_loaded_once_per_session():
    async def go():
        loads: list = []
        w = _warmup(ollama.COLD, loads)
        assert w.request("s1") == W.ACCEPTED
        await w.task
        assert w.request("s1") == W.ALREADY
        return loads

    assert asyncio.run(go()) == [("http://brain:1/v1", "gemma4:31b", "k")]


def test_loaded_or_unknown_model_is_not_touched():
    """A loaded model gets no request, so its idle timer is not reset."""
    for state in (ollama.LOADED, ollama.UNKNOWN):
        async def go():
            loads: list = []
            w = _warmup(state, loads)
            w.request("s1")
            return await w.task, loads

        result, loads = asyncio.run(go())
        assert loads == [] and result in ("not_needed", "unknown")


def test_one_at_a_time_and_cooldowns():
    async def go():
        loads: list = []
        clock, hold = _Clock(), asyncio.Event()
        w = _warmup(ollama.COLD, loads, clock, hold)
        assert w.request("a") == W.ACCEPTED
        await asyncio.sleep(0)
        assert w.request("b") == W.BUSY            # the first one is still loading
        hold.set()
        await w.task
        clock.t += 5
        assert w.request("b") == W.THROTTLED       # checks at most once per 10 s
        clock.t += 6
        assert w.request("b") == W.ACCEPTED        # busy and throttled did not use b up
        assert await w.task == "load_throttled"    # still cold, but a load went out 11 s ago
        clock.t += 50
        assert w.request("c") == W.ACCEPTED
        assert await w.task == "loaded"
        return loads

    assert len(asyncio.run(go())) == 2


def test_a_check_that_found_the_model_loaded_does_not_block_a_later_load():
    """A opens the page while the model is loaded; it unloads; B opens 20 s later and gets a load."""
    async def go():
        loads: list = []
        clock, states = _Clock(), [ollama.LOADED, ollama.COLD]

        async def check(*a):
            return states.pop(0)

        async def load(*a):
            loads.append(a)
            return "loaded"

        w = W.Warmup("http://brain:1/v1", "m", None, clock=clock, check=check, load=load)
        w.request("a")
        assert await w.task == "not_needed"
        clock.t += 20
        assert w.request("b") == W.ACCEPTED
        assert await w.task == "loaded"
        return loads

    assert len(asyncio.run(go())) == 1


def test_remembered_sessions_are_bounded():
    async def go():
        clock = _Clock()
        w = _warmup(ollama.LOADED, [], clock)
        W._SESSIONS_MAX, old = 3, W._SESSIONS_MAX
        try:
            for i in range(5):
                assert w.request(f"s{i}") == W.ACCEPTED
                await w.task
                clock.t += W.CHECK_COOLDOWN_SEC
        finally:
            W._SESSIONS_MAX = old
        return list(w.sessions)

    assert asyncio.run(go()) == ["s2", "s3", "s4"]

def test_load_request_is_tiny_and_keeps_the_server_idle_timer():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"done": True})

    real = httpx.AsyncClient
    httpx.AsyncClient = lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    try:
        assert asyncio.run(W._load("http://brain:1/v1", "gemma4:31b", "k")) == "loaded"
        assert asyncio.run(W._load("http://proxy/v1beta/openai", "m", None)) == "skipped"
    finally:
        httpx.AsyncClient = real
    assert seen["url"] == "http://brain:1/api/generate" and seen["auth"] == "Bearer k"
    body = seen["body"]
    assert body["prompt"] == "" and body["options"] == {"num_predict": 1} and body["stream"] is False
    assert "keep_alive" not in body


def test_load_failure_never_raises():
    def boom(request):
        raise httpx.ConnectError("refused")

    real = httpx.AsyncClient
    httpx.AsyncClient = lambda **kw: real(transport=httpx.MockTransport(boom), **kw)
    try:
        assert asyncio.run(W._load("http://brain:1/v1", "m", None)) == "failed"
    finally:
        httpx.AsyncClient = real


def test_real_warmup_keeps_running_after_the_response():
    """In a lasting event loop (as under uvicorn) the background load still runs after the route returned."""
    import app as app_module

    loads: list = []

    async def check(*a):
        return ollama.COLD

    async def load(*a):
        await asyncio.sleep(0.05)
        loads.append(a)
        return "loaded"

    async def go():
        answer = await app_module.warmup({"session_id": "s-live"})
        assert answer == {"status": "accepted"} and loads == []     # answered before the load
        return await W.WARMUP.task

    real = W.WARMUP
    W.WARMUP = W.Warmup("http://brain:1/v1", "m", None, check=check, load=load)
    try:
        assert asyncio.run(go()) == "loaded"
    finally:
        W.WARMUP = real
    assert len(loads) == 1

def test_a_failing_warmup_is_still_a_202():
    import app as app_module

    real = W.WARMUP
    W.WARMUP = type("Broken", (), {"request": lambda self, sid: 1 / 0})()
    try:
        r = TestClient(app_module.app, raise_server_exceptions=False).post("/api/warmup", json={"session_id": "s"})
    finally:
        W.WARMUP = real
    assert r.status_code == 202 and r.json() == {"status": "error"}


def test_endpoint_answers_at_once_and_validates():
    import app as app_module

    calls = []
    real = W.WARMUP
    W.WARMUP = type("Fake", (), {"request": lambda self, sid: calls.append(sid) or W.ACCEPTED})()
    try:
        client = TestClient(app_module.app, raise_server_exceptions=False)
        r = client.post("/api/warmup", json={"session_id": "s-1"})
        assert r.status_code == 202 and r.json() == {"status": "accepted"}
        assert client.post("/api/warmup", json={}).status_code == 400
        assert client.post("/api/warmup", json={"session_id": {"x": 1}}).status_code == 400
        assert client.post("/api/warmup", json={"session_id": "x" * 200}).status_code == 400
        assert client.get("/api/warmup").status_code == 405
    finally:
        W.WARMUP = real
    assert calls == ["s-1"]


if __name__ == "__main__":
    run(globals())
