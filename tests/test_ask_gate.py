"""/api/ask 的 Brain 名額與排隊(utils/ask_gate.py、app.generate_streaming)。

名額在任何結束方式都要還:答完、排隊中斷線、執行中斷線、逾時(L2 的 AgentFailure)、例外、排隊滿。
最後一組測試起真的 uvicorn,用 httpx 關掉連線,確認斷線當下就還名額。

    uv run python -m tests.test_ask_gate
"""
from __future__ import annotations

import asyncio
import json
import socket
import threading
import time

import httpx

from harness import AgentFailure
from tests._runner import raises, run
from utils import ask_gate
from utils.ask_gate import AskGate, QueueFull, round_eta


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


# ── AskGate ──────────────────────────────────────────────────────────────────

def test_free_slot_runs_at_once_and_the_rest_queue_in_order():
    gate = AskGate(1, 5)
    a, b, c = gate.join(), gate.join(), gate.join()
    assert not a.waiting and b.waiting and c.waiting
    assert (a.ahead(), b.ahead(), c.ahead()) == (0, 0, 1)
    assert (a.people_ahead(), b.people_ahead(), c.people_ahead()) == (0, 1, 2)
    a.finish(ok=True)
    assert not b.waiting and b.changed.is_set()
    assert c.waiting and c.ahead() == 0 and c.changed.is_set()
    assert gate.status()["running"] == 1 and gate.status()["waiting"] == 1


def test_queue_full_is_refused():
    gate = AskGate(1, 2)
    gate.join(), gate.join(), gate.join()
    with raises(QueueFull):
        gate.join()
    assert gate.status()["rejected"] == 1
    assert gate.status()["waiting"] == 2


def test_zero_queue_refuses_when_busy():
    gate = AskGate(1, 0)
    gate.join()
    with raises(QueueFull):
        gate.join()


def test_leaving_the_queue_moves_the_others_up():
    gate = AskGate(1, 5)
    a, b, c, d = (gate.join() for _ in range(4))
    c.changed.clear(), d.changed.clear()
    b.finish()
    assert (c.ahead(), d.ahead()) == (0, 1)
    assert c.changed.is_set() and d.changed.is_set()
    assert not a.waiting and gate.status()["running"] == 1


def test_finish_twice_frees_one_slot_only():
    gate = AskGate(1, 5)
    a, b, c = gate.join(), gate.join(), gate.join()
    a.finish()
    a.finish()
    assert not b.waiting and c.waiting, "a second finish must not hand out another slot"
    assert gate.status()["running"] == 1


def test_two_slots():
    gate = AskGate(2, 5)
    a, b, c = gate.join(), gate.join(), gate.join()
    assert not a.waiting and not b.waiting and c.waiting
    b.finish()
    assert not c.waiting and gate.status()["running"] == 2


def test_no_estimate_without_finished_answers():
    gate = AskGate(1, 5)
    gate.join()
    b = gate.join()
    assert b.eta_sec() is None
    assert gate.status()["average_sec"] is None


def test_estimate_from_the_moving_average():
    clock = _Clock()
    gate = AskGate(1, 5, clock=clock)
    for sec in (30, 50):               # two finished answers: average 40 s
        t = gate.join()
        clock.now += sec
        t.finish(ok=True)
    a = gate.join()
    b, c = gate.join(), gate.join()
    clock.now += 10                    # a has run 10 s of its 40
    assert b.eta_sec() == 30
    assert c.eta_sec() == 70
    clock.now += 60                    # a is over the average: at least MIN_REMAINING_SEC left
    assert b.eta_sec() == 5
    a.finish()                         # not ok: does not count
    assert gate.average_sec() == 40


def test_only_normal_endings_count_for_the_average():
    clock = _Clock()
    gate = AskGate(1, 5, clock=clock)
    t = gate.join()
    clock.now += 600
    t.finish(ok=False)                 # a timeout
    assert gate.average_sec() is None
    t = gate.join()
    clock.now += 20
    t.finish(ok=True)
    assert gate.average_sec() == 20


def test_the_average_keeps_the_last_answers_only():
    clock = _Clock()
    gate = AskGate(1, 5, clock=clock)
    for sec in (100, 10, 10, 10, 10, 10):
        t = gate.join()
        clock.now += sec
        t.finish(ok=True)
    assert gate.average_sec() == 10


def test_round_eta():
    assert [round_eta(x) for x in (0.2, 3.1, 9.0, 10.2, 31, 65)] == [1, 4, 9, 15, 35, 65]


# ── app.generate_streaming ───────────────────────────────────────────────────

class _Agent:
    """Stands in for CourseLangGraph. mode: ok, block (until released), fail (L2 failure), raise."""

    def __init__(self, mode: str = "ok"):
        self.mode = mode
        self.release = asyncio.Event()
        self.started = 0
        self.cancelled = 0

    async def astream(self, question, thread_id=None):
        self.started += 1
        yield {"type": "progress", "stage": "thinking", "text": "正在理解你的問題"}
        if self.mode == "block":
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled += 1
                raise
        if self.mode == "fail":
            yield AgentFailure("抱歉,這題想太久了。", "timeout")
            return
        if self.mode == "raise":
            raise RuntimeError("boom")
        yield "答案"


def _payloads(events: list[str]) -> list[dict]:
    return [json.loads(e[6:]) for e in events if e.startswith("data: ")]


def _with(agent, gate: AskGate):
    import app as app_module

    saved = app_module._agent, ask_gate._gate
    app_module._agent, ask_gate._gate = agent, gate
    return app_module, saved


def _restore(app_module, saved):
    app_module._agent, ask_gate._gate = saved


async def _collect(gen, until=None) -> list[str]:
    out = []
    async for e in gen:
        out.append(e)
        if until and until(e):
            break
    return out


def _arun(fn, agent, gate):
    app_module, saved = _with(agent, gate)
    try:
        return asyncio.run(fn(app_module))
    finally:
        _restore(app_module, saved)


def test_a_free_slot_sends_no_queue_event_and_is_returned():
    gate = AskGate(1, 5)

    async def go(app):
        return _payloads(await _collect(app.generate_streaming("q", "s1")))

    events = _arun(go, _Agent(), gate)
    assert not [p for p in events if p.get("type") == "queue"]
    assert events[-1] == {"data": "SPECIAL_END_TOKEN"}
    assert gate.status()["running"] == 0 and gate.average_sec() is not None


def test_second_request_queues_then_runs():
    gate = AskGate(1, 5)
    agent = _Agent("block")

    async def go(app):
        first = app.generate_streaming("q1", "s1")
        await _collect(first, until=lambda e: '"progress"' in e)     # first holds the slot
        second = app.generate_streaming("q2", "s2")
        got = await _collect(second, until=lambda e: '"queue"' in e)
        assert _payloads(got)[-1] == {"type": "queue", "ahead": 1}, got     # the running one
        agent.mode = "ok"
        agent.release.set()
        await _collect(first)
        rest = _payloads(await _collect(second))
        assert rest[0] == {"type": "queue", "ahead": 0, "started": True}, rest
        assert rest[-1] == {"data": "SPECIAL_END_TOKEN"}

    _arun(go, agent, gate)
    assert gate.status()["running"] == 0 and gate.status()["waiting"] == 0


def test_closing_while_queued_leaves_the_queue():
    gate = AskGate(1, 5)
    agent = _Agent("block")

    async def go(app):
        first = app.generate_streaming("q1", "s1")
        await _collect(first, until=lambda e: '"progress"' in e)
        second = app.generate_streaming("q2", "s2")
        third = app.generate_streaming("q3", "s3")
        await _collect(second, until=lambda e: '"queue"' in e)
        got = _payloads(await _collect(third, until=lambda e: '"queue"' in e))
        assert got[-1]["ahead"] == 2
        await second.aclose()                       # the tab closed
        assert gate.status()["waiting"] == 1
        moved = _payloads(await _collect(third, until=lambda e: '"queue"' in e))
        assert moved[-1]["ahead"] == 1, moved       # sent again once the place changed
        await third.aclose()
        await first.aclose()

    _arun(go, agent, gate)
    assert gate.status()["running"] == 0 and gate.status()["waiting"] == 0
    assert agent.started == 1, "a request that left the queue must never reach the agent"


def test_cancelling_while_queued_leaves_the_queue():
    """Starlette cancels the response task on disconnect: the CancelledError lands in the wait."""
    gate = AskGate(1, 5)
    agent = _Agent("block")

    async def go(app):
        first = app.generate_streaming("q1", "s1")
        await _collect(first, until=lambda e: '"progress"' in e)
        second = app.generate_streaming("q2", "s2")
        task = asyncio.create_task(_collect(second))
        await asyncio.sleep(0.05)
        assert gate.status()["waiting"] == 1
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert gate.status()["waiting"] == 0
        await first.aclose()

    _arun(go, agent, gate)
    assert gate.status()["running"] == 0


def test_closing_while_running_returns_the_slot_and_stops_the_agent():
    gate = AskGate(1, 5)
    agent = _Agent("block")

    async def go(app):
        first = app.generate_streaming("q1", "s1")
        await _collect(first, until=lambda e: '"progress"' in e)
        second = app.generate_streaming("q2", "s2")
        await _collect(second, until=lambda e: '"queue"' in e)
        await first.aclose()                        # stop button on the running answer
        await asyncio.sleep(0)
        assert gate.status()["running"] == 1 and gate.status()["waiting"] == 0, gate.status()
        nxt = _payloads(await _collect(second, until=lambda e: '"progress"' in e))
        assert {"type": "queue", "ahead": 0, "started": True} in nxt
        await second.aclose()

    _arun(go, agent, gate)
    assert gate.status()["running"] == 0
    assert agent.cancelled == 2
    assert gate.average_sec() is None, "stopped answers do not count for the estimate"


def test_cancelling_while_running_returns_the_slot():
    gate = AskGate(1, 5)
    agent = _Agent("block")

    async def go(app):
        task = asyncio.create_task(_collect(app.generate_streaming("q1", "s1")))
        await asyncio.sleep(0.05)
        assert gate.status()["running"] == 1
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    _arun(go, agent, gate)
    assert gate.status()["running"] == 0 and agent.cancelled == 1


def test_timeout_returns_the_slot():
    gate = AskGate(1, 5)

    async def go(app):
        return _payloads(await _collect(app.generate_streaming("q", "s1")))

    events = _arun(go, _Agent("fail"), gate)
    assert any(p.get("error") == "timeout" for p in events)
    assert events[-1] == {"data": "SPECIAL_END_TOKEN"}
    assert gate.status()["running"] == 0 and gate.average_sec() is None


def test_exception_returns_the_slot():
    gate = AskGate(1, 5)

    async def go(app):
        return _payloads(await _collect(app.generate_streaming("q", "s1")))

    events = _arun(go, _Agent("raise"), gate)
    assert any(p.get("error") == "RuntimeError" for p in events)
    assert gate.status()["running"] == 0


def test_agent_build_failure_returns_the_slot():
    import app as app_module

    gate = AskGate(1, 5)
    saved = ask_gate._gate, app_module.get_agent
    ask_gate._gate = gate

    def broken():
        raise RuntimeError("cannot build")

    app_module.get_agent = broken
    try:
        events = _payloads(asyncio.run(_collect(app_module.generate_streaming("q", "s1"))))
    finally:
        ask_gate._gate, app_module.get_agent = saved
    assert any(p.get("error") for p in events)
    assert gate.status()["running"] == 0


def test_full_queue_answers_busy():
    gate = AskGate(1, 0)
    agent = _Agent("block")

    async def go(app):
        first = app.generate_streaming("q1", "s1")
        await _collect(first, until=lambda e: '"progress"' in e)
        busy = _payloads(await _collect(app.generate_streaming("q2", "s2")))
        await first.aclose()
        return busy

    busy = _arun(go, agent, gate)
    assert busy[1]["error"] == "ask_busy" and "稍後再試" in busy[1]["data"], busy
    assert busy[-1] == {"data": "SPECIAL_END_TOKEN"}
    assert agent.started == 1
    assert gate.status()["running"] == 0 and gate.status()["waiting"] == 0


def test_non_streaming_path_is_gated_too():
    gate = AskGate(1, 0)

    class _Sync:
        def invoke(self, question, thread_id=None):
            return "ok"

    async def go(app):
        gate.join()                                # someone else holds the only slot
        return _payloads(await _collect(app.generate_non_streaming("q", "s1")))

    events = _arun(go, _Sync(), gate)
    assert events[1]["error"] == "ask_busy"


def test_response_closes_the_generator_when_the_disconnect_lands_in_send():
    """Disconnect while Starlette waits in send (slow client): the generator sits at a yield and Starlette
    does not close it. The response class closes it, so the slot does not wait for the garbage collector."""
    import gc

    import app as app_module

    gate = AskGate(1, 5)
    finished = []

    async def gen():
        t = gate.join()
        try:
            yield "a"
            yield "b"
            await asyncio.sleep(100)
        finally:
            t.finish()
            finished.append(True)

    async def go():
        block = asyncio.Event()
        sent = {"n": 0}

        async def send(msg):
            if msg["type"] == "http.response.body":
                sent["n"] += 1
                if sent["n"] == 2:
                    await block.wait()          # write paused

        async def receive():
            await asyncio.sleep(0.2)
            return {"type": "http.disconnect"}

        scope = {"type": "http", "asgi": {"spec_version": "2.3"}}
        await app_module._ClosingStreamingResponse(gen())(scope, receive, send)
        await asyncio.sleep(0.05)
        # checked before asyncio.run ends: its shutdown_asyncgens would close the generator anyway
        return list(finished), gate.status()["running"]

    gc.disable()
    try:
        done, running = asyncio.run(go())
        assert done == [True] and running == 0, (done, running)
    finally:
        gc.enable()


# ── real server: closing the connection frees the slot at once ───────────────

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_for(cond, timeout=3.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def test_disconnect_over_http_frees_the_slot_and_the_queue_place():
    import uvicorn

    import app as app_module

    gate = AskGate(1, 5)

    class _Forever:
        async def astream(self, question, thread_id=None):
            yield {"type": "progress", "stage": "thinking", "text": "正在理解你的問題"}
            await asyncio.Event().wait()

    saved = app_module._agent, ask_gate._gate
    app_module._agent, ask_gate._gate = _Forever(), gate
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app_module.app, host="127.0.0.1", port=port, lifespan="off",
                                           log_config=None, access_log=False))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        assert _wait_for(lambda: server.started, 10)
        url = f"http://127.0.0.1:{port}/api/ask"
        timeout = httpx.Timeout(10)

        def open_stream(q, sid, want):
            client = httpx.Client(timeout=timeout)
            cm = client.stream("GET", url, params={"question": q, "session_id": sid})
            resp = cm.__enter__()
            lines = resp.iter_lines()
            for line in lines:
                if want in line:
                    break
            return client, cm, lines        # keep the iterator: dropping it closes the response

        a = open_stream("q1", "s1", '"progress"')
        b = open_stream("q2", "s2", '"queue"')
        assert gate.status()["running"] == 1 and gate.status()["waiting"] == 1

        b[1].__exit__(None, None, None)            # close the queued one's connection
        b[0].close()
        assert _wait_for(lambda: gate.status()["waiting"] == 0, 2.0), gate.status()

        a[1].__exit__(None, None, None)            # close the running one's connection
        a[0].close()
        assert _wait_for(lambda: gate.status()["running"] == 0, 2.0), gate.status()
    finally:
        server.should_exit = True
        thread.join(5)
        app_module._agent, ask_gate._gate = saved


if __name__ == "__main__":
    run(globals())
