"""/api/terms 的學期清單快取,以及課表路由不卡事件迴圈。

    uv run python -m tests.test_terms_cache

不需要資料庫:psycopg2 那兩個查詢函式換成假的,計算被呼叫幾次、卡住時事件迴圈還動不動。
"""
from __future__ import annotations

import asyncio
import threading
import time

import httpx

from tests._runner import raises, run
from tools import session_schedule as store

_ROWS = [("115", "1", 4200), ("114", "2", 4100)]
_EXPECTED = [
    {"value": "1151", "year": "115", "semester": "1", "count": 4200},
    {"value": "1142", "year": "114", "semester": "2", "count": 4100},
]


class _FakeTerms:
    """換掉 _terms_pg:記次數,可以讓它慢、讓它失敗。"""

    def __init__(self, delay: float = 0.0, fail: bool = False):
        self.calls = 0
        self.delay = delay
        self.fail = fail
        self._real = store._terms_pg

    def __call__(self):
        self.calls += 1
        time.sleep(self.delay)
        if self.fail:
            raise RuntimeError("db down")
        return list(_ROWS)

    def __enter__(self):
        store.reset_terms_cache()
        store._terms_pg = self
        return self

    def __exit__(self, *_exc):
        store._terms_pg = self._real
        store.reset_terms_cache()


def test_queries_once_then_serves_from_memory():
    with _FakeTerms() as fake:
        assert store.cached_terms() is None
        assert store.available_terms() == _EXPECTED
        for _ in range(5):
            assert store.available_terms() == _EXPECTED
        assert store.cached_terms() == _EXPECTED
        assert fake.calls == 1


def test_callers_cannot_change_the_cache():
    with _FakeTerms():
        first = store.available_terms()
        first[0]["count"] = -1
        first.clear()
        assert store.available_terms() == _EXPECTED
        taken = store.cached_terms()
        assert taken is not None
        taken[0]["value"] = "x"
        assert store.cached_terms() == _EXPECTED


def test_failure_is_not_cached():
    with _FakeTerms(fail=True) as fake:
        with raises(RuntimeError, match="db down"):
            store.available_terms()
        assert store.cached_terms() is None
        fake.fail = False
        assert store.available_terms() == _EXPECTED
        assert fake.calls == 2


def test_concurrent_first_calls_query_once():
    with _FakeTerms(delay=0.2) as fake:
        results: list[list[dict]] = []
        threads = [threading.Thread(target=lambda: results.append(store.available_terms())) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert fake.calls == 1
        assert len(results) == 8 and all(r == _EXPECTED for r in results)


def test_no_rows_is_not_cached():
    real = store._terms_pg
    calls = []
    store.reset_terms_cache()
    store._terms_pg = lambda: calls.append(1) or []
    try:
        assert store.available_terms() == []
        assert store.cached_terms() is None
        assert store.available_terms() == []
        assert len(calls) == 2
    finally:
        store._terms_pg = real
        store.reset_terms_cache()


async def _get(path: str, **params):
    import app as app_module

    transport = httpx.ASGITransport(app=app_module.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        return await client.get(path, params=params)


def test_endpoint_hits_the_database_once():
    with _FakeTerms() as fake:
        async def go():
            return [await _get("/api/terms") for _ in range(5)]

        responses = asyncio.run(go())
        assert all(r.status_code == 200 for r in responses)
        body = responses[0].json()
        assert body["terms"] == _EXPECTED and body["current"]
        assert all(r.json() == body for r in responses)
        assert fake.calls == 1


async def _longest_stall(work) -> float:
    """work 跑的時候,事件迴圈每 10 ms 應該醒一次;回傳最長的一次間隔(秒)。"""
    longest, last, stop = 0.0, time.perf_counter(), asyncio.Event()

    async def ticker():
        nonlocal longest, last
        while not stop.is_set():
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            longest, last = max(longest, now - last), now

    task = asyncio.create_task(ticker())
    try:
        await work()
        # work 同步卡住時 ticker 根本沒機會跑;多等一個間隔讓它醒來,把卡住的那段記下來
        await asyncio.sleep(0.03)
    finally:
        stop.set()
        await task
    return longest


def test_cold_terms_request_does_not_block_the_loop():
    # 啟動預熱失敗後的第一個請求要查資料庫(假的要 0.4 秒):這段時間事件迴圈不能停
    with _FakeTerms(delay=0.4) as fake:
        async def work():
            r = await _get("/api/terms")
            assert r.status_code == 200

        stall = asyncio.run(_longest_stall(work))
        assert fake.calls == 1
        assert stall < 0.2, f"event loop stalled {stall:.2f}s"


def test_schedule_routes_do_not_block_the_loop():
    real = store._fetch_many_pg
    calls = []

    def slow(ids, timeout_sec=None):
        calls.append(list(ids))
        time.sleep(0.4)
        return []

    store._fetch_many_pg = slow
    store._STORE["s-terms-cache"] = ["11510000X"]   # 課表是空的就不會查資料庫
    try:
        async def work():
            r = await _get("/api/schedule", session_id="s-terms-cache")
            assert r.status_code == 200 and r.json()["courses"] == []
            assert calls, "the slow query was never reached"

        stall = asyncio.run(_longest_stall(work))
        assert stall < 0.2, f"event loop stalled {stall:.2f}s"
    finally:
        store._fetch_many_pg = real
        store.clear_schedule("s-terms-cache")


def _slow_courses(calls):
    def slow(ids, timeout_sec=None):
        calls.append(list(ids))
        time.sleep(0.4)
        return []

    return slow


def test_delete_and_post_do_not_block_the_loop_while_add_course_holds_the_lock():
    # add_course 持鎖查資料庫(0.4 秒);同時進來的 DELETE 要等鎖,等的是 thread,不是事件迴圈
    import app as app_module

    real_many, calls = store._fetch_many_pg, []
    real_one = store._fetch_course
    store._fetch_many_pg = _slow_courses(calls)
    store._fetch_course = lambda cid: store.make_course(cid, "x", "1", "", "t")
    store._STORE["s-lock-a"] = ["11510000A"]
    store._STORE["s-lock-b"] = ["11510000B"]
    try:
        async def work():
            transport = httpx.ASGITransport(app=app_module.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                post = asyncio.create_task(c.post("/api/schedule", json={"session_id": "s-lock-a", "course_id": "115100001"}))
                await asyncio.sleep(0.05)
                delete = await c.delete("/api/schedule", params={"session_id": "s-lock-b", "course_id": "11510000B"})
                assert delete.status_code == 200 and delete.json()["removed"] is True
                assert (await post).status_code == 200

        stall = asyncio.run(_longest_stall(work))
        assert calls, "the slow query was never reached"
        assert stall < 0.2, f"event loop stalled {stall:.2f}s"
    finally:
        store._fetch_many_pg, store._fetch_course = real_many, real_one
        store.clear_schedule("s-lock-a")
        store.clear_schedule("s-lock-b")


def test_apply_does_not_block_the_loop():
    import app as app_module

    real_many, real_one, calls = store._fetch_many_pg, store._fetch_course, []
    store._fetch_many_pg = _slow_courses(calls)
    store._fetch_course = lambda cid: (time.sleep(0.2), store.make_course(cid, "x", "1", "", "t"))[1]
    try:
        async def work():
            transport = httpx.ASGITransport(app=app_module.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                r = await c.post("/api/schedule/apply", json={"session_id": "s-apply", "course_ids": ["115100001"]})
                assert r.status_code == 200 and len(r.json()["applied"]) == 1

        stall = asyncio.run(_longest_stall(work))
        assert stall < 0.15, f"event loop stalled {stall:.2f}s"
    finally:
        store._fetch_many_pg, store._fetch_course = real_many, real_one
        store.clear_schedule("s-apply")


def test_non_streaming_ask_does_not_block_the_loop():
    import app as app_module

    class SlowAgent:
        def invoke(self, question, thread_id=None):
            time.sleep(0.4)
            return "ok"

    original = app_module._agent
    app_module._agent = SlowAgent()
    try:
        async def work():
            r = await _get("/api/ask", question="hi", stream="false")
            assert r.status_code == 200 and '"data": "ok"' in r.text

        stall = asyncio.run(_longest_stall(work))
        assert stall < 0.2, f"event loop stalled {stall:.2f}s"
    finally:
        app_module._agent = original


def test_warm_up_failure_does_not_stop_startup():
    import app as app_module

    with _FakeTerms(fail=True) as fake:
        asyncio.run(app_module._warm_terms())   # must not raise
        assert fake.calls == 1 and store.cached_terms() is None
    with _FakeTerms() as fake:
        asyncio.run(app_module._warm_terms())
        assert store.cached_terms() == _EXPECTED and fake.calls == 1


if __name__ == "__main__":
    run(globals())
