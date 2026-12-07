"""course_search.llm.chat: the planner's request to the OpenAI-compatible endpoint.

    uv run python -m tests.test_cs_llm
"""
import io
import json
import urllib.request

import course_search.llm as L
import paths
from tests._runner import run


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_request_carries_schema_extra_and_key():
    sent = {}

    def fake(req, timeout):
        sent["url"], sent["body"], sent["headers"] = req.full_url, json.loads(req.data), dict(req.header_items())
        return _Resp(json.dumps({"choices": [{"message": {"content": '```json\n{"need": "統計"}\n```'}}],
                                 "usage": {"prompt_tokens": 10, "completion_tokens": 3}}).encode())

    orig = (urllib.request.urlopen, paths.PLANNER_BASE_URL, paths.PLANNER_API_KEY, paths.PLANNER_EXTRA)
    urllib.request.urlopen = fake
    paths.PLANNER_BASE_URL, paths.PLANNER_API_KEY = "http://llm.local/v1/", "k"
    paths.PLANNER_EXTRA = {"reasoning_effort": "none"}
    try:
        res = L.chat("gemma4:e4b", [{"role": "user", "content": "q"}], fmt={"type": "object"}, options={"num_gpu": 0})
    finally:
        urllib.request.urlopen, paths.PLANNER_BASE_URL, paths.PLANNER_API_KEY, paths.PLANNER_EXTRA = orig
    assert sent["url"] == "http://llm.local/v1/chat/completions"
    assert sent["body"]["response_format"]["type"] == "json_schema"
    assert sent["body"]["reasoning_effort"] == "none" and "options" not in sent["body"]
    assert sent["headers"]["Authorization"] == "Bearer k"
    assert L.parse_json_object(res.content) == {"need": "統計"} and res.prompt_tokens == 10 and not res.error


def test_failure_is_a_result_not_an_exception():
    def boom(req, timeout):
        raise OSError("connection refused")

    orig = urllib.request.urlopen
    urllib.request.urlopen = boom
    try:
        res = L.chat("m", [{"role": "user", "content": "q"}])
    finally:
        urllib.request.urlopen = orig
    assert res.content == "" and "connection refused" in res.error


def test_failure_kind_names_the_failure_without_its_text():
    """planner_route routes and logs by kind; the error text may hold a host name."""
    import socket
    import urllib.error

    cases = [(TimeoutError("timed out"), "timeout"), (socket.timeout("timed out"), "timeout"),
             (urllib.error.URLError(TimeoutError("timed out")), "timeout"),
             (urllib.error.URLError(ConnectionRefusedError(61, "refused")), "connection"),
             (ConnectionResetError(54, "reset"), "connection"),
             (urllib.error.URLError(socket.gaierror(8, "nodename nor servname")), "connection"),
             (urllib.error.HTTPError("http://x", 503, "busy", {}, None), "http_503"),
             (json.JSONDecodeError("x", "y", 0), "error")]
    for exc, kind in cases:
        def fail(req, timeout, exc=exc):
            raise exc

        orig = urllib.request.urlopen
        urllib.request.urlopen = fail
        try:
            res = L.chat("m", [{"role": "user", "content": "q"}], retries=0)
        finally:
            urllib.request.urlopen = orig
        assert res.kind == kind and res.error, (exc, res.kind)


def test_endpoint_arguments_override_the_planner_settings():
    sent = {}

    def fake(req, timeout):
        sent["url"], sent["body"], sent["headers"] = req.full_url, json.loads(req.data), dict(req.header_items())
        sent["timeout"] = timeout
        return _Resp(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

    orig = urllib.request.urlopen
    urllib.request.urlopen = fake
    try:
        res = L.chat("qwen", [{"role": "user", "content": "q"}], timeout=8.0, base_url="http://other.local/v1",
                     api_key="k2", extra={"chat_template_kwargs": {"enable_thinking": False}})
    finally:
        urllib.request.urlopen = orig
    assert sent["url"] == "http://other.local/v1/chat/completions" and sent["headers"]["Authorization"] == "Bearer k2"
    assert sent["body"]["chat_template_kwargs"] == {"enable_thinking": False} and "reasoning_effort" not in sent["body"]
    assert 7 < sent["timeout"] <= 8.0 and res.kind == "" and not res.error


def test_request_timeout_comes_from_PLANNER_TIMEOUT():
    seen = {}

    def fake(req, timeout):
        seen["timeout"] = timeout
        return _Resp(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

    orig = (urllib.request.urlopen, getattr(paths, "PLANNER_TIMEOUT", None))
    urllib.request.urlopen, paths.PLANNER_TIMEOUT = fake, 7.0
    try:
        L.chat("m", [{"role": "user", "content": "q"}])
    finally:
        urllib.request.urlopen, paths.PLANNER_TIMEOUT = orig
    assert 0 < seen["timeout"] <= 7.0, seen


def test_stalled_endpoint_gives_up_after_the_planner_timeout():
    """docker pause on Ollama: the TCP handshake completes, no reply ever comes."""
    import socket
    import time

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    orig = (paths.PLANNER_BASE_URL, getattr(paths, "PLANNER_TIMEOUT", None))
    paths.PLANNER_BASE_URL = f"http://127.0.0.1:{srv.getsockname()[1]}/v1"
    paths.PLANNER_TIMEOUT = 1.0
    t0 = time.monotonic()
    try:
        res = L.chat("m", [{"role": "user", "content": "q"}])
    finally:
        paths.PLANNER_BASE_URL, paths.PLANNER_TIMEOUT = orig
        srv.close()
    took = time.monotonic() - t0
    assert took < 3, f"took {took:.1f}s"
    assert res.content == "" and "timed out" in res.error.lower(), res.error


def test_429_retries_stay_within_the_planner_timeout():
    import time
    import urllib.error

    calls = []

    def busy(req, timeout):
        calls.append(timeout)
        raise urllib.error.HTTPError(req.full_url, 429, "busy", {}, None)

    orig = (urllib.request.urlopen, getattr(paths, "PLANNER_TIMEOUT", None))
    urllib.request.urlopen, paths.PLANNER_TIMEOUT = busy, 1.0
    t0 = time.monotonic()
    try:
        res = L.chat("m", [{"role": "user", "content": "q"}])
    finally:
        urllib.request.urlopen, paths.PLANNER_TIMEOUT = orig
    assert time.monotonic() - t0 < 1.5 and res.error == "HTTP 429", (res.error, calls)


def test_429_retries_only_with_at_least_a_second_left():
    """timeout 5: 429, wait 2 s, retry; the next wait (4 s) would pass the budget. timeout 2.5: waiting
    2 s would leave 0.5 s for the retry, which would almost surely time out, so it is not made."""
    import time
    import urllib.error

    def run_with(budget):
        calls = []

        def busy(req, timeout):
            calls.append(timeout)
            raise urllib.error.HTTPError(req.full_url, 429, "busy", {}, None)

        orig = (urllib.request.urlopen, getattr(paths, "PLANNER_TIMEOUT", None))
        urllib.request.urlopen, paths.PLANNER_TIMEOUT = busy, budget
        t0 = time.monotonic()
        try:
            res = L.chat("m", [{"role": "user", "content": "q"}])
        finally:
            urllib.request.urlopen, paths.PLANNER_TIMEOUT = orig
        return len(calls), time.monotonic() - t0, res

    n, took, res = run_with(5.0)
    assert n == 2 and 1.9 < took < 3 and res.error == "HTTP 429", (n, took)
    n, took, res = run_with(2.5)
    assert n == 1 and took < 0.5 and res.error == "HTTP 429", (n, took)


def test_PLANNER_TIMEOUT_env_default_and_validation():
    import os
    import subprocess
    import sys

    def read(value):
        env = {k: v for k, v in os.environ.items() if k != "PLANNER_TIMEOUT"}
        if value is not None:
            env["PLANNER_TIMEOUT"] = value
        return subprocess.run([sys.executable, "-c", "import paths; print(paths.PLANNER_TIMEOUT)"],
                              env=env, capture_output=True, text=True)

    assert read(None).stdout.strip() == "20.0"
    assert read("45").stdout.strip() == "45.0"
    for bad in ("0", "-3", "abc", "nan", "inf"):
        r = read(bad)
        assert r.returncode != 0 and "PLANNER_TIMEOUT" in r.stderr, (bad, r.stderr[-200:])


if __name__ == "__main__":
    run(globals())
