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
    """planner_gate picks the error code and logs by kind; the error text may hold a host name."""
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
            res = L.chat("m", [{"role": "user", "content": "q"}], connect_retries=0)
        finally:
            urllib.request.urlopen = orig
        assert res.kind == kind and res.error, (exc, res.kind)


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


def _with_urlopen(fake, timeout=None):
    orig = (urllib.request.urlopen, paths.PLANNER_TIMEOUT)
    urllib.request.urlopen = fake
    if timeout is not None:
        paths.PLANNER_TIMEOUT = timeout
    try:
        return L.chat("m", [{"role": "user", "content": "q"}])
    finally:
        urllib.request.urlopen, paths.PLANNER_TIMEOUT = orig


def test_a_connection_error_is_retried_once():
    import urllib.error

    calls = []

    def flaky(req, timeout):
        calls.append(timeout)
        if len(calls) == 1:
            raise urllib.error.URLError(ConnectionRefusedError(61, "refused"))
        return _Resp(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

    res = _with_urlopen(flaky)
    assert len(calls) == 2 and res.content == "{}" and not res.error and not res.kind


def test_a_second_connection_error_is_not_retried_again():
    import urllib.error

    calls = []

    def down(req, timeout):
        calls.append(timeout)
        raise urllib.error.URLError(ConnectionRefusedError(61, "refused"))

    res = _with_urlopen(down)
    assert len(calls) == 2 and res.kind == "connection"


def test_timeouts_and_http_errors_are_not_retried():
    """A timeout means qwen is busy: retrying would double the wait. 429 / 5xx are not connection errors."""
    import urllib.error

    for exc, kind in ((TimeoutError("timed out"), "timeout"),
                      (urllib.error.HTTPError("http://x", 429, "busy", {}, None), "http_429"),
                      (urllib.error.HTTPError("http://x", 503, "busy", {}, None), "http_503")):
        calls = []

        def fail(req, timeout, exc=exc):
            calls.append(timeout)
            raise exc

        res = _with_urlopen(fail)
        assert len(calls) == 1 and res.kind == kind, (kind, len(calls), res.kind)


def test_the_retry_shares_the_timeout():
    """The connection retry gets what is left of PLANNER_TIMEOUT, not a fresh one."""
    import urllib.error

    calls = []

    def slow_refuse(req, timeout):
        calls.append(timeout)
        import time
        time.sleep(0.3)
        raise urllib.error.URLError(ConnectionRefusedError(61, "refused"))

    _with_urlopen(slow_refuse, timeout=1.5)
    assert len(calls) == 2 and calls[1] < calls[0] - 0.2, calls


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

    assert read(None).stdout.strip() == "15.0"
    assert read("45").stdout.strip() == "45.0"
    for bad in ("0", "-3", "abc", "nan", "inf"):
        r = read(bad)
        assert r.returncode != 0 and "PLANNER_TIMEOUT" in r.stderr, (bad, r.stderr[-200:])


if __name__ == "__main__":
    run(globals())
