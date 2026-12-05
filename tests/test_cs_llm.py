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

    orig = (urllib.request.urlopen, paths.V4_PLANNER_BASE_URL, paths.V4_PLANNER_API_KEY, paths.V4_PLANNER_EXTRA)
    urllib.request.urlopen = fake
    paths.V4_PLANNER_BASE_URL, paths.V4_PLANNER_API_KEY = "http://llm.local/v1/", "k"
    paths.V4_PLANNER_EXTRA = {"reasoning_effort": "none"}
    try:
        res = L.chat("gemma4:e4b", [{"role": "user", "content": "q"}], fmt={"type": "object"}, options={"num_gpu": 0})
    finally:
        urllib.request.urlopen, paths.V4_PLANNER_BASE_URL, paths.V4_PLANNER_API_KEY, paths.V4_PLANNER_EXTRA = orig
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


if __name__ == "__main__":
    run(globals())
