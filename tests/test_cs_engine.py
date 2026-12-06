"""course_search.engine: the release check that refuses to serve mismatched vectors or texts.

    uv run python -m tests.test_cs_engine
"""
from types import SimpleNamespace

from course_search.engine import ReleaseMismatch, check_release, check_semester, text_hash
from tests._runner import raises, run

HF = "intfloat/multilingual-e5-large-instruct"
TEXTS = ["課名: 自然語言處理", "課名: 大學英文"]


def _bundle(**meta):
    return SimpleNamespace(meta=meta)


def test_text_hash_matches_course_data_prep():
    # value computed by CourseDataPrep prep.v4.build_runtime.text_hash on the same texts
    assert text_hash(TEXTS) == text_hash(list(TEXTS)) and len(text_hash(TEXTS)) == 16
    assert text_hash(TEXTS) != text_hash(TEXTS[::-1])          # order matters: it is the vector order
    import hashlib
    h = hashlib.sha256()
    for t in TEXTS:
        h.update(t.encode("utf-8", "replace"))
    assert text_hash(TEXTS) == h.hexdigest()[:16]


def test_check_release_accepts_a_matching_release():
    b = _bundle(**{"embedding_hf_id:e5-large-instruct": HF, "embedding_text_hash:e5-large-instruct": text_hash(TEXTS)})
    check_release(b, "e5-large-instruct", HF, TEXTS)


def test_check_release_refuses_another_model_or_text():
    b = _bundle(**{"embedding_hf_id:e5-large-instruct": "BAAI/bge-m3",
                   "embedding_text_hash:e5-large-instruct": text_hash(TEXTS)})
    with raises(ReleaseMismatch, match="v4_embed_model"):
        check_release(b, "e5-large-instruct", HF, TEXTS)
    b = _bundle(**{"embedding_hf_id:e5-large-instruct": HF, "embedding_text_hash:e5-large-instruct": "0" * 16})
    with raises(ReleaseMismatch, match="not the one the vectors"):
        check_release(b, "e5-large-instruct", HF, TEXTS)


def _engine_with_planner(error: str, ok: bool | None = None, delay: float = 0.0):
    """A CourseSearch whose planner reply is replaced; the search itself returns no hits."""
    import course_search.engine as E
    from course_search.llm import ChatResult
    from course_search.planner import Plan

    eng = E.CourseSearch.__new__(E.CourseSearch)
    eng.bundle = SimpleNamespace(catalog=[], units=None, aspects={})
    from course_search.pipeline import SearchDiag

    eng.search_impl = SimpleNamespace(search=lambda *a, **k: [], last_notice="", last_diag=SearchDiag(),
                                      named_target=lambda p: (None, [], None))
    eng.runtime = SimpleNamespace(rerank=False)
    eng.planner_model, eng.units, eng.pos, eng.dsn = "gemma4:e4b", set(), {}, None
    import threading
    eng._lock = threading.Lock()
    reply = ChatResult("", [], 20.0 if delay == 0 else 0.0, 0, 0, 0, error=error)

    def fake_plan_open(q, m, u):
        import time

        time.sleep(delay)
        return Plan(need=q, ok=(not error) if ok is None else ok), reply

    E.plan_open = fake_plan_open
    return eng


def _warnings(fn) -> list[str]:
    import logging

    records = []
    handler = logging.Handler()
    handler.emit = records.append
    log = logging.getLogger("course_search.engine")
    log.addHandler(handler)
    try:
        result = fn()
    finally:
        log.removeHandler(handler)
    return result, [r.getMessage() for r in records if r.levelno == logging.WARNING]


def test_planner_timeout_is_logged_once_and_the_search_still_runs():
    import course_search.engine as E

    orig = E.plan_open
    try:
        eng = _engine_with_planner("URLError(TimeoutError('timed out'))")
        result, warned = _warnings(lambda: eng.query("週三下午的統計學"))
    finally:
        E.plan_open = orig
    assert result.planner_error and result.hits == []
    assert len(warned) == 1 and "timed out" in warned[0] and "planner" in warned[0], warned


def test_planner_success_logs_nothing():
    import course_search.engine as E

    orig = E.plan_open
    try:
        eng = _engine_with_planner("")
        result, warned = _warnings(lambda: eng.query("統計學"))
    finally:
        E.plan_open = orig
    assert not result.planner_error and warned == []



def test_unparseable_planner_reply_counts_as_a_planner_failure():
    """The endpoint answered but not with JSON: plan.ok is False and res.error is empty. The first
    line must still say 規劃器沒有回應, as README describes."""
    import course_search.engine as E

    orig = E.plan_open
    try:
        eng = _engine_with_planner("", ok=False)
        result, warned = _warnings(lambda: eng.query("統計學"))
    finally:
        E.plan_open = orig
    assert result.planner_error == "unparseable reply", result.planner_error
    assert len(warned) == 1 and "unparseable reply" in warned[0]


def test_planner_warning_reports_the_whole_wait():
    """res.seconds covers only the last attempt; 429 retries make the wait longer than that."""
    import course_search.engine as E

    orig = E.plan_open
    try:
        eng = _engine_with_planner("HTTP 429", delay=0.3)
        _, warned = _warnings(lambda: eng.query("統計學"))
    finally:
        E.plan_open = orig
    import re

    secs = float(re.search(r"after ([0-9.]+)s", warned[0]).group(1))
    assert secs >= 0.3, warned[0]


def test_a_search_failure_carries_the_plan_and_the_original_error():
    """The GPU work comes after the planner: a failure there hands its plan to the fallback."""
    import course_search.engine as E

    orig = E.plan_open
    try:
        eng = _engine_with_planner("")

        def oom(*a, **k):
            raise MemoryError("encoder")

        eng.search_impl.search = oom
        try:
            eng.query("個經哪個老師好")
        except E.SearchFailed as e:
            assert e.plan.need == "個經哪個老師好" and isinstance(e.__cause__, MemoryError)
            assert str(e) == "encoder" and e.planner_error == ""
        else:
            raise AssertionError("SearchFailed not raised")
    finally:
        E.plan_open = orig


def test_plan_reads_the_sentence_without_searching():
    import course_search.engine as E

    orig = E.plan_open
    try:
        eng = _engine_with_planner("HTTP 500")
        eng.search_impl.search = None                      # must not be touched
        plan, error = eng.plan("統計學")
    finally:
        E.plan_open = orig
    assert plan.need == "統計學" and error == "HTTP 500"



def test_query_can_reuse_the_plan_of_an_earlier_attempt():
    """The CPU engine answers after the GPU one failed past the planner: no second planner call."""
    import course_search.engine as E
    from course_search.planner import Plan

    orig = E.plan_open
    try:
        eng = _engine_with_planner("")

        def no_planner(*a, **k):
            raise AssertionError("planner called again")

        E.plan_open = no_planner
        result = eng.query("個經哪個老師好", planned=(Plan(need="個體經濟學"), "HTTP 500"))
    finally:
        E.plan_open = orig
    assert result.plan.need == "個體經濟學" and result.planner_error == "HTTP 500"


def test_cpu_twin_shares_the_release_runs_on_cpu_and_does_not_rerank():
    import numpy as np

    import course_search.engine as E
    from course_search.device import Runtime
    from course_search.pipeline import V4Search

    emb = np.zeros((0, 1024), dtype=np.float32)
    bundle = SimpleNamespace(catalog=[], doc_texts={}, offerings=[], embeddings={"e5-large-instruct": emb},
                             aliases={"個經": ("個體經濟學",)}, assess={}, aspects={}, units=None, meta={})
    gpu = E.CourseSearch(bundle, V4Search([], "gpu-encoder", "gpu-reranker", doc_emb=emb),
                         Runtime("cuda", "float16", True, "auto: CUDA"), "gemma4:e4b", hf_id=HF,
                         dsn="postgresql://db", semester="115-1")
    cpu = gpu.cpu_twin(encoder="cpu-encoder")
    assert (cpu.dsn, cpu.semester) == ("postgresql://db", "115-1")
    assert cpu.bundle is gpu.bundle and cpu.planner_model == gpu.planner_model and cpu.hf_id == HF
    assert (cpu.runtime.device, cpu.runtime.dtype, cpu.runtime.rerank) == ("cpu", "float32", False)
    s = cpu.search_impl
    assert s.encoder == "cpu-encoder" and s.reranker is None and s.demb is emb and s.aliases == bundle.aliases
    assert cpu._lock is not gpu._lock and gpu.search_impl.reranker == "gpu-reranker"


def test_release_semester_must_match_the_contract():
    """pY 2026/12/06: the premise SQL reads v4 directly; a release of another semester is refused at
    startup like a wrong embedding model."""
    check_semester(SimpleNamespace(meta={"semester": "115-1"}), "115-1")
    with raises(ReleaseMismatch, match="115-2"):
        check_semester(SimpleNamespace(meta={"semester": "115-2"}), "115-1")
    with raises(ReleaseMismatch, match="None"):
        check_semester(SimpleNamespace(meta={}), "115-1")
    check_semester(SimpleNamespace(meta={"semester": "115-2"}), None)      # no contract given: not checked


if __name__ == "__main__":
    run(globals())
