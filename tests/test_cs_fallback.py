"""retrieve_tool: the GPU engine falls back to the same search on the CPU.

    uv run python -m tests.test_cs_fallback

Two tiers. The GPU engine answers as usual; a GPU failure (out of memory, a CUDA error) is
answered by the CPU engine, the same release searched without reranking, with the plan the GPU
attempt already made. If the CPU engine fails too, or the failure is not a GPU one (RAM, model files, database,
a code bug), the agent gets a fixed message and the details go to the log only. A cooldown keeps
requests on the CPU after repeated GPU failures, and lets one request at a time try the GPU again.
No database or GPU needed: the engines are stand-ins.
"""
import asyncio
import logging
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import psycopg2
import torch

import tools.retrieve as R
from course_search.engine import ReleaseMismatch, Result, SearchFailed
from course_search.pipeline import Hit
from course_search.planner import Plan
from tests._runner import run

QUERY = "個經哪個老師好"
PLAN = Plan(need="個體經濟學", intents=["選老師"])
COURSE = SimpleNamespace(course_id="1151300907021", course=SimpleNamespace(
    name="個體經濟學", time_raw="四234", teacher="潘振宇", point=3.0))
UNAVAILABLE = "ERROR: 課程檢索暫時無法使用，請稍後再試。"


def _oom():
    return torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB")


class Engine:
    """CourseSearch stand-in. exc=None answers one hit; otherwise query() fails like CourseSearch:
    after the planner, as SearchFailed carrying the plan (plan=None: a bare exception)."""

    aspects: dict = {}

    def __init__(self, device="cuda", exc=None, plan=PLAN, twin=None):
        self.runtime = SimpleNamespace(device=device)
        self.exc, self.plan_on_failure, self.twin = exc, plan, twin
        self.calls, self.planned, self.twin_loads = 0, [], 0

    def course(self, cid):
        return COURSE if cid == COURSE.course_id else None

    def query(self, text, top_k, profile, planned=None, on_plan=None):
        self.calls += 1
        self.planned.append(planned)
        if self.exc is None:
            return Result(planned if planned else PLAN, [Hit(COURSE.course_id, 1.0)], "")
        if self.plan_on_failure is None:
            raise self.exc
        raise SearchFailed(self.plan_on_failure) from self.exc

    def cpu_twin(self):
        self.twin_loads += 1
        if isinstance(self.twin, BaseException):
            raise self.twin
        return self.twin


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def _setup(gpu, cpu=None, mode="lazy", gpu_cd=None, cpu_cd=None, loaded=False):
    """Install stand-ins; returns a restore function. cpu is what gpu.cpu_twin() returns."""
    orig = (R._engine, R._cpu_engine, R._gpu_cooldown, R._cpu_cooldown, R._cpu_mode, dict(R._served))
    if cpu is not None and gpu is not None and gpu.twin is None:
        gpu.twin = cpu
    R._engine, R._cpu_engine = gpu, (cpu if loaded else None)
    R._gpu_cooldown = gpu_cd or R.Cooldown(after=3, seconds=0)
    R._cpu_cooldown = cpu_cd or R.Cooldown(after=3, seconds=0)
    R._cpu_mode = lambda: mode
    for k in R._served:
        R._served[k] = 0

    def restore():
        R._engine, R._cpu_engine, R._gpu_cooldown, R._cpu_cooldown, R._cpu_mode = orig[:5]
        R._served.update(orig[5])
    return restore


def _ask(query=QUERY, top_k=5, level=logging.WARNING):
    """One retrieve_tool call; returns (output, log records at `level` and above)."""
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    log = logging.getLogger("tools.retrieve")
    old = log.level
    log.setLevel(logging.DEBUG)
    log.addHandler(handler)
    try:
        out = R.retrieve_tool.invoke({"query": query, "top_k": top_k})
    finally:
        log.removeHandler(handler)
        log.setLevel(old)
    return out, [(r.levelno, r.getMessage()) for r in records if r.levelno >= level]


def _run(gpu, cpu=None, **kw):
    restore = _setup(gpu, cpu, **kw)
    try:
        return _ask()
    finally:
        restore()


def _msgs(records, level):
    return [m for lv, m in records if lv == level]


# ── GPU -> CPU ──────────────────────────────────────────────────────────────────


def test_gpu_out_of_memory_is_answered_by_the_cpu_engine_with_the_same_plan():
    cpu = Engine("cpu")
    gpu = Engine("cuda", exc=_oom(), twin=cpu)
    out, records = _run(gpu, cpu)
    assert out.split("\n")[0] == "規劃器解讀：主題=個體經濟學｜意圖=選老師", out
    assert R.parse_formatted_docs(out)[0]["course_id"] == COURSE.course_id
    assert gpu.calls == 1 and cpu.calls == 1 and cpu.planned == [PLAN]     # no second planner call
    warned = _msgs(records, logging.WARNING)
    assert len(warned) == 1 and warned[0].startswith("gpu search failed (gpu_oom") and "answering with cpu" in warned[0], warned


def test_a_cuda_error_falls_back_and_says_the_app_may_need_a_restart():
    cpu = Engine("cpu")
    out, records = _run(Engine("cuda", exc=RuntimeError("CUDA error: device-side assert triggered")), cpu)
    assert out.startswith("規劃器解讀") and cpu.calls == 1
    assert "(cuda," in _msgs(records, logging.WARNING)[0] and "restart" in _msgs(records, logging.WARNING)[0]


def test_a_planner_failure_is_not_a_gpu_failure():
    """PlannerBusy is not answered by the CPU engine (its planner is the same endpoint) and does not
    count toward the GPU cooldown: it ends the answer with a busy error."""
    from course_search.planner_gate import PlannerBusy

    cpu = Engine("cpu")
    gpu = Engine("cuda", exc=PlannerBusy("queue_full", 15.0), plan=None, twin=cpu)
    try:
        _run(gpu, cpu)
    except PlannerBusy:
        pass
    else:
        raise AssertionError("PlannerBusy not raised")
    assert cpu.calls == 0 and R._gpu_cooldown.failures == 0


def test_a_failure_before_the_planner_finished_lets_the_cpu_engine_plan():
    cpu = Engine("cpu")
    _run(Engine("cuda", exc=_oom(), plan=None), cpu)
    assert cpu.planned == [None]


def test_the_cpu_engine_is_loaded_once_on_the_first_gpu_failure():
    cpu = Engine("cpu")
    gpu = Engine("cuda", twin=cpu)
    restore = _setup(gpu, cpu, mode="lazy")
    try:
        _ask()
        assert gpu.twin_loads == 0 and R._cpu_engine is None            # GPU fine: nothing loaded
        gpu.exc = _oom()
        _ask()
        _ask()
        assert gpu.twin_loads == 1 and cpu.calls == 2
    finally:
        restore()


def test_preload_loads_the_cpu_engine_at_startup_only_when_asked_and_useful():
    for mode, device, loads in (("preload", "cuda", 1), ("lazy", "cuda", 0), ("off", "cuda", 0),
                                ("preload", "cpu", 0)):
        cpu = Engine("cpu")
        gpu = Engine(device, twin=cpu)
        restore = _setup(gpu, cpu, mode=mode)
        try:
            R.preload_fallback()
            assert gpu.twin_loads == loads, (mode, device)
        finally:
            restore()


def test_a_failed_preload_is_logged_not_raised():
    gpu = Engine("cuda", twin=OSError("e5 files gone"))
    restore = _setup(gpu, mode="preload")
    try:
        R.preload_fallback()                                            # must not stop the app
        assert R._cpu_engine is None
    finally:
        restore()


# ── unavailable ────────────────────────────────────────────────────────────────


def test_the_cpu_engine_failing_too_gives_a_fixed_message_and_logs_the_details():
    for cpu_side in (Engine("cpu", exc=RuntimeError("[enforce fail at alloc_cpu.cpp:117] DefaultCPUAllocator: "
                                                    "not enough memory: you tried to allocate 4194304000 bytes.")),
                     OSError("Can't load the model for 'intfloat/multilingual-e5-large-instruct'")):
        gpu = Engine("cuda", exc=_oom(), twin=cpu_side)
        out, records = _run(gpu, cpu_side if isinstance(cpu_side, Engine) else None)
        assert out == UNAVAILABLE, out
        warned = " | ".join(_msgs(records, logging.WARNING))
        assert "cpu search failed" in warned and ("memory" in warned or "os" in warned), warned


def test_failures_the_cpu_engine_cannot_help_with_give_the_fixed_message():
    """RAM, model files and the database are the same for both engines; a bug would repeat."""
    for exc in (MemoryError(), OSError("model files gone"), psycopg2.OperationalError("server closed"),
                RuntimeError("[enforce fail at alloc_cpu.cpp:83] DefaultCPUAllocator: can't allocate memory"),
                TypeError("unsupported operand"), KeyError("course_id"), RuntimeError("db down"),
                RuntimeError("Expected all tensors to be on the same device, but found cuda:0 and cpu"),
                ReleaseMismatch("v4 vectors are 'x'"), psycopg2.ProgrammingError("syntax error")):
        cpu = Engine("cpu")
        gpu = Engine("cuda", exc=exc, twin=cpu)
        out, records = _run(gpu, cpu)
        assert out == UNAVAILABLE and gpu.twin_loads == 0 and cpu.calls == 0, (exc, out)
        assert records, exc                                             # the details are in the log


def test_a_cpu_only_server_has_no_second_tier():
    gpu_less = Engine("cpu", exc=_oom())
    out, _ = _run(gpu_less, Engine("cpu"))
    assert out == UNAVAILABLE and gpu_less.twin_loads == 0


def test_cpu_fallback_off_has_no_second_tier():
    cpu = Engine("cpu")
    gpu = Engine("cuda", exc=_oom(), twin=cpu)
    out, _ = _run(gpu, cpu, mode="off")
    assert out == UNAVAILABLE and gpu.twin_loads == 0


def test_an_engine_that_never_loaded_gives_the_fixed_message():
    def load():
        raise OSError("e5 files gone")

    restore = _setup(None)
    orig = R.get_engine
    R.get_engine = load
    try:
        out, records = _ask()
    finally:
        R.get_engine = orig
        restore()
    assert out == UNAVAILABLE and records


# ── cooldown ───────────────────────────────────────────────────────────────────


def test_repeated_gpu_failures_keep_requests_on_the_cpu_engine():
    clock = Clock()
    cpu = Engine("cpu")
    gpu = Engine("cuda", exc=_oom(), twin=cpu)
    restore = _setup(gpu, cpu, gpu_cd=R.Cooldown(after=2, seconds=60, clock=clock))
    try:
        _ask()
        _ask()
        assert gpu.calls == 2
        out, records = _ask(level=logging.DEBUG)                       # cooling down: CPU only
        assert gpu.calls == 2 and cpu.calls == 3 and out.startswith("規劃器解讀")
        assert cpu.planned[-1] is None                                   # it plans for itself
        assert _msgs(records, logging.WARNING) == [] and all(lv == logging.DEBUG for lv, _ in records)
        clock.t += 61                                                    # over: the GPU gets one try
        _ask()
        assert gpu.calls == 3
        _ask()                                                           # it failed: cooling down at once
        assert gpu.calls == 3
        clock.t += 61
        gpu.exc = None
        out, records = _ask(level=logging.INFO)
        msgs = " | ".join(m for _, m in records)
        assert gpu.calls == 4 and "cooldown over" in msgs and "recovered" in msgs, msgs
    finally:
        restore()


def test_cooldown_logs_its_start_once():
    cpu = Engine("cpu")
    gpu = Engine("cuda", exc=_oom(), twin=cpu)
    restore = _setup(gpu, cpu, gpu_cd=R.Cooldown(after=2, seconds=60, clock=Clock()))
    try:
        _, r1 = _ask()
        _, r2 = _ask()
    finally:
        restore()
    assert "failures=1/2" in _msgs(r1, logging.WARNING)[0]
    assert "cooldown started for 60s" in _msgs(r2, logging.WARNING)[0]


def test_a_broken_cpu_engine_cools_down_too_and_is_not_reloaded_every_request():
    clock = Clock()
    gpu = Engine("cuda", exc=_oom(), twin=OSError("e5 files gone"))
    restore = _setup(gpu, gpu_cd=R.Cooldown(after=1, seconds=60, clock=clock),
                     cpu_cd=R.Cooldown(after=2, seconds=60, clock=clock))
    try:
        for _ in range(4):
            assert _ask()[0] == UNAVAILABLE
        assert gpu.twin_loads == 2                                      # two tries, then cooling down
        assert R.fallback_status()["route"] == "unavailable"
    finally:
        restore()


def test_only_one_request_tries_the_gpu_when_the_cooldown_ends():
    clock = Clock()
    cd = R.Cooldown(after=1, seconds=60, clock=clock)
    cd.failed("gpu_oom")
    clock.t += 61
    barrier, tried = threading.Barrier(8), []

    def worker():
        barrier.wait()
        tried.append(cd.acquire())

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert tried.count(True) == 1, tried


def test_a_probe_ended_by_a_code_bug_does_not_leave_the_gpu_off():
    clock = Clock()
    cpu = Engine("cpu")
    gpu = Engine("cuda", exc=_oom(), twin=cpu)
    restore = _setup(gpu, cpu, gpu_cd=R.Cooldown(after=1, seconds=60, clock=clock))
    try:
        _ask()
        clock.t += 61
        gpu.exc = TypeError("bug")                                      # the probe hits a bug: no verdict
        assert _ask()[0] == UNAVAILABLE and gpu.calls == 2
        clock.t += 61                                                    # one period later: tried again
        gpu.exc = None
        _ask()
        assert gpu.calls == 3 and R._gpu_cooldown.failures == 0
    finally:
        restore()


def test_cooldown_seconds_zero_always_tries_the_gpu():
    cpu = Engine("cpu")
    gpu = Engine("cuda", exc=_oom(), twin=cpu)
    restore = _setup(gpu, cpu, gpu_cd=R.Cooldown(after=1, seconds=0, clock=Clock()))
    try:
        for _ in range(3):
            _ask()
    finally:
        restore()
    assert gpu.calls == 3 and cpu.calls == 3


# ── status for /api/health ──────────────────────────────────────────────────────


def test_status_shows_the_route_without_the_question_or_the_error():
    clock, wall = Clock(), Clock(1_780_000_000.0)
    cpu = Engine("cpu")
    gpu = Engine("cuda", exc=RuntimeError("CUDA error: " + QUERY), twin=cpu)
    restore = _setup(gpu, cpu, gpu_cd=R.Cooldown(after=1, seconds=60, clock=clock, wall=wall))
    try:
        assert R.fallback_status()["route"] == "gpu"
        _ask()
        s = R.fallback_status()
        assert s["route"] == "cpu" and s["primary"] == "gpu" and s["cpu_engine_loaded"] is True
        assert s["gpu"]["in_cooldown"] and s["gpu"]["last_failure_kind"] == "cuda"
        from datetime import datetime

        assert datetime.fromisoformat(s["gpu"]["cooldown_until"]).timestamp() == wall.t + 60
        assert s["served"] == {"gpu": 0, "cpu": 1, "unavailable": 0} and s["last_fallback_at"]
        assert QUERY not in repr(s) and "CUDA error" not in repr(s)
        clock.t += 61
        assert R.fallback_status()["route"] == "gpu"
    finally:
        restore()


def test_health_reports_the_fallback_state():
    import app

    gpu = Engine("cuda")
    gpu.bundle = SimpleNamespace(catalog=[1, 2], meta={"semester": "115-1"})
    gpu.runtime = SimpleNamespace(device="cuda", as_dict=lambda: {"device": "cuda"})
    restore = _setup(gpu)
    orig = R.get_engine
    R.get_engine = lambda: gpu
    try:
        body = asyncio.run(app.get_health())
    finally:
        R.get_engine = orig
        restore()
    assert body["fallback"]["route"] == "gpu" and body["fallback"]["gpu"]["failures"] == 0, body
    assert "search_backend" not in body, body



def test_app_startup_loads_the_main_engine_then_the_cpu_fallback():
    import app

    order = []
    orig = (app.check_contract, R.get_engine, R.preload_fallback)
    app.check_contract = lambda: None
    R.get_engine, R.preload_fallback = lambda: order.append("main"), lambda: order.append("cpu")

    async def start():
        async with app.lifespan(app.app):
            pass

    try:
        asyncio.run(start())
    finally:
        app.check_contract, R.get_engine, R.preload_fallback = orig
    assert order == ["main", "cpu"], order


# ── the settings ───────────────────────────────────────────────────────────────


def test_fallback_settings_from_env():
    def read(**env_over):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("SEARCH_FALLBACK_", "SEARCH_CPU_"))} | env_over
        return subprocess.run([sys.executable, "-c", "import paths; print(paths.SEARCH_FALLBACK_AFTER, "
                               "paths.SEARCH_FALLBACK_COOLDOWN, paths.SEARCH_CPU_FALLBACK)"],
                              env=env, capture_output=True, text=True)

    assert read().stdout.split() == ["3", "300.0", "preload"]
    assert read(SEARCH_FALLBACK_AFTER="5", SEARCH_FALLBACK_COOLDOWN="0", SEARCH_CPU_FALLBACK="Lazy").stdout.split() == [
        "5", "0.0", "lazy"]
    for bad in ({"SEARCH_FALLBACK_AFTER": "0"}, {"SEARCH_FALLBACK_COOLDOWN": "-1"}, {"SEARCH_FALLBACK_AFTER": "x"},
                {"SEARCH_FALLBACK_COOLDOWN": "nan"}, {"SEARCH_FALLBACK_COOLDOWN": "inf"}, {"SEARCH_CPU_FALLBACK": "legacy"}):
        r = read(**bad)
        assert r.returncode != 0 and "SEARCH_" in r.stderr, (bad, r.stderr[-200:])


if __name__ == "__main__":
    run(globals())
