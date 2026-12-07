"""course_search.device.choose: GPU first, CPU when there is no usable GPU. No GPU needed.

    uv run python -m tests.test_cs_device
"""
from course_search.device import MIN_FREE_VRAM_GB, choose
from tests._runner import raises, run

GB = 1024 ** 3


def test_auto_uses_cuda_and_reranks_with_enough_free_vram():
    r = choose("auto", "auto", True, 20 * GB)
    assert (r.device, r.dtype, r.rerank) == ("cuda", "float16", True) and "20.0 GB" in r.reason


def test_auto_falls_back_to_cpu_without_rerank_when_the_gpu_is_full():
    r = choose("auto", "auto", True, int(1.2 * GB))        # <舊部署主機>: visible, taken by another service
    assert (r.device, r.dtype, r.rerank) == ("cpu", "float32", False)
    assert "1.2 GB" in r.reason and "rerank off" in r.reason
    assert choose("auto", "auto", True, int(MIN_FREE_VRAM_GB * GB)).device == "cuda"
    assert choose("auto", "auto", True, int(MIN_FREE_VRAM_GB * GB) - 1).device == "cpu"


def test_auto_without_cuda_or_unknown_memory():
    assert choose("auto", "auto", False, None).device == "cpu"
    assert choose("auto", "auto", False, 20 * GB).device == "cpu"
    r = choose("auto", "auto", True, None)
    assert r.device == "cpu" and "unknown" in r.reason


def test_forced_device_and_rerank():
    assert choose("cuda", "auto", False, None).as_dict() == {
        "device": "cuda", "dtype": "float16", "rerank": True, "reason": "SEARCH_DEVICE=cuda; rerank on (auto)"}
    assert choose("CPU", "auto", True, 20 * GB).device == "cpu"
    assert choose("cpu", "on", False, None).rerank is True          # on forces it, even on CPU
    assert choose("auto", "off", True, 20 * GB).rerank is False
    assert choose("", "", True, 20 * GB).device == "cuda"           # empty means auto


def test_unknown_settings_are_refused():
    for d in ("mps", "gpu", "cuda:0"):
        with raises(ValueError, match="SEARCH_DEVICE"):
            choose(d, "auto", True, 20 * GB)
    with raises(ValueError, match="SEARCH_RERANK"):
        choose("auto", "yes", True, 20 * GB)


if __name__ == "__main__":
    run(globals())
