"""GPU first, CPU when there is no usable GPU (user, 2026/11/30).

SEARCH_DEVICE=auto (default) takes cuda only when torch sees CUDA *and* torch.cuda.mem_get_info()
reports at least MIN_FREE_VRAM_GB free: e5 plus the reranker need about 3.2 GB (measured on
<對話模型主機>), and a GPU that another job has filled (<舊部署主機>) is visible but would OOM. Otherwise cpu.
SEARCH_DEVICE=cuda or cpu forces the choice.

SEARCH_RERANK=auto (default) reranks on cuda and not on cpu, where the top 20 take about 8 s;
on / off force it. e5 loads in float16 on cuda and float32 on cpu.

choose() is a pure function of the settings and the probe, so the rule is tested without a GPU.
The same 4 GB rule decides the document vectors in CourseDataPrep (prep.device); the two
repos share no code.
"""

from __future__ import annotations

from dataclasses import dataclass

DEVICES = ("auto", "cuda", "cpu")
RERANKS = ("auto", "on", "off")
MIN_FREE_VRAM_GB = 4.0


@dataclass(frozen=True)
class Runtime:
    device: str     # cuda / cpu
    dtype: str      # float16 / float32
    rerank: bool
    reason: str

    def as_dict(self) -> dict:
        return {"device": self.device, "dtype": self.dtype, "rerank": self.rerank, "reason": self.reason}


def _device(setting: str, cuda_available: bool, free_vram_bytes: int | None,
            min_free_gb: float) -> tuple[str, str]:
    if setting == "cpu":
        return "cpu", "SEARCH_DEVICE=cpu"
    if setting == "cuda":
        return "cuda", "SEARCH_DEVICE=cuda"
    if not cuda_available:
        return "cpu", "auto: no CUDA device"
    if free_vram_bytes is None:
        return "cpu", "auto: CUDA present but free VRAM unknown"
    free_gb = free_vram_bytes / 1024 ** 3
    if free_gb < min_free_gb:
        return "cpu", f"auto: CUDA has only {free_gb:.1f} GB free (< {min_free_gb:g} GB)"
    return "cuda", f"auto: CUDA with {free_gb:.1f} GB free"


def choose(device: str, rerank: str, cuda_available: bool, free_vram_bytes: int | None,
           min_free_gb: float = MIN_FREE_VRAM_GB) -> Runtime:
    d_set, r_set = (device or "auto").strip().lower(), (rerank or "auto").strip().lower()
    if d_set not in DEVICES:
        raise ValueError(f"SEARCH_DEVICE={device!r}: expected one of {', '.join(DEVICES)}")
    if r_set not in RERANKS:
        raise ValueError(f"SEARCH_RERANK={rerank!r}: expected one of {', '.join(RERANKS)}")
    dev, reason = _device(d_set, cuda_available, free_vram_bytes, min_free_gb)
    on = dev == "cuda" if r_set == "auto" else r_set == "on"
    reason += f"; rerank {'on' if on else 'off'} ({'SEARCH_RERANK=' + r_set if r_set != 'auto' else 'auto'})"
    return Runtime(dev, "float16" if dev == "cuda" else "float32", on, reason)


def _probe() -> tuple[bool, int | None]:
    import torch

    if not torch.cuda.is_available():
        return False, None
    try:
        return True, int(torch.cuda.mem_get_info()[0])
    except RuntimeError:     # a busy or broken device can refuse the query
        return True, None


def runtime(device: str, rerank: str) -> Runtime:
    if (device or "auto").strip().lower() in ("cuda", "cpu"):
        return choose(device, rerank, False, None)    # forced: no probe needed
    return choose(device, rerank, *_probe())
