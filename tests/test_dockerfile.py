"""The dependency layers of the image depend only on pyproject.toml, uv.lock and TORCH_CUDA.

    uv run python -m tests.test_dockerfile

prod-prepare builds the venv that the prod stage copies, several GB with the CUDA build of torch.
Any file from the build context copied into that stage rebuilds the venv when the file changes
(evals' jsonl and yaml, contract.yaml, ...). The Dockerfile is not in the image, so these tests
skip there.
"""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

from tests._runner import run

ROOT = Path(__file__).resolve().parent.parent
NOT_HERE = "Dockerfile is not part of this tree"


def _stage(name: str) -> list[str] | None:
    """The instructions of one stage, continuation lines joined and comment lines dropped."""
    path = ROOT / "Dockerfile"
    if not path.exists():
        return None
    lines = [x for x in path.read_text(encoding="utf-8").splitlines() if not x.lstrip().startswith("#")]
    instructions = [x.strip() for x in re.sub(r"\\\n", " ", "\n".join(lines)).splitlines() if x.strip()]
    start = next(i for i, x in enumerate(instructions) if re.match(rf"FROM \S+ AS {name}$", x))
    end = next((i for i in range(start + 1, len(instructions)) if instructions[i].startswith("FROM ")),
               len(instructions))
    return instructions[start + 1:end]


def test_prepare_stage_copies_nothing_from_the_build_context():
    stage = _stage("prod-prepare")
    if stage is None:
        return NOT_HERE
    assert [x for x in stage if x.startswith(("COPY ", "ADD ")) and "--from=" not in x] == []


def test_one_locked_sync_then_the_optional_cuda_torch():
    stage = _stage("prod-prepare")
    if stage is None:
        return NOT_HERE
    syncs = [i for i, x in enumerate(stage) if "uv sync" in x]
    swap = [i for i, x in enumerate(stage) if "TORCH_CUDA" in x and "uv pip install" in x]
    assert len(syncs) == 1 and len(swap) == 1 and syncs[0] < swap[0], (syncs, swap)
    assert "--locked" in stage[syncs[0]] and "--no-dev" in stage[syncs[0]]
    assert "uv sync" not in stage[swap[0]]


def test_the_project_itself_is_not_installed():
    """One sync without the project is enough only while pyproject.toml has no build-system. With
    one, the project has to be installed after its files are copied, after the torch step."""
    with (ROOT / "pyproject.toml").open("rb") as f:
        assert "build-system" not in tomllib.load(f)


if __name__ == "__main__":
    run(globals())
