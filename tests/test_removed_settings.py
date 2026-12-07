"""Settings renamed or removed with the legacy search (2026/12): an old name refuses to start or warns.

    uv run python -m tests.test_removed_settings

An old name left in .env would otherwise be ignored and the default used: the planner would call the
Brain Agent's endpoint, V4_DEVICE=cpu would load onto the GPU (review p16 MEDIUM-1).
"""
import os
import subprocess
import sys

import paths
from tests._runner import raises, run


def _import_paths(**env) -> subprocess.CompletedProcess:
    """A clean interpreter: paths checks at import time, after load_dotenv."""
    base = {k: v for k, v in os.environ.items()
            if not k.startswith(("V4_", "DOCKER_V4_")) and k not in ("SEARCH_BACKEND", "PLANNER", *paths.IGNORED_SETTINGS)}
    return subprocess.run([sys.executable, "-c", "import paths; print('started')"],
                          env=base | env, capture_output=True, text=True)


def test_each_renamed_setting_refuses_and_names_the_new_one():
    for old, new in paths.RENAMED_SETTINGS.items():
        with raises(ValueError, match=f"{old} 已改名為 {new}"):
            paths.check_removed_settings({old: "x"})


def test_a_renamed_setting_stops_the_import():
    r = _import_paths(V4_DEVICE="cpu")
    assert r.returncode != 0 and "V4_DEVICE 已改名為 SEARCH_DEVICE" in r.stderr, r.stderr[-300:]
    r = _import_paths(V4_PLANNER_EXTRA="")             # compose passes empty values too
    assert r.returncode != 0 and "PLANNER_EXTRA" in r.stderr, r.stderr[-300:]


def test_search_backend_and_unknown_v4_names_refuse():
    r = _import_paths(SEARCH_BACKEND="legacy")
    assert r.returncode != 0 and "SEARCH_BACKEND 已移除" in r.stderr, r.stderr[-300:]
    with raises(ValueError, match="V4_SOMETHING 已移除"):
        paths.check_removed_settings({"V4_SOMETHING": "1"})


def test_planner_off_refuses():
    """PLANNER=off (-all: no nccu-ollama, the search ran on the raw sentence) is gone: the planner is
    always called, and a failed planner is a busy error (2026/12/07)."""
    for value in ("off", "on", ""):
        r = _import_paths(PLANNER=value)
        assert r.returncode != 0 and "PLANNER 已移除" in r.stderr and "PLANNER_BASE_URL" in r.stderr, \
            (value, r.stderr[-300:])


def test_every_problem_is_listed_at_once():
    msg = ""
    try:
        paths.check_removed_settings({"V4_DEVICE": "cpu", "V4_RERANK": "off", "SEARCH_BACKEND": "v4"})
    except ValueError as e:
        msg = str(e)
    assert "SEARCH_DEVICE" in msg and "SEARCH_RERANK" in msg and "SEARCH_BACKEND" in msg, msg


def test_settings_without_effect_only_warn():
    r = _import_paths(USE_SQLITE="false", EMBED_DEVICE="cpu", RRF_K="60", RRF_CANDIDATES="50")
    assert r.returncode == 0 and r.stdout.strip() == "started", r.stderr[-300:]
    assert "USE_SQLITE, EMBED_DEVICE, RRF_K, RRF_CANDIDATES" in r.stderr, r.stderr[-300:]
    assert paths.check_removed_settings({"PLANNER_MODEL": "m", "SEARCH_DEVICE": "cpu"}) == []


if __name__ == "__main__":
    run(globals())
