"""Ollama's view of the Brain model: is it loaded (/api/ps), and the native routes next to an OpenAI base URL.

Shared by the answer stream's warming line (agents/stream_progress.py) and the page-open warm-up
(utils/brain_warmup.py). Outside the agents package on purpose: importing that package builds the Brain.
Never raises; any failure is UNKNOWN.
"""
from __future__ import annotations

import asyncio
import logging

import httpx

logger = logging.getLogger(__name__)

_PS_TIMEOUT_SEC = 1.5
LOADED, COLD, UNKNOWN = "loaded", "cold", "unknown"


def native_url(base_url: str, path: str) -> str | None:
    """An Ollama native route (/api/ps, /api/generate) next to an OpenAI-compatible base URL (…/v1);
    None when the base is not one."""
    base = (base_url or "").strip().rstrip("/")
    if not base.endswith("/v1"):
        return None
    return base.removesuffix("/v1") + path


def ps_url(base_url: str) -> str | None:
    """Ollama's /api/ps next to an OpenAI-compatible base URL (…/v1); None when it is not one."""
    return native_url(base_url, "/api/ps")


def _same_model(a: str, b: str) -> bool:
    norm = lambda s: (s or "").strip().removesuffix(":latest")  # noqa: E731
    return bool(norm(a)) and norm(a) == norm(b)


_warned_mismatch = False


def model_state(payload: object, model: str) -> str:
    """LOADED when /api/ps lists the model, COLD only when it lists no model at all, UNKNOWN otherwise.

    A list with other names is UNKNOWN, not COLD: behind a proxy or with another tag spelling
    (gemma4:31b vs gemma4:31b-it-q4_K_M) every answer would otherwise claim the model is waking up."""
    global _warned_mismatch
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        return UNKNOWN
    models = [m for m in payload["models"] if isinstance(m, dict)]
    if not models:
        return COLD
    if any(_same_model(m.get("name", ""), model) or _same_model(m.get("model", ""), model) for m in models):
        return LOADED
    if not _warned_mismatch:
        _warned_mismatch = True
        logger.warning("brain state: /api/ps lists %d models, none named like OPENAI_MODEL; "
                       "the warming line and the page-open warm-up stay off", len(models))
    return UNKNOWN


async def brain_state(base_url: str, model: str | None, api_key: str | None = None) -> str:
    """Whether the Brain model is in memory. Never raises; the key goes only to the Brain's own endpoint."""
    url = ps_url(base_url)
    if not url or not model:
        return UNKNOWN
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        async with asyncio.timeout(_PS_TIMEOUT_SEC), httpx.AsyncClient(timeout=_PS_TIMEOUT_SEC) as client:
            resp = await client.get(url, headers=headers)
        if resp.status_code != 200:
            return UNKNOWN
        return model_state(resp.json(), model)
    except Exception as e:  # noqa: BLE001 - display only; the answer goes on
        logger.debug("brain state check failed (%s)", type(e).__name__)
        return UNKNOWN

