"""Logging and error reporting for the service. See docs in each module.

    import observability
    observability.setup()      # first thing in app.py / main.py

- JSON log lines with the request id (logging_setup, context)
- request id, request context and access log (middleware)
- Brain Agent tool and model timing (agent_callback)
- GlitchTip error reports when SENTRY_DSN is set (sentry_setup)
"""
from __future__ import annotations

from observability.logging_setup import setup_logging
from observability.sentry_setup import setup_sentry


def setup() -> None:
    setup_logging()
    setup_sentry()
