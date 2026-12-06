"""One JSON object per log line, to stdout and optionally to a daily-rotated file.

setup_logging() must run before anything logs: app.py calls it on its first line, so
the lifespan's startup messages (device choice, CPU fallback preload) are not lost the
way they were when logging was only configured once main.py got imported.

Fields: ts, level, logger, msg, the request context (request_id, session_hash, route),
anything passed with extra=..., and exc_type / traceback for exceptions.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import traceback
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler

from observability import context

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_DIR = os.getenv("LOG_DIR", "")
LOG_RETENTION_DAYS = int(os.getenv("LOG_RETENTION_DAYS", "14"))

# Chatty third-party loggers: httpx logs every request to the Brain Agent's model at INFO.
_QUIET = ("httpx", "httpx2", "httpcore", "urllib3", "openai", "sentence_transformers")

# Attributes every LogRecord has; anything else on a record came from extra=...
_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime", "taskName"}

# Fields this code fills in itself (never user text). They stay as they are: a question that
# reads "INFO" or "/api/ask" must not turn the level or the route of its lines into <redacted>,
# or filters and alerts on them would miss those lines. msg, traceback and other extras are
# redacted.
_FIXED = {"ts", "level", "logger", "request_id", "session_hash", "route", "method", "status",
          "duration_ms", "sse_events", "disconnected", "stream", "question_hash", "question_len", "exc_type"}

_configured = False


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        out.update(context.current())
        for key, value in vars(record).items():
            if key not in _STANDARD and not key.startswith("_"):
                out[key] = value
        if record.exc_info and record.exc_info[0] is not None:
            out["exc_type"] = record.exc_info[0].__name__
            out["traceback"] = "".join(traceback.format_exception(*record.exc_info))
        # Redact the plain values, then serialise: after json.dumps a secret with quotes,
        # backslashes, newlines or tabs is escaped and would no longer match. Values that are
        # not strings are stringified first (default=str would do it after the redaction).
        plain = json.loads(json.dumps(out, ensure_ascii=False, default=str))
        safe = {k: v if k in _FIXED else context.redact_obj(v) for k, v in plain.items()}
        return json.dumps(safe, ensure_ascii=False)


def _file_handler(directory: str) -> logging.Handler | None:
    try:
        os.makedirs(directory, exist_ok=True)
        return TimedRotatingFileHandler(os.path.join(directory, "app.jsonl"), when="midnight",
                                        backupCount=LOG_RETENTION_DAYS, encoding="utf-8")
    except OSError as e:   # a read-only or missing mount must not stop the service
        print(f"logging: cannot write to LOG_DIR={directory!r}: {e}", file=sys.stderr)
        return None


def setup_logging() -> None:
    """Idempotent: app.py and main.py both call it."""
    global _configured
    if _configured:
        return
    formatter = JsonFormatter()
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if LOG_DIR:
        fh = _file_handler(LOG_DIR)
        if fh is not None:
            handlers.append(fh)
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in handlers:
        h.setFormatter(formatter)
        root.addHandler(h)
    root.setLevel(LOG_LEVEL)
    for name in _QUIET:
        logging.getLogger(name).setLevel(logging.WARNING)
    # uvicorn: its error log goes through root (JSON); its access log is off, because it
    # prints the full URL and /api/ask carries the question in the query string. The
    # middleware writes the access line instead.
    for name in ("uvicorn", "uvicorn.error"):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.propagate = True
    logging.getLogger("uvicorn.access").disabled = True
    logging.captureWarnings(True)
    _configured = True
