"""Per-request context carried into every log line, and the hashing used instead of raw text.

The values live in contextvars, so they follow the request into asyncio tasks
(create_task copies the context) and into asyncio.to_thread. A plain threading.Thread
does not inherit them; start such threads with copy_context().run (see harness).

Privacy rule: questions and session ids are never logged as text. hash_text gives a short
stable digest, enough to see that two failures came from the same question.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from contextvars import ContextVar
from urllib.parse import quote, quote_plus

request_id: ContextVar[str | None] = ContextVar("request_id", default=None)
# Strings of this request that must never be written out (question, session id, Moodle
# credentials). Only kept in memory; redact() replaces them in every log line and error
# report, because exception messages and tracebacks can carry them verbatim.
_secrets: ContextVar[tuple[str, ...]] = ContextVar("secrets", default=())
session_hash: ContextVar[str | None] = ContextVar("session_hash", default=None)
route: ContextVar[str | None] = ContextVar("route", default=None)
# Which planner endpoint answered this request (primary, fallback, failed) and why not the primary
# (ok, cooldown, busy, timeout, http_<code>, ...). Set by course_search.planner_route; no host name.
planner_route: ContextVar[str | None] = ContextVar("planner_route", default=None)
planner_reason: ContextVar[str | None] = ContextVar("planner_reason", default=None)

# What we accept from X-Request-ID (nginx sends its own $request_id, 32 hex characters).
# Anything else is replaced, so a client cannot write arbitrary text into the logs.
_REQUEST_ID = re.compile(r"^[A-Za-z0-9-]{8,64}$")
_SPACES = re.compile(r"\s+")


def new_request_id() -> str:
    return uuid.uuid4().hex


def valid_request_id(value: str | None) -> bool:
    return bool(value) and bool(_REQUEST_ID.match(value))


def hash_text(text: str | None, length: int = 12) -> str | None:
    """sha256 of the text with whitespace collapsed and case folded; None for empty input."""
    if not text:
        return None
    normalized = _SPACES.sub(" ", text).strip().casefold()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:length]


def question_fields(question: str | None) -> dict:
    """The only things logged about a question: a digest and the length."""
    return {"question_hash": hash_text(question), "question_len": len(question or "")}


def set_session(session_id: str | None) -> None:
    session_hash.set(hash_text(session_id) if session_id else None)
    add_secret(session_id)


# Shorter values occur by chance and would mangle unrelated text. A value with Chinese,
# Japanese or Korean characters counts from 3 (微積分 is a whole question): the question is
# only logged as a hash, so redacting a few unrelated characters is the cheaper mistake.
_MIN_SECRET_LEN = 4
_MIN_CJK_SECRET_LEN = 3
_CJK = re.compile("[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U0003134f]")


def _long_enough(value: str) -> bool:
    minimum = _MIN_CJK_SECRET_LEN if _CJK.search(value) else _MIN_SECRET_LEN
    return len(value) >= minimum


def _escaped_forms(value: str) -> list[str]:
    """The value as written and as other code escapes it before we see the text: repr()
    (a KeyError's message, %r), json.dumps (an upstream JSON error body) and URL quoting
    (an HTTP client error carrying the URL). redact() matches plain substrings, so each
    form has to be listed."""
    forms = [value, repr(value)[1:-1], json.dumps(value, ensure_ascii=False)[1:-1],
             json.dumps(value)[1:-1], quote(value), quote(value, safe=""), quote_plus(value)]
    return list(dict.fromkeys(forms))


def add_secret(*values: str | None) -> None:
    """Register strings of the current request to be redacted from all output."""
    known = _secrets.get()
    new: list[str] = []
    for value in values:
        if not value or not _long_enough(value):
            continue
        new.extend(f for f in _escaped_forms(value) if f not in known and f not in new)
    if new:
        _secrets.set(known + tuple(new))


# scheme://[user]:password@host in connection strings (postgresql://, redis://, ...). The
# password runs to the last @ before any ? or #, so passwords containing @ or / are covered;
# the user may be empty. Not a password: digits followed by /, ?, # or the end (a port, as in
# https://host:8000/api?email=a@b.com), or anything after a ? or #. After the @ comes the host,
# then / : ? # or the end. Limit: a password containing ?, # or whitespace is not matched
# (it ends the match early); deploy.sh writes hex passwords and Gmail app passwords are
# letters only, so ours never do.
_DSN_PASSWORD = re.compile(
    r"(\b[a-z][a-z0-9+.-]*://[^/:@\s?#]*:)(?!\d+(?:[/?#\s]|$))[^\s?#]*@(?=[^@\s/?#]*(?:[/:?#\s]|$))",
    re.IGNORECASE)


def redact(text: str) -> str:
    """Remove this request's secrets and any DSN password from a plain (unescaped) string.

    Apply it to values before they are serialised: once json.dumps has escaped quotes,
    backslashes, newlines or non-ASCII characters, a secret no longer matches.
    """
    for secret in sorted(_secrets.get(), key=len, reverse=True):
        text = text.replace(secret, "<redacted>")
    return _DSN_PASSWORD.sub(r"\1***@", text)


def redact_obj(value):
    """redact() every string inside dicts, lists and tuples (keys too); other values unchanged."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {redact_obj(k) if isinstance(k, str) else k: redact_obj(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(redact_obj(v) for v in value)
    return value


def current() -> dict:
    """The context fields that are set, for log records and error reports."""
    fields = {"request_id": request_id.get(), "session_hash": session_hash.get(), "route": route.get(),
              "planner_route": planner_route.get(), "planner_reason": planner_reason.get()}
    return {k: v for k, v in fields.items() if v}
