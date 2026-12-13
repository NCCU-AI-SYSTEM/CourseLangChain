"""專題展留言板的 HTTP 介面（GUESTBOOK=on 才有；off 時全部 404）。

移除：刪掉這個檔案、utils/guestbook.py、tests/test_guestbook.py，以及 app.py 裡的 mount_guestbook 兩行。
"""
from __future__ import annotations

import hmac
import logging
import os

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from utils import guestbook as gb

logger = logging.getLogger(__name__)


def _require_enabled() -> None:
    if not gb.enabled():
        raise HTTPException(status_code=404, detail="Not Found")


router = APIRouter(prefix="/api/guestbook", dependencies=[Depends(_require_enabled)])


def _peer(request: Request) -> str | None:
    return request.client.host if request.client else None


def require_admin(request: Request) -> None:
    """X-Admin-Token 對 env ADMIN_TOKEN。ADMIN_TOKEN 沒設一律 403；同一 IP 失敗太多次回 429。
    之後可換成 utils/admin_auth.require_admin（admin 那邊的同規格版本）。"""
    expected = os.getenv("ADMIN_TOKEN", "")
    given = request.headers.get("x-admin-token", "")
    if expected and hmac.compare_digest(expected.encode(), given.encode("utf-8", "ignore")):
        return   # 正確的 token 永遠放行：展場同一個出口 IP 的人亂猜，不能把管理員鎖在外面
    limiter = gb.get_store().limiter
    ip = gb.client_ip(request.headers, _peer(request))
    if limiter.admin_blocked(ip):
        raise HTTPException(status_code=429, detail="Too Many Requests")
    limiter.admin_fail(ip)
    raise HTTPException(status_code=403, detail="Forbidden")


class Post(BaseModel):
    model_config = ConfigDict(extra="forbid")
    nick: str | None = Field(default=None, max_length=100)
    text: str = Field(default="", max_length=300)
    session_id: str | None = Field(default=None, max_length=100)


def _json(payload: dict, status: int = 200) -> JSONResponse:
    return JSONResponse(payload, status_code=status, headers={"Cache-Control": "no-store"})


@router.get("")
def list_messages():
    try:
        return _json({"items": [e.public() for e in gb.get_store().visible()]})
    except gb.StoreError:
        return _json({"detail": "暫時無法讀取"}, 503)


@router.post("")
def post_message(body: Post, request: Request):
    if not gb.valid_session_id(body.session_id):
        return _json({"detail": "請重新整理頁面後再試"}, 400)
    nick = gb.clean(body.nick)
    text = gb.clean(body.text)
    if not text:
        return _json({"detail": "請輸入留言"}, 400)
    if len(nick) > gb.NICK_MAX or len(text) > gb.TEXT_MAX:
        return _json({"detail": f"暱稱最多 {gb.NICK_MAX} 字，留言最多 {gb.TEXT_MAX} 字"}, 400)
    store = gb.get_store()
    ip = gb.client_ip(request.headers, _peer(request))
    try:
        store.check_post(body.session_id, ip)
    except gb.RateLimited as e:
        return _json({"detail": e.message}, 429)
    except gb.StoreError:
        return _json({"detail": "留言暫時無法儲存，請稍後再試"}, 503)
    if gb.is_blocked(text) or gb.is_blocked(nick):
        return _json({"detail": gb.BLOCKED_MESSAGE}, 400)
    try:
        entry = store.add(nick=nick, text=text, session_id=body.session_id, ip=ip)
    except gb.RateLimited as e:
        return _json({"detail": e.message}, 429)
    except gb.StoreError:
        return _json({"detail": "留言暫時無法儲存，請稍後再試"}, 503)
    return _json({"ok": True, "id": entry.id})


@router.get("/admin", dependencies=[Depends(require_admin)])
def list_all(limit: int = Query(200, ge=1, le=1000)):
    try:
        return _json({"items": [e.admin() for e in gb.get_store().all(limit)]})
    except gb.StoreError:
        return _json({"detail": "暫時無法讀取"}, 503)


def _set_hidden(entry_id: int, hidden: bool):
    try:
        entry = gb.get_store().set_hidden(entry_id, hidden)
    except gb.StoreError:
        return _json({"detail": "暫時無法儲存"}, 503)
    if entry is None:
        raise HTTPException(status_code=404, detail="Not Found")
    return _json({"id": entry.id, "hidden": entry.hidden})


@router.post("/{entry_id}/hide", dependencies=[Depends(require_admin)])
def hide(entry_id: int):
    return _set_hidden(entry_id, True)


@router.post("/{entry_id}/unhide", dependencies=[Depends(require_admin)])
def unhide(entry_id: int):
    return _set_hidden(entry_id, False)


def mount(app: FastAPI) -> None:
    """GUESTBOOK=on 時才掛上路由。off 時連路由都沒有，任何請求（含壞掉的 JSON）都是一般的 404。"""
    if gb.enabled():
        app.include_router(router)
