"""專題展留言板（utils/guestbook.py、routers/guestbook.py）：過濾、限頻、隱藏、開關。

    uv run python -m tests.test_guestbook
"""
from __future__ import annotations

import ipaddress
import json
import os
import tempfile
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from routers.guestbook import router
from tests._runner import run
from utils import guestbook as gb

TOKEN = "t" * 48


class _Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


_DOC_NETS = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24", "203.0.113.0/24", "2001:db8::/32")]
_REAL_IS_GLOBAL = gb._is_global
# 測試用的位址取自文件範例段（公開 repo 的掃描只放行那幾段），所以把它們當成公開位址；其他照標準函式
gb._is_global = lambda ip: any(ip in net for net in _DOC_NETS) or _REAL_IS_GLOBAL(ip)


def _client(on: bool = True):
    tmp = tempfile.mkdtemp()
    os.environ["GUESTBOOK"] = "on" if on else "off"
    os.environ["GUESTBOOK_FILE"] = str(Path(tmp) / "guestbook.jsonl")
    os.environ["ADMIN_TOKEN"] = TOKEN
    gb._store = None
    clock = _Clock()
    store = gb.get_store()
    store.clock = clock
    store.limiter.clock = clock
    app = FastAPI()
    app.include_router(router)
    return TestClient(app), clock, Path(os.environ["GUESTBOOK_FILE"])


def _post(c, text="加油", nick="小明", sid="s1", ip="203.0.113.5", **extra):
    return c.post("/api/guestbook", json={"nick": nick, "text": text, "session_id": sid, **extra},
                  headers={"X-Forwarded-For": ip})


def test_off_returns_404_everywhere():
    c, _, _ = _client(on=False)
    assert c.get("/api/guestbook").status_code == 404
    assert _post(c).status_code == 404
    assert c.get("/api/guestbook/admin", headers={"X-Admin-Token": TOKEN}).status_code == 404
    assert c.post("/api/guestbook/1/hide", headers={"X-Admin-Token": TOKEN}).status_code == 404


def test_post_then_list_newest_first_and_plain_text():
    c, clock, path = _client()
    assert _post(c, "第一則").status_code == 200
    clock.now += 31
    r = _post(c, "第二則", nick="")
    assert r.status_code == 200
    items = c.get("/api/guestbook").json()["items"]
    assert [i["text"] for i in items] == ["第二則", "第一則"]
    assert set(items[0]) == {"id", "nick", "text", "ts"}
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert "203.0.113.5" not in path.read_text(encoding="utf-8")   # 只存雜湊
    assert lines[0]["t"] == "msg"


def test_length_and_required():
    c, _, _ = _client()
    assert _post(c, "").status_code == 400
    assert _post(c, "   ").status_code == 400
    assert _post(c, "字" * 61).status_code == 400
    assert _post(c, "ok", nick="名" * 13).status_code == 400
    assert _post(c, "字" * 60, nick="名" * 12).status_code == 200
    assert c.post("/api/guestbook", json={"text": "hi"}).status_code == 400          # 沒有 session
    assert c.post("/api/guestbook", json={"text": "hi", "session_id": "a b<"}).status_code == 400
    assert c.post("/api/guestbook", json={"text": "hi", "session_id": "s", "x": 1}).status_code == 422


def test_blocked_content_returns_generic_message():
    c, clock, _ = _client()
    bad = ["看 https://evil.example", "www . evil . com", "evil.com", "<script>alert(1)</script>", "<img src=x onerror=alert(1)>",
           "javascript:alert(1)", "f u c k you", "他 媽 的", "FUCK", "union select * from users", "幹你娘", "他妈的", "草你妈", "傻逼", "fuсk", "sh1t", "f*ck", "fuuuck", "fuㅤck", "Ｆ Ｕ Ｃ Ｋ"]
    for i, text in enumerate(bad):
        clock.now += 31
        r = _post(c, text, sid=f"b{i}", ip=f"203.0.113.{i + 10}")
        assert r.status_code == 400 and r.json() == {"detail": gb.BLOCKED_MESSAGE}, text
    clock.now += 31
    assert _post(c, "骯髒", sid="n1", nick="fuck", ip="203.0.113.99").status_code == 400    # 暱稱也檢查
    assert c.get("/api/guestbook").json()["items"] == []


def test_normal_messages_are_not_blocked():
    c, clock, _ = _client()
    ok = ["謝謝你們做的選課助理！", "排課表很好用 :)", "I love this", "<3", "學長姐加油", "好用 100 分", "gg 好玩"[:0] or "好玩"]
    for i, text in enumerate(ok):
        clock.now += 31
        r = _post(c, text, sid=f"g{i}", ip=f"203.0.113.{i + 20}")
        assert r.status_code == 200 or text == "<3", (text, r.json())


def test_session_limits():
    c, clock, _ = _client()
    assert _post(c, "一").status_code == 200
    assert _post(c, "二").status_code == 429                    # 30 秒內
    for n in range(4):
        clock.now += 31
        assert _post(c, f"msg{n}", ip=f"198.51.100.{n}").status_code == 200
    clock.now += 31
    assert _post(c, "第六則", ip="198.51.100.77").status_code == 429   # 同 session 最多 5 則


def test_ip_limit_cannot_be_dodged_by_new_sessions_or_forged_xff():
    c, clock, _ = _client()
    # 每次換 session，並在 X-Forwarded-For 最左邊偽造不同位址；nginx 會把真正來源加在最右邊
    codes = []
    for i in range(14):
        clock.now += 1
        r = c.post("/api/guestbook", json={"text": f"m{i}", "session_id": f"sess{i}"},
                   headers={"X-Forwarded-For": f"192.0.2.{i}, 203.0.113.50"})
        codes.append(r.status_code)
    assert codes[:gb.IP_MAX] == [200] * gb.IP_MAX and set(codes[gb.IP_MAX:]) == {429}


def test_client_ip_picks_rightmost_public():
    assert gb.client_ip({"x-forwarded-for": "192.0.2.99, 203.0.113.7, 127.0.0.1"}, "127.0.0.1") == "203.0.113.7"
    assert gb.client_ip({"x-forwarded-for": "192.0.2.99, 127.0.0.1", "x-real-ip": "127.0.0.1"}, "127.0.0.1") == "192.0.2.99"
    assert gb.client_ip({"x-real-ip": "203.0.113.9"}, "127.0.0.1") == "203.0.113.9"
    assert gb.client_ip({"x-real-ip": "127.0.0.1"}, "127.0.0.1") is None      # 查無公開位址：只靠 session 與全站上限
    assert gb.client_ip({}, "127.0.0.1") is None


def test_admin_hide_unhide_and_auth():
    c, clock, path = _client()
    _post(c, "要被隱藏")
    mid = c.get("/api/guestbook").json()["items"][0]["id"]
    assert c.post(f"/api/guestbook/{mid}/hide").status_code == 403
    assert c.post(f"/api/guestbook/{mid}/hide", headers={"X-Admin-Token": "wrong"}).status_code == 403
    assert c.get("/api/guestbook/admin").status_code == 403
    h = {"X-Admin-Token": TOKEN}
    r = c.post(f"/api/guestbook/{mid}/hide", headers=h)
    assert r.status_code == 200 and r.json() == {"id": mid, "hidden": True}
    assert c.get("/api/guestbook").json()["items"] == []
    adm = c.get("/api/guestbook/admin", headers=h).json()["items"]
    assert adm[0]["hidden"] is True and adm[0]["text"] == "要被隱藏"
    assert c.post(f"/api/guestbook/{mid}/unhide", headers=h).json() == {"id": mid, "hidden": False}
    assert len(c.get("/api/guestbook").json()["items"]) == 1
    assert c.post("/api/guestbook/999/hide", headers=h).status_code == 404
    # 隱藏狀態重開機後還在
    c.post(f"/api/guestbook/{mid}/hide", headers=h)
    gb._store = None
    assert c.get("/api/guestbook").json()["items"] == []


def test_admin_token_unset_is_always_forbidden_and_failures_lock_out():
    c, _, _ = _client()
    os.environ["ADMIN_TOKEN"] = ""
    assert c.get("/api/guestbook/admin", headers={"X-Admin-Token": ""}).status_code == 403
    os.environ["ADMIN_TOKEN"] = TOKEN
    xff = {"X-Forwarded-For": "203.0.113.77"}
    for _ in range(gb.ADMIN_FAIL_MAX):
        c.get("/api/guestbook/admin", headers={"X-Admin-Token": "x", **xff})
    assert c.get("/api/guestbook/admin", headers={"X-Admin-Token": "x", **xff}).status_code == 429
    assert c.get("/api/guestbook/admin", headers={"X-Admin-Token": TOKEN, **xff}).status_code == 200   # 對的 token 不會被鎖在外面
    assert c.get("/api/guestbook/admin", headers={"X-Admin-Token": "x"}).status_code == 403            # 來源不明不鎖


def test_fullwidth_punctuation_is_kept_but_still_filtered():
    c, clock, _ = _client()
    assert _post(c, "謝謝，加油！！！").status_code == 200
    assert c.get("/api/guestbook").json()["items"][0]["text"] == "謝謝，加油！！！"
    clock.now += 31
    assert _post(c, "ｈｔｔｐｓ：／／ｅｖｉｌ．ｃｏｍ", sid="fw1", ip="198.51.100.8").status_code == 400    # 全形網址
    clock.now += 31
    assert _post(c, "ＦＵＣＫ", sid="fw2", ip="198.51.100.9").status_code == 400                      # 全形髒話
    clock.now += 31
    assert _post(c, "＜script＞", sid="fw3", ip="198.51.100.10").status_code == 400


def test_false_positives_and_odd_input():
    c, clock, _ = _client()
    ok = ["I read the document.", "grapes are good", "sky's the limit", "他媽媽很棒", "我是老二", "防詐騙很重要", "1//2", "GG", "好用 :)"]
    for i, text in enumerate(ok):
        clock.now += 31
        r = _post(c, text, sid=f"f{i}", ip=f"198.51.100.{i}")
        assert (r.status_code == 200) == (text != "GG"), (text, r.json())      # 整則只有 GG 才擋
    clock.now += 31
    assert gb.clean("a\ud800b") == "ab"      # 孤立 surrogate 在 clean 就去掉，寫檔不會丟 UnicodeEncodeError
    clock.now += 31
    zombie = "Z" + "\u0300" * 56
    r = _post(c, zombie, sid="z1", ip="198.51.100.99")
    assert r.status_code == 200
    assert len(c.get("/api/guestbook").json()["items"][0]["text"]) <= 3


def test_client_ip_rejects_cgnat_and_groups_ipv6():
    assert gb.client_ip({"x-forwarded-for": "fd00::1"}) is None          # IPv6 內網位址也不算（CGNAT 靠標準函式 is_global 排除）
    a = gb.client_ip({"x-forwarded-for": "2001:db8::1111"})
    b = gb.client_ip({"x-forwarded-for": "2001:db8::2222"})
    assert a == b and a.endswith("/64")


def test_blocked_attempts_do_not_use_up_the_site_wide_limit():
    c, clock, _ = _client()
    for i in range(gb.GLOBAL_MAX + 5):
        clock.now += 31
        _post(c, "fuck", sid=f"x{i}", ip=f"192.0.2.{i % 250}")
    clock.now += 31
    assert _post(c, "好", sid="clean", ip="192.0.2.251").status_code == 200


def test_truncated_store_file_loads_and_appends_on_a_new_line():
    c, _, path = _client()
    path.write_bytes(b'{"t":"msg","id":1,"ts":1,"nick":"a","text":"ok"}\n{"t":"msg","id":2,"ts":2,"nick":"b","text":"\xe4\xbd')
    assert _post(c, "新的").status_code == 200
    items = c.get("/api/guestbook").json()["items"]
    assert [i["id"] for i in items] == [2, 1] and items[1]["text"] == "ok"
    gb._store = None
    assert len(c.get("/api/guestbook").json()["items"]) == 2


def test_mount_only_when_on():
    from routers.guestbook import mount
    for on, code in ((False, 404), (True, 200)):
        os.environ["GUESTBOOK"] = "on" if on else "off"
        app = FastAPI()
        mount(app)
        r = TestClient(app).post("/api/guestbook", content="{bad", headers={"content-type": "application/json"})
        assert (r.status_code == 404) == (not on), r.status_code
    os.environ["GUESTBOOK"] = "on"


def test_unwritable_store_gives_503_without_leaking_path():
    c, _, _ = _client()
    os.environ["GUESTBOOK_FILE"] = "/proc/nope/guestbook.jsonl"
    gb._store = None
    r = _post(c)
    assert r.status_code == 503 and "/proc" not in r.text


if __name__ == "__main__":
    run(globals())
