"""專題展留言板的儲存、內容過濾與限頻（展後整個檔案連同 routers/guestbook.py 刪掉即可移除）。

- 儲存：一行一個 JSON，追加寫入 GUESTBOOK_FILE（預設 $LOG_DIR/guestbook.jsonl，容器內 /logs/guestbook.jsonl）。
  兩種紀錄：msg（一則留言）與 hide（隱藏或取消隱藏）。啟動後第一次使用時整檔讀進記憶體。
- 內容一律當純文字：這裡不做 HTML 跳脫（前端只用文字插值），但拒絕網址、HTML 標籤與常見攻擊字串。
- 限頻：同一 session 兩則之間至少 30 秒、最多 5 則；同一 IP 與全站另有上限。被過濾擋下的嘗試也算次數，避免拿來試探過濾規則。
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import os
import re
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

NICK_MAX = 12
TEXT_MAX = 60
LIST_LIMIT = 50
STORE_MAX = 2000  # 檔案最多收這麼多則留言，避免被灌爆磁碟

SESSION_INTERVAL_SEC = 30
SESSION_MAX = 5
IP_WINDOW_SEC = 600
IP_MAX = 10
GLOBAL_WINDOW_SEC = 300
GLOBAL_MAX = 40
ADMIN_FAIL_WINDOW_SEC = 300
ADMIN_FAIL_MAX = 10

BLOCKED_MESSAGE = "這則留言無法顯示"

_SESSION_RE = re.compile(r"^[A-Za-z0-9_\-:.]{1,64}$")


def enabled() -> bool:
    return os.getenv("GUESTBOOK", "off").strip().lower() == "on"


def store_path() -> Path:
    explicit = os.getenv("GUESTBOOK_FILE", "").strip()
    if explicit:
        return Path(explicit)
    return Path(os.getenv("LOG_DIR", "").strip() or "logs") / "guestbook.jsonl"


def valid_session_id(session_id: str | None) -> bool:
    return bool(session_id) and bool(_SESSION_RE.match(session_id or ""))


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


# ── 內容過濾 ─────────────────────────────────────────────────────────────────

_URL_RE = re.compile(
    r"(https?:|ftp:|www\s*\.|//\w|"
    r"\b[a-z0-9\-]+\s*(\.|。|．|dot)\s*(com|net|org|edu|gov|io|tw|cn|me|co|cc|xyz|top|info|link|ly|gl|app|dev|ai|jp|kr|ru)\b|"
    r"line\.me|t\.me|bit\.ly)",
    re.IGNORECASE,
)
_ATTACK_RE = re.compile(
    r"(<\s*/?\s*[a-z!]|javascript\s*:|data\s*:\s*text|on(error|load|click|mouseover)\s*=|"
    r"union\s+select|drop\s+table|insert\s+into|or\s+1\s*=\s*1|;\s*--|\$\{|\{\{|&#|&lt|&gt|"
    r"\.\./|etc/passwd|<\?php|eval\s*\(|document\.|window\.|alert\s*\()",
    re.IGNORECASE,
)
# 先正規化（全形轉半形、小寫、去掉空白與標點）再比對，所以 f u c k、fu.ck 也擋得到
_BAD_WORDS = (
    # 中文
    "幹你", "幹妳", "幹他", "幹死", "幹爆", "靠北", "靠杯", "靠腰", "操你", "操妳", "肏", "他媽", "她媽", "他馬", "媽的",
    "三小", "啥小", "白癡", "白痴", "智障", "腦殘", "低能", "去死", "死全家", "死一死", "王八", "婊", "雞掰", "機掰", "雞巴",
    "機八", "屌", "懶叫", "老二", "賤人", "賤貨", "垃圾人", "廢物", "畜生", "混蛋", "狗屎", "屁眼", "幹林", "干你", "肏你",
    "殺了你", "殺光", "殺人", "炸彈", "炸學校", "恐怖攻擊", "自殺", "強姦", "強暴", "約砲", "做愛", "色情", "援交", "賭博",
    "詐騙", "毒品", "支那", "死肥豬", "俗辣", "北七", "87", "ㄍㄢ", "ㄈㄏ", "gg",
    # 英文
    "fuck", "fuk", "shit", "bitch", "asshole", "dick", "cunt", "pussy", "slut", "whore", "nigger", "nigga", "faggot", "fag",
    "retard", "bastard", "motherf", "wtf", "stfu", "kys", "killyourself", "kill you", "porn", "sex", "rape", "nazi", "hitler",
    "suicide", "bomb", "terror", "idiot", "stupid", "moron", "damn", "crap", "piss", "cock", "tits", "boob",
)
# 太短、容易誤傷正常詞的字串只在「整則留言去掉標點後恰好等於它」時才擋
_EXACT_ONLY = {"gg", "87", "sex", "dick", "cock", "tits", "boob", "damn", "crap", "piss", "bomb", "fag", "wtf", "屌", "婊", "肏"}
_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f​-‏‪-‮⁠﻿]")


def clean(value: str | None) -> str:
    """去控制字元與零寬字元，換行與連續空白併成一個空格，前後去空白。"""
    text = unicodedata.normalize("NFKC", value or "")
    text = _CONTROL_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def is_blocked(text: str) -> bool:
    """網址、HTML 或攻擊字串、髒話。text 是 clean() 之後的字串。"""
    if not text:
        return False
    if _URL_RE.search(text) or _ATTACK_RE.search(text):
        return True
    squashed = _STRIP_RE.sub("", text.lower())
    if not squashed:
        return False
    for word in _BAD_WORDS:
        if word in _EXACT_ONLY:
            if squashed == word:
                return True
        elif word in squashed:
            return True
    return False


# ── 取得來源 IP ──────────────────────────────────────────────────────────────

def _is_public(addr: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        ip = ipaddress.ip_address(addr.strip())
    except ValueError:
        return None
    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_reserved:
        return None
    return ip


def client_ip(headers, peer: str | None = None) -> str | None:
    """gateway 的 nginx 用 $proxy_add_x_forwarded_for：用戶端自己帶的 X-Forwarded-For 在左邊，
    每一層代理把它看到的來源加在右邊。偽造的值只會出現在左邊，所以取右邊數來第一個公開位址。
    找不到公開位址（本機測試，或前面的隧道沒有帶來源）回 None：這時只剩 session 與全站上限，
    不能把所有人歸成同一個 IP，否則十則留言就把整個展場擋掉。peer 目前不用，留著讓呼叫端好改。"""
    forwarded = [p for p in (headers.get("x-forwarded-for") or "").split(",") if p.strip()]
    for part in reversed(forwarded):
        ip = _is_public(part)
        if ip is not None:
            return str(ip)
    real = _is_public(headers.get("x-real-ip") or "")
    return str(real) if real is not None else None


# ── 限頻 ─────────────────────────────────────────────────────────────────────

class RateLimited(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class Limiter:
    """全部在 Store 的鎖內呼叫，不另外上鎖。"""

    def __init__(self, clock=time.time):
        self.clock = clock
        self.sessions: dict[str, list[float]] = {}
        self.ips: dict[str, deque[float]] = {}
        self.everyone: deque[float] = deque()
        self.admin_fails: dict[str, deque[float]] = {}

    @staticmethod
    def _trim(q: deque[float], now: float, window: float) -> None:
        while q and now - q[0] > window:
            q.popleft()

    def check_post(self, session_id: str, ip: str | None) -> None:
        now = self.clock()
        stamps = self.sessions.get(session_id, [])
        if stamps and now - stamps[-1] < SESSION_INTERVAL_SEC:
            raise RateLimited("留言太頻繁，請稍後再試")
        if len(stamps) >= SESSION_MAX:
            raise RateLimited("這個裝置的留言次數已達上限")
        ip_q = self.ips.setdefault(ip, deque()) if ip else None
        if ip_q is not None:
            self._trim(ip_q, now, IP_WINDOW_SEC)
            if len(ip_q) >= IP_MAX:
                raise RateLimited("留言太頻繁，請稍後再試")
        self._trim(self.everyone, now, GLOBAL_WINDOW_SEC)
        if len(self.everyone) >= GLOBAL_MAX:
            raise RateLimited("現在留言的人很多，請稍後再試")
        # 通過檢查就記一次（之後被過濾擋下也算）
        self.sessions[session_id] = [*stamps, now]
        if ip_q is not None:
            ip_q.append(now)
        self.everyone.append(now)
        self._prune(now)

    def _prune(self, now: float) -> None:
        if len(self.ips) > 5000:
            for key in [k for k, q in self.ips.items() if not q or now - q[-1] > IP_WINDOW_SEC]:
                del self.ips[key]
        if len(self.sessions) > 20000:
            self.sessions = {k: v for k, v in self.sessions.items() if v and now - v[-1] < 3600}

    def admin_blocked(self, ip: str | None) -> bool:
        now = self.clock()
        q = self.admin_fails.get(ip) if ip else None
        if not q:
            return False
        self._trim(q, now, ADMIN_FAIL_WINDOW_SEC)
        return len(q) >= ADMIN_FAIL_MAX

    def admin_fail(self, ip: str | None) -> None:
        if not ip:   # 來源不明時不鎖：token 是 48 位十六進位，暴力猜不現實，鎖了反而擋到自己人
            return
        now = self.clock()
        q = self.admin_fails.setdefault(ip, deque())
        self._trim(q, now, ADMIN_FAIL_WINDOW_SEC)
        q.append(now)
        if len(self.admin_fails) > 2000:
            for key in [k for k, v in self.admin_fails.items() if not v or now - v[-1] > ADMIN_FAIL_WINDOW_SEC]:
                del self.admin_fails[key]


# ── 儲存 ─────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Entry:
    id: int
    ts: int
    nick: str
    text: str
    hidden: bool = False

    def public(self) -> dict:
        return {"id": self.id, "nick": self.nick, "text": self.text, "ts": self.ts}

    def admin(self) -> dict:
        return {**self.public(), "hidden": self.hidden}


class StoreError(Exception):
    """檔案寫不進去。"""


class Store:
    def __init__(self, path: Path, clock=time.time):
        self.path = path
        self.clock = clock
        self.lock = threading.Lock()
        self.limiter = Limiter(clock)
        self.entries: dict[int, Entry] = {}
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return
        except OSError as e:
            logger.error("guestbook: cannot read store (%s)", type(e).__name__)
            return
        for line in lines:
            try:
                rec = json.loads(line)
                if rec.get("t") == "msg":
                    self.entries[int(rec["id"])] = Entry(int(rec["id"]), int(rec["ts"]), str(rec["nick"]), str(rec["text"]))
                elif rec.get("t") == "hide":
                    old = self.entries.get(int(rec["id"]))
                    if old is not None:
                        self.entries[old.id] = Entry(old.id, old.ts, old.nick, old.text, bool(rec["hidden"]))
            except (ValueError, KeyError, TypeError):
                continue

    def _append(self, rec: dict) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError as e:
            logger.error("guestbook: cannot write store (%s)", type(e).__name__)
            raise StoreError() from e

    def add(self, *, nick: str, text: str, session_id: str, ip: str | None) -> Entry:
        with self.lock:
            self._load()
            if len(self.entries) >= STORE_MAX:
                raise RateLimited("留言板已滿")
            entry = Entry(max(self.entries, default=0) + 1, int(self.clock()), nick, text)
            self._append({"t": "msg", "id": entry.id, "ts": entry.ts, "nick": nick, "text": text,
                          "session": _digest(session_id), "ip": _digest(ip or "-")})
            self.entries[entry.id] = entry
            return entry

    def check_post(self, session_id: str, ip: str | None) -> None:
        with self.lock:
            self._load()
            self.limiter.check_post(session_id, ip)

    def visible(self, limit: int = LIST_LIMIT) -> list[Entry]:
        with self.lock:
            self._load()
            items = [e for e in self.entries.values() if not e.hidden]
        return sorted(items, key=lambda e: e.id, reverse=True)[:limit]

    def all(self, limit: int = 200) -> list[Entry]:
        with self.lock:
            self._load()
            items = list(self.entries.values())
        return sorted(items, key=lambda e: e.id, reverse=True)[:limit]

    def set_hidden(self, entry_id: int, hidden: bool) -> Entry | None:
        with self.lock:
            self._load()
            old = self.entries.get(entry_id)
            if old is None:
                return None
            self._append({"t": "hide", "id": entry_id, "hidden": hidden, "ts": int(self.clock())})
            new = Entry(old.id, old.ts, old.nick, old.text, hidden)
            self.entries[entry_id] = new
            return new


_store: Store | None = None
_store_lock = threading.Lock()


def get_store() -> Store:
    global _store
    path = store_path()
    with _store_lock:
        if _store is None or _store.path != path:
            _store = Store(path)
        return _store
