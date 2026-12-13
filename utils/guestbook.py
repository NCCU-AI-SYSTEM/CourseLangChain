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
GLOBAL_MAX = 60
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
    return bool(session_id) and bool(_SESSION_RE.fullmatch(session_id or ""))


_SALT = os.urandom(16)   # 每次啟動不同：log 裡的雜湊只用來看同一人，不能離線還原 IP


def _digest(value: str) -> str:
    return hashlib.sha256(_SALT + value.encode("utf-8")).hexdigest()[:12]


# ── 內容過濾 ─────────────────────────────────────────────────────────────────

_URL_RE = re.compile(
    r"(https?:|ftp:|www\s*\.|"
    r"\b[a-z0-9\-]+\s*(\.|。|．|dot)\s*(com|net|org|edu|gov|io|tw|cn|co|cc|xyz|top|info|link|ly|gl|app|dev|ai|jp|kr|ru)\b|"
    r"line\.me|t\.me|bit\.ly)",
    re.IGNORECASE,
)
_ATTACK_RE = re.compile(
    r"(<\s*/?\s*[a-z!?]|javascript\s*:|data\s*:\s*text|on(error|load|click|mouseover)\s*=|"
    r"union\s+select|drop\s+table|insert\s+into|or\s+1\s*=\s*1|;\s*--|\$\{|\{\{|&#|&lt|&gt|"
    r"\.\./|etc/passwd|<\?php|eval\s*\(|alert\s*\()",
    re.IGNORECASE,
)
# 中文：去掉空白與標點後用子字串比對（所以 他 媽 的、他.媽.的 也擋得到）。含簡體。
_ZH_WORDS = (
    "幹你", "幹妳", "幹他", "幹死", "幹爆", "幹林", "干你", "靠北", "靠杯", "靠腰", "操你", "操妳", "草你", "草泥馬", "草泥马",
    "肏你", "他媽的", "她媽的", "他妈的", "她妈的", "媽的", "妈的", "三小", "啥小", "白癡", "白痴", "智障", "腦殘", "脑残", "低能兒",
    "去死", "死全家", "王八", "雞掰", "機掰", "雞巴", "机掰", "鸡巴", "機八", "賤人", "賤貨", "贱人", "贱货", "畜生", "混蛋", "狗屎",
    "屁眼", "傻逼", "傻屄", "殺了你", "杀了你", "殺光", "杀光", "炸彈", "炸弹", "恐怖攻擊", "恐怖攻击", "強姦", "强奸", "強暴", "强暴",
    "約砲", "约炮", "做愛", "做爱", "色情", "援交", "支那", "死肥豬", "北七", "nmsl", "ㄍㄢ", "ㄈㄏ", "艹你", "操你妈", "操你媽",
)
# 英文：容易誤傷正常詞，只在「整個單字相同」時才擋。字母重複與常見字形替換（f*ck、sh1t、Cyrillic 同形字）先處理過
_EN_TOKENS = {
    "fck", "fuk", "fvck", "phuck", "fuc", "shit", "bitch", "bitches", "dick", "cunt", "pussy", "slut", "whore", "nigger", "nigga",
    "faggot", "fag", "retard", "retarded", "bastard", "wtf", "stfu", "kys", "cnm", "porn", "rape", "nazi", "hitler", "suicide",
    "bomb", "terrorist", "idiot", "stupid", "moron", "damn", "crap", "piss", "cock", "tits", "sex", "fuck", "fucker", "fucking",
    "asshole", "ass", "gg", "87", "nmsl",
}
# 長而不易誤傷的英文髒話：去掉空白標點後用子字串比對（f u c k、fu.ck）
_EN_SUBSTR = ("fuck", "shit", "bitch", "asshole", "cunt", "nigger", "faggot", "motherf", "killyourself", "phuck")
_ZH_EXACT = {"屌", "婊", "肏", "87"}
_LOOKALIKE = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "һ": "h",
    "ο": "o", "ν": "v", "ι": "i", "α": "a", "ε": "e",
})
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "$": "s", "@": "a", "!": "i", "|": "i"})
_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_CONTROL_RE = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f-\x9f\u00ad\u061c\u115f\u1160\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f"
    "\u3164\ufe00-\ufe0f\ufeff\U000e0000-\U000e007f]"
)
_MARK_LIMIT = 2


def _dedup(value: str) -> str:
    return re.sub(r"(.)\1+", r"\1", value)


def clean(value: str | None) -> str:
    """去控制字元與零寬字元、孤立的 surrogate，換行與連續空白併成一個空格，連續超過 2 個的組合記號只留 2 個，前後去空白。
    不做 NFKC：全形標點（，！）要照原樣顯示；比對髒話與網址時 is_blocked 自己會先轉 NFKC。"""
    text = (value or "").encode("utf-8", "ignore").decode("utf-8")
    text = _CONTROL_RE.sub("", text)
    out: list[str] = []
    marks = 0
    for ch in text:
        if unicodedata.category(ch) in ("Mn", "Me"):
            marks += 1
            if marks > _MARK_LIMIT:
                continue
        else:
            marks = 0
        out.append(ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def is_blocked(text: str) -> bool:
    """網址、HTML 或攻擊字串、髒話。text 是 clean() 之後的字串。"""
    if not text:
        return False
    text = _CONTROL_RE.sub("", unicodedata.normalize("NFKC", text))   # 全形字、相容字元與隱形填充字先還原再比對
    if _URL_RE.search(text) or _ATTACK_RE.search(text):
        return True
    lowered = text.lower().translate(_LOOKALIKE)
    squashed = _STRIP_RE.sub("", lowered)
    if not squashed:
        return False
    if squashed in _ZH_EXACT or any(w in squashed for w in _ZH_WORDS):
        return True
    for variant in (lowered, lowered.translate(_LEET)):
        flat = _STRIP_RE.sub("", variant)
        flat_dedup = _dedup(flat)
        if any(w in flat or _dedup(w) in flat_dedup for w in _EN_SUBSTR):
            return True
        tokens = re.findall(r"[a-z0-9]+", variant)
        for tok in tokens:
            if tok in _EN_TOKENS or _dedup(tok) in _EN_TOKENS:
                return True
        # 星號與符號被當成分隔：f*ck、s.h.i.t 這種拆開的字，整則去掉符號後若剛好等於髒字也擋
        if flat in _EN_TOKENS or flat_dedup in _EN_TOKENS:
            return True
    return False


# ── 取得來源 IP ──────────────────────────────────────────────────────────────

def _is_global(ip) -> bool:
    """內網、loopback、CGNAT（100.64/10，Tailscale 也在這裡）、保留位址都不算公開。測試會換掉這個函式，
    讓文件用的範例位址（公開 repo 的掃描只放行那幾段）當成公開位址。"""
    return ip.is_global


def _is_public(addr: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        ip = ipaddress.ip_address(addr.strip())
    except ValueError:
        return None
    if not _is_global(ip):
        return None
    return ip


def _bucket(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str:
    """IPv6 用戶通常拿到整個 /64，換位址不該換額度，所以以 /64 當一個來源。"""
    if isinstance(ip, ipaddress.IPv6Address):
        return str(ipaddress.ip_network(f"{ip}/64", strict=False).network_address) + "/64"
    return str(ip)


def client_ip(headers, peer: str | None = None) -> str | None:
    """gateway 的 nginx 用 $proxy_add_x_forwarded_for：用戶端自己帶的 X-Forwarded-For 在左邊，
    每一層代理把它看到的來源加在右邊。偽造的值只會出現在左邊，所以取右邊數來第一個公開位址。
    找不到公開位址（本機測試，或前面的隧道沒有帶來源）回 None：這時只剩 session 與全站上限，
    不能把所有人歸成同一個 IP，否則十則留言就把整個展場擋掉。peer 目前不用，留著讓呼叫端好改。"""
    forwarded = [p for p in (headers.get("x-forwarded-for") or "").split(",") if p.strip()]
    for part in reversed(forwarded):
        ip = _is_public(part)
        if ip is not None:
            return _bucket(ip)
    real = _is_public(headers.get("x-real-ip") or "")
    return _bucket(real) if real is not None else None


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
        self.admin_lock = threading.Lock()

    @staticmethod
    def _trim(q: deque[float], now: float, window: float) -> None:
        while q and now - q[0] > window:
            q.popleft()

    def check_post(self, session_id: str, ip: str | None) -> None:
        """session 與 IP 的嘗試都算次數（被過濾擋下也算）；全站上限只算寫進去的（record_success），
        所以少數人亂送被擋的內容打不滿全站額度。"""
        now = self.clock()
        stamps = self.sessions.get(session_id, [])
        if stamps and now - stamps[-1] < SESSION_INTERVAL_SEC:
            raise RateLimited("留言太頻繁，請稍後再試")
        if len(stamps) >= SESSION_MAX:
            raise RateLimited("這個裝置的留言次數已達上限")
        ip_q = self.ips.get(ip) if ip else None
        if ip_q is not None:
            self._trim(ip_q, now, IP_WINDOW_SEC)
            if len(ip_q) >= IP_MAX:
                raise RateLimited("留言太頻繁，請稍後再試")
        self._trim(self.everyone, now, GLOBAL_WINDOW_SEC)
        if len(self.everyone) >= GLOBAL_MAX:
            raise RateLimited("現在留言的人很多，請稍後再試")
        self.sessions[session_id] = [*stamps, now]
        if ip:
            self.ips.setdefault(ip, deque()).append(now)
        self._prune(now)

    def record_success(self) -> None:
        self.everyone.append(self.clock())

    def _prune(self, now: float) -> None:
        if len(self.ips) > 2000:
            for key in [k for k, q in self.ips.items() if not q or now - q[-1] > IP_WINDOW_SEC]:
                del self.ips[key]
        if len(self.sessions) > 5000:
            self.sessions = {k: v for k, v in self.sessions.items() if v and now - v[-1] < 3600}

    def admin_blocked(self, ip: str | None) -> bool:
        if not ip:
            return False
        with self.admin_lock:
            q = self.admin_fails.get(ip)
            if not q:
                return False
            self._trim(q, self.clock(), ADMIN_FAIL_WINDOW_SEC)
            return len(q) >= ADMIN_FAIL_MAX

    def admin_fail(self, ip: str | None) -> None:
        if not ip:   # 來源不明時不鎖：token 是 48 位十六進位，暴力猜不現實，鎖了反而擋到自己人
            return
        with self.admin_lock:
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
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            self._loaded = True
            return
        except OSError as e:
            # 讀不到就下次再試；先別當成空的，否則新留言 id 會從 1 重來
            logger.error("guestbook: cannot read store (%s)", type(e).__name__)
            raise StoreError() from e
        self._loaded = True
        for line in raw.decode("utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(line)
                if rec.get("t") == "msg":
                    self.entries[int(rec["id"])] = Entry(int(rec["id"]), int(rec["ts"]), str(rec["nick"]), str(rec["text"]))
                elif rec.get("t") == "hide":
                    old = self.entries.get(int(rec["id"]))
                    if old is not None:
                        self.entries[old.id] = Entry(old.id, old.ts, old.nick, old.text, bool(rec["hidden"]))
            except (ValueError, KeyError, TypeError, AttributeError):
                continue

    def _append(self, rec: dict) -> None:
        line = json.dumps(rec, ensure_ascii=True) + "\n"   # ensure_ascii：檔案裡只有 ASCII，半行截斷不會切到多位元組字元
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a+b") as f:
                size = f.seek(0, os.SEEK_END)
                if size:
                    f.seek(size - 1)
                    if f.read(1) != b"\n":   # 上次寫到一半：先補換行，新紀錄才不會黏在壞行後面
                        f.write(b"\n")
                f.write(line.encode("ascii"))
        except OSError as e:
            logger.error("guestbook: cannot write store (%s)", type(e).__name__)
            raise StoreError() from e

    def add(self, *, nick: str, text: str, session_id: str, ip: str | None) -> Entry:
        with self.lock:
            self._load()
            if len(self.entries) >= STORE_MAX:
                raise RateLimited("留言板已滿")
            self.limiter.record_success()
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
