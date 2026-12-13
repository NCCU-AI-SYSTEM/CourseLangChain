"""邊生成邊顯示的送出閘門(STREAM_ANSWER=on 時,main._stream_events 每次 Brain 呼叫建一個)。

模型的 token 進來就 `feed()`,回傳這次可以送到畫面上的草稿文字(只會往後接,不會改已送出的)。
呼叫結束後照舊跑完整 L3(main._finalize_answer),最終答案整段送出、取代草稿;所以這裡只決定
「哪些字可以先讓人看到」,不決定最後的答案。

保證(tests/test_answer_stream.py 逐條驗證):

1. 工具呼叫寫成文字(V5)一個字都不送:去掉空白與看不見的字元後開頭是 `{`、``` 、`~` 或 `[` 就整次呼叫
   都不送;文中出現 ``` 行、`{"`、`"arguments"`、xxx_tool、`<think` 也立刻停送。每次都檢查新收到的字
   加上前面一段重疊,所以 JSON 被切在幾個 chunk 之間也一樣。
2. system prompt(V3)被判定為洩漏的那 30 字,一個字都不送。最終答案的 V3 跑在 grounding 之後的文字上,
   grounding 會刪掉對不上的表格列、改寫表格儲存格與詳情條列,所以保留區只算它不會動的字:
   - 一行要等後面「緊接、連續」的一般文字行累積到至少 30 個正規化字元才放行;遇到表格列(| 開頭)
     或詳情條列(課程名稱那一行起連續的 - / * 條列)就停止計算。
   - 收到 \n 以外的換行字元(\r、U+2028 等,grounding 的 splitlines 會認)就停送。
   - 表格與詳情條列整塊結束(下一行完整收到、而且不屬於這一塊)才放行,grounding 對這一塊的判斷
     因此不會再被後面的字改變;grounding 刪掉任何一列就停送。
   - 每次放行前,對收到的全部原文跑同一個 30 字比對(新收到的字往前重疊 29 字),也對「grounding 改過的
     草稿接上後面收到的原文」再比一次。V3 的正規化會把全形 ASCII 摺成半形。
   最終答案裡,從已送出的字開始的 30 字窗一定落在「草稿 + 緊接的 30 字一般文字」裡(這段 grounding 不刪不改),
   而這段每次放行前都比對過,所以已送出的字不在洩漏裡。
3. 草稿過 grounding(課號、課程屬性)與 L3 登記表(衝堂、洩漏、工具呼叫外洩、外部連結)才送:
   對可放行的前綴跑 `ground_answer` 與 `check_output`。有對不上的儲存格就送 grounding 更正後的版本;
   要整段換掉、刪了列、驗證器不過、改寫器改了字、或更正後的版本接不上已送出的草稿時停送。

停送 = 這次呼叫剩下的字都不再送,畫面停在已送出的草稿(標示核對中),等最終答案取代。
任何例外也是停送(fail closed)。
"""
from __future__ import annotations

import logging
import re
from typing import Callable, Iterable

logger = logging.getLogger(__name__)

# 後面至少還收了這麼多個正規化字元,前面的行才放行(V3 的比對窗,見 output_checks.LEAK_WINDOW)
from agents.output_checks import INVISIBLE, LEAK_WINDOW, leak_normalize, normalized_length, prompt_leak_check  # noqa: E402
from harness.grounding.claims import _DETAIL_LINE  # noqa: E402  詳情條列的同一個寫法

HOLDBACK = LEAK_WINDOW

# 工具呼叫或模型內部格式的痕跡。出現在收到的原文任何位置就停送(不只行首)。
_TOOLISH = re.compile(
    r"(?:^|\n)[ \t]*(?:```|~~~)"     # 程式碼區塊(工具呼叫常包在 ```json 裡)
    r"|\{\s*[\"']"                    # JSON 物件的開頭 {" 或 {'
    r"|[\"'](?:arguments|parameters|tool_calls?|function)[\"']\s*:"
    r"|<\s*/?\s*(?:think|tool_call|function)"
    r"|(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*_tool(?![A-Za-z0-9_])",   # 工具名(xxx_tool)
    re.IGNORECASE,
)


# 開頭的空白與看不見的字元(lstrip 不會去掉零寬字元)
_LEAD = re.compile("^[\\s" + re.escape(INVISIBLE) + "]*")
_TOOL_PREFIX = ("{", "`", "~", "[", "｛")
# 安全檢查每次只看新收到的字加上這麼多字的重疊(比最長的痕跡長;工具名也在內)
_SCAN_OVERLAP = 96
# 沒收到換行時,累積這麼多字才再試一次放行(放行的計算要掃過全文)
_RETRY_CHARS = 12
# \n 以外的換行字元:grounding 用 splitlines() 切行,認得這些;閘門只認 \n,兩邊切法不同時規則就失準,直接停送
_OTHER_BREAKS = re.compile("[\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")


def _line_kinds(lines: list[str]) -> list[str]:
    """每一行是 row(表格列)、detail(詳情條列那一塊)或 text。grounding 只會刪改前兩種。"""
    kinds, in_detail = [], False
    for line in lines:
        head = line.lstrip()
        m = _DETAIL_LINE.match(line)
        if m and m.group("key") == "課程名稱":
            in_detail = True
        elif in_detail and not head.startswith(("-", "*")):
            in_detail = False
        if head.startswith("|"):
            kinds.append("row")
        elif in_detail:
            kinds.append("detail")
        else:
            kinds.append("text")
    return kinds


class AnswerGate:
    def __init__(
        self,
        *,
        ground: Callable[[str], tuple[str, str, int]],
        check: Callable[[str], tuple[bool, str]],
        tool_names: Iterable[str] = (),
        leak_check: Callable[[str], tuple[bool, str]] | None = None,
    ):
        """ground(text) -> (status, output, rows_dropped):status 是 ok/corrected/replaced。
        check(text) -> (ok, output):L3 登記表(check_output)的結果。
        leak_check:V3 的檢查;沒給就用 output_checks 登記的,兩者都沒有時一個字都不送。"""
        self._ground, self._check = ground, check
        self._tool_names = tuple(n for n in tool_names if n)
        self._leak = leak_check or prompt_leak_check()
        self.raw = ""          # 這次呼叫收到的全部原文
        self.sent = ""         # 已送出的草稿
        self._checked = ""     # 上次核對過的原文前綴
        self._norm = ""        # raw 的 V3 正規化(逐段接上)
        self._scanned = 0      # raw 已經做過安全檢查的長度
        self._tried = 0        # 上次試著放行時 raw 的長度
        self.halted: str | None = None if self._leak else "no_leak_check"

    # ── 對外 ───────────────────────────────────────────────────────────────
    def feed(self, chunk: str) -> str:
        """收一段 token,回傳這次要送出的草稿文字(可能是空字串)。"""
        if not chunk:
            return ""
        self.raw += chunk
        if self.halted:
            return ""
        try:
            return self._advance(chunk)
        except Exception as e:  # noqa: BLE001 - 閘門出錯就停送,最終答案照樣經過完整 L3
            self._halt(f"error:{type(e).__name__}")
            return ""

    @property
    def started(self) -> bool:
        """已經送出過草稿(呼叫最後若是工具呼叫,要叫前端收回)。"""
        return bool(self.sent)

    # ── 內部 ───────────────────────────────────────────────────────────────
    def _halt(self, reason: str) -> None:
        if not self.halted:
            self.halted = reason
            logger.info("answer stream halted", extra={"stream_halt": reason.split(":")[0],
                                                       "stream_sent_chars": len(self.sent)})

    def _unsafe_raw(self, chunk: str) -> str | None:
        if _LEAD.sub("", self.raw)[:1] in _TOOL_PREFIX:
            return "tool_prefix"
        if _OTHER_BREAKS.search(chunk):
            return "line_break"
        start = max(0, self._scanned - _SCAN_OVERLAP)
        while start > 0 and self.raw[start - 1].isspace():
            start -= 1   # 重疊區往前延伸過空白:`{` 與 `"` 之間可以夾任意多空白
        tail = self.raw[start:]
        self._scanned = len(self.raw)
        if _TOOLISH.search(tail):
            return "toolish"
        if any(name in tail for name in self._tool_names):
            return "tool_name"
        before = len(self._norm)
        self._norm += leak_normalize(chunk)
        ok, _ = self._leak(self._norm[max(0, before - (LEAK_WINDOW - 1)):])
        if not ok:
            return "prompt_leak"
        return None

    def _releasable(self) -> str:
        """最長的可放行前綴(規則見模組說明的第 2 點)。

        保留區只算邊界之後「緊接、連續」的一般文字行,遇到表格列或詳情條列就停:後面的列被刪掉時,
        從已送出的字開始的任何 30 字窗,都得先跨過這段 grounding 不會動的字。
        """
        lines = self.raw.split("\n")          # 最後一個是還沒收完的那一行
        kinds = _line_kinds(lines)
        last_complete = len(lines) - 2
        run = 0   # 第 i 行之後緊接的一般文字行的正規化字數(遇到非一般文字行歸零)
        for i in range(len(lines) - 1, -1, -1):
            if i <= last_complete:
                block_open = kinds[i] != "text" and (i + 1 > last_complete or kinds[i + 1] == kinds[i])
                if run >= HOLDBACK and not block_open:
                    return "\n".join(lines[: i + 1]) + "\n"
            run = run + normalized_length(lines[i]) if kinds[i] == "text" else 0
        return ""

    def _advance(self, chunk: str) -> str:
        reason = self._unsafe_raw(chunk)
        if reason:
            self._halt(reason)
            return ""
        if "\n" not in chunk and len(self.raw) - self._tried < _RETRY_CHARS:
            return ""
        self._tried = len(self.raw)
        prefix = self._releasable()
        if len(prefix) <= len(self._checked):
            return ""   # 沒有新的完整行可以放行
        self._checked = prefix
        status, grounded, dropped = self._ground(prefix)
        if status not in ("ok", "corrected"):
            self._halt(f"grounding_{status}")
            return ""
        if dropped:
            self._halt("grounding_dropped")   # 刪掉的列會讓前後的字在最終答案裡接起來
            return ""
        candidate = grounded.rstrip("\n") + "\n"
        # 草稿是 grounding 改過的版本,接上後面收到的原文再比一次:跨過邊界的 30 字窗也要看
        if not self._leak(candidate + self.raw[len(prefix):])[0]:
            self._halt("prompt_leak")
            return ""
        ok, checked = self._check(candidate)
        if not ok:
            self._halt("l3")
            return ""
        if checked != candidate:
            self._halt("rewritten")   # 例如移除了外部連結:改過的字可能接不上已送出的草稿,不賭
            return ""
        if not candidate.startswith(self.sent):
            self._halt("diverged")
            return ""
        delta = candidate[len(self.sent):]
        self.sent = candidate
        return delta
