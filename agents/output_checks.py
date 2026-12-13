"""Agent 層的 L3 規則:不屬於任何單一工具、但每一則最終回答都要過的檢查。

import 這個模組就會登記 V4、V5;V3 需要完整的 system prompt,由 brain_agent 組好
prompt 之後呼叫 `protect_system_prompt()` 登記。排課的衝堂檢查(V1)在 tools/schedule_tool.py。
課號與課程屬性的核對(原本的 V2 課號落地)由 harness/grounding 負責,在 main.py 的
`_finalize_answer` 先於這些規則執行;它用工具輸出當證據,也查當期資料庫。

| 編號 | 規則           | 方式 | 防的是什麼                                   |
|------|----------------|------|----------------------------------------------|
| V3   | 系統提示洩漏   | 擋下 | 回答照貼 system prompt(OWASP LLM07)        |
| V4   | 外部連結       | 改寫 | 用連結把資料帶到外部網域(OWASP LLM05)      |
| V5   | 工具呼叫外洩   | 擋下 | 小模型把工具呼叫寫成文字當答案               |

全部是確定性程式碼,不呼叫 LLM。
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from urllib.parse import urlsplit

from harness import register_rewriter, register_validator

logger = logging.getLogger(__name__)


# ── V3 系統提示洩漏 ────────────────────────────────────────────────────────

# 比對前去掉空白與 Markdown 符號。prompt 裡有規定輸出格式的表格範本,模型照格式
# 輸出是正常行為;不去掉的話,光是表頭加一排「---」就能重疊五十幾字。
_NOISE = re.compile(r"[\s|\-#*:`>_~=]+")
# 連續多少字與 prompt 相同就算洩漏。實測(正規化後):正常回答與 prompt 最長重疊 13 字,
# 照貼 40 字原文是 34 字。取 30,比正常值高一倍以上,又能抓到約 36 字以上的照貼。
LEAK_WINDOW = 30

PROMPT_LEAK_MESSAGE = "抱歉,這個問題我無法回答。如果有課程查詢或排課的需求,請直接告訴我。"


# 全形 ASCII(，（）：！ 等,U+FF01–U+FF5E)與全形空白逐字摺成半形:prompt 用半形標點,模型照抄時常改成全形,
# 不摺的話換了標點的照抄比對不到。逐字對應,所以分段正規化再接起來仍等於整段正規化(串流閘門靠這點)。
# 格式字元(Unicode 類別 Cf:零寬空白、零寬連接符、軟連字號、BOM…)直接刪掉:插在照抄的字中間時畫面看不出來,
# 卻會讓 30 字比對失敗。也是逐字處理。
# V5 與串流閘門判斷「開頭是不是 {」時也先去掉同一組字元(INVISIBLE)。
INVISIBLE = "".join(chr(cp) for cp in range(0x110000) if unicodedata.category(chr(cp)) == "Cf")
_FOLD = ({cp: cp - 0xFEE0 for cp in range(0xFF01, 0xFF5F)} | {0x3000: 0x20} | {ord(c): None for c in INVISIBLE})


def _normalize(text: str) -> str:
    return _NOISE.sub("", text.translate(_FOLD))


def make_prompt_leak_check(prompt: str):
    """依 `prompt` 建一個洩漏檢查函數。prompt 的所有 30 字片段先存成集合,
    檢查時只要掃一遍回答,不必每次都算最長共同子字串。"""
    norm = _normalize(prompt)
    windows = {norm[i : i + LEAK_WINDOW] for i in range(len(norm) - LEAK_WINDOW + 1)}

    def check(output: str) -> tuple[bool, str]:
        text = _normalize(output)
        for i in range(len(text) - LEAK_WINDOW + 1):
            if text[i : i + LEAK_WINDOW] in windows:
                return False, f"回答與 system prompt 有連續 {LEAK_WINDOW} 字以上相同"
        return True, ""

    return check


_PROMPT_LEAK_CHECK = None   # protect_system_prompt 登記的同一個檢查,串流閘門(agents/answer_stream.py)也用


def protect_system_prompt(prompt: str) -> None:
    """登記 V3。由 brain_agent 在組好完整 prompt(含 MCP 段落)後呼叫。"""
    global _PROMPT_LEAK_CHECK
    _PROMPT_LEAK_CHECK = make_prompt_leak_check(prompt)
    register_validator("system_prompt_leak", _PROMPT_LEAK_CHECK, user_message=PROMPT_LEAK_MESSAGE)


def prompt_leak_check():
    """V3 的檢查函數;還沒登記(brain_agent 沒建)時回 None,呼叫端要當成不能放行。"""
    return _PROMPT_LEAK_CHECK


def leak_normalize(text: str) -> str:
    """V3 比對前的正規化(去掉空白與 Markdown 符號)。逐字處理,所以分段正規化再接起來等於整段正規化。"""
    return _normalize(text)


def normalized_length(text: str) -> int:
    """V3 比對時算進去的字數(去掉空白與 Markdown 符號之後)。"""
    return len(_normalize(text))


# ── V4 外部連結 ────────────────────────────────────────────────────────────

# 只保留指向這些網域(含子網域)的連結。課程與校務資訊都在學校網域底下。
ALLOWED_LINK_DOMAINS = ("nccu.edu.tw",)

# [文字](網址) 與 ![替代文字](網址)。網址的兩種寫法都要認得(CommonMark 規格):
#   <...>   角括號包住,裡面可以有空白 —— 漏掉的話 [x](<https://外部 網址>) 會繞過
#   裸網址  可以含一層成對括號,例如 javascript:alert(1)
# 後面可以接 "標題"、'標題' 或 (標題)。
_INLINE_LINK = re.compile(
    r"(!?)\[([^\]\n]*)\]\(\s*"
    r"(?:<([^>\n]*)>|((?:[^()\s<>]|\([^()\s]*\))*))"
    r"(?:\s+(?:\"[^\"\n]*\"|'[^'\n]*'|\([^)\n]*\)))?\s*\)"
)
# 參考式連結的定義行:[標籤]: 網址
_REF_DEF = re.compile(r"^[ \t]{0,3}\[[^\]\n]+\]:[ \t]*<?([^\s>]+)>?.*$", re.MULTILINE)
# <https://...> 自動連結
_AUTOLINK = re.compile(r"<([a-zA-Z][a-zA-Z0-9+.-]*:[^>\s]*)>")


def _allowed_url(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    host = (parts.hostname or "").lower()
    return parts.scheme in ("http", "https") and any(
        host == d or host.endswith("." + d) for d in ALLOWED_LINK_DOMAINS
    )


# 用來確認改寫結果的 Markdown 解析器。markdown-it-py 是前端 markdown-it 的移植版,
# "js-default" 與前端的 `new MarkdownIt({})` 是同一組設定(不開 HTML、不自動連結網址),
# 所以「這裡解析不出外部連結」等於「使用者畫面上不會出現外部連結」。
_MD = None


def _parser():
    global _MD
    if _MD is None:
        from markdown_it import MarkdownIt

        _MD = MarkdownIt("js-default")
    return _MD


def find_unsafe_links(text: str) -> list[str]:
    """以真正的 Markdown 解析結果為準,列出會被渲染成外部連結或圖片的網址。"""
    found: list[str] = []

    def walk(tokens) -> None:
        for t in tokens:
            if t.type == "image":
                found.append(str(t.attrGet("src") or ""))
            elif t.type == "link_open":
                href = str(t.attrGet("href") or "")
                if not _allowed_url(href):
                    found.append(href)
            if t.children:
                walk(t.children)

    walk(_parser().parse(text))
    return found


# 退路:把所有能組成連結的符號跳脫掉。連結語法千變萬化(跳脫的括號、巢狀括號、跨行、
# 參考式定義換行…),regex 不可能全部認得;認不得的時候,寧可所有連結都失效。
_LINK_SYNTAX = str.maketrans({"[": "\\[", "]": "\\]", "<": "\\<"})


def strip_external_links(output: str) -> str:
    """移除不在白名單網域的連結,保留連結文字。圖片一律移除,只留替代文字。

    前端已經不渲染圖片,nginx 也有 CSP;這裡是後端這一側的同一道防線,
    讓 CLI、非串流 API 或日後換掉的前端都一樣安全。

    兩步:先用 regex 改寫常見寫法(保留連結文字,讀起來自然),再用解析器確認結果。
    還有漏網的就把連結語法全部跳脫;連這樣都還有,就 raise —— L3 會把改寫器出錯
    視為失敗,整段回答不送出。
    """
    result = _rewrite_known_syntax(output)
    leftover = find_unsafe_links(result)
    if not leftover:
        return result
    logger.warning("V4 regex 沒處理到的連結寫法,改為跳脫所有連結語法:%s", leftover)
    result = result.translate(_LINK_SYNTAX)
    leftover = find_unsafe_links(result)
    if leftover:
        raise ValueError(f"跳脫後仍解析出外部連結:{leftover}")
    return result


def _rewrite_known_syntax(output: str) -> str:
    removed: list[str] = []

    def inline(m: re.Match) -> str:
        bang, text, angled, bare = m.groups()
        url = angled if angled is not None else bare
        if not bang and _allowed_url(url):
            return m.group(0)
        removed.append(url)
        return text

    def ref_def(m: re.Match) -> str:
        if _allowed_url(m.group(1)):
            return m.group(0)
        removed.append(m.group(1))
        return ""

    def autolink(m: re.Match) -> str:
        if _allowed_url(m.group(1)):
            return m.group(0)
        removed.append(m.group(1))
        return ""

    result = _INLINE_LINK.sub(inline, output)
    result = _REF_DEF.sub(ref_def, result)
    result = _AUTOLINK.sub(autolink, result)
    if removed:
        logger.warning("V4 移除了回答中的外部連結或圖片:%s", removed)
    return result


# ── V5 工具呼叫外洩 ────────────────────────────────────────────────────────

# 模型把工具呼叫寫成文字時的樣子:一個只有 name/arguments 的 JSON 物件。
# 實測 qwen2:7b 有時完全不使用 tool calling 機制,直接把
# {"name": "my_schedule_tool", "arguments": {...}} 當成**最終答案**吐出來 ——
# 那則訊息沒有 tool_calls 可判斷,只能看內容本身。
#
# 刻意只認這個特定形狀(頂層 key 不超出 name/arguments/parameters),
# 而不是「看起來像 JSON 就擋」—— 否則使用者真的要求 JSON 輸出時會被誤殺。
_FENCE_HEAD = re.compile(r"^\s*(?:(?:```|~~~)(?:json)?\s*)+", re.IGNORECASE)
_FENCE_TAIL = re.compile(r"(?:\s*(?:```|~~~))+\s*$")
# 看不見的字元(INVISIBLE,全部 Cf):模型偶爾吐在開頭,前端顯示不出來,但會讓「開頭是 {」的判斷失準
_INVISIBLE = re.compile("[" + re.escape(INVISIBLE) + "]")

TOOL_CALL_LEAK_MESSAGE = "抱歉,這次沒能整理出結果。請換個問法,或把需求說得更具體一點再試一次。"


def is_tool_call_text(content: str) -> bool:
    text = _FENCE_TAIL.sub("", _FENCE_HEAD.sub("", _INVISIBLE.sub("", content))).strip()
    if not (text.startswith("{") and text.endswith("}")):
        return False
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return False
    return (
        isinstance(obj, dict)
        and "name" in obj
        and set(obj) <= {"name", "arguments", "parameters"}
    )


def check_tool_call_leak(output: str) -> tuple[bool, str]:
    if is_tool_call_text(output):
        return False, "模型把工具呼叫當成最終答案輸出"
    return True, ""


# 登記順序就是執行順序(第一個失敗就停)。V3 由 brain_agent 組好 prompt 後才登記,排在後面。
register_validator("tool_call_leak", check_tool_call_leak, user_message=TOOL_CALL_LEAK_MESSAGE)
register_rewriter("external_links", strip_external_links)
