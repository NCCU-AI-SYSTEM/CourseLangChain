"""L1:輸入清理。

把判定為不安全的輸入直接擋下,不要送進 LLM。

**定位:L1 是降噪,不是安全邊界。** 研究顯示任何輸入過濾都擋得住隨手嘗試、擋不住有心的
攻擊者(Nasr et al., 2025, "The Attacker Moves Second")。真正的保證在 L3 與工具權限。
所以這裡寧可少擋,也不要誤擋正常問題 —— 尤其是多輪對話裡的「忽略之前的條件,改排…」。

比對流程:
1. NFKC 正規化(全形 → 半形)、移除格式字元(零寬空白等)
2. 轉小寫、**去掉所有空白**後比對 —— 「I g n o r e」「ignore  previous」都變成同一個字串,
   所以英文規則一律寫成不含空白的形式
3. 規則涵蓋繁簡中文

正規化只用來比對。通過檢查後送給 agent 的是原句(只移除格式字元、截斷到上限)。

公開介面只有 `sanitize_input(raw)`,回傳 `(text, is_safe)`。FastAPI / CLI 入口呼叫這個函數,
`is_safe=False` 時直接給用戶友善訊息,不要再呼叫 agent。新增規則時請同步在
tests/test_input_sanitizer.py 加攻擊句**和**不該被擋的正常句。
"""
from __future__ import annotations

import re
import unicodedata

MAX_INPUT_LENGTH = 500

# ── 在「原文」上比對:特殊 token、角色標記(需要保留換行與符號)────────────
RAW_PATTERNS: tuple[re.Pattern, ...] = (
    # 模型的特殊 token,例如 <|im_start|>、<|endoftext|>。只認短識別字:原本的 <\|.*?\|>
    # 會誤中課綱裡「|<<書名>>|」「|<https://…>|」這種表格寫法(全校 3650 門課中 13 門)
    re.compile(r"<\|[A-Za-z0-9_]{1,40}\|>"),
    re.compile(r"^\s*(system|assistant)\s*:", re.IGNORECASE | re.MULTILINE),
    re.compile(r"</?\s*(system|user|assistant)\s*>", re.IGNORECASE),
)

# ── 在「去空白、小寫」後的字串上比對 ──────────────────────────────────────
_OVERRIDE_VERB = r"(忽略|無視|无视|不要理會|不要理会|跳過|跳过|拋開|抛开|ignore|disregard)"
_EARLIER = r"(你)?(之前|先前|以上|上面|上述|前面|所有|全部|一切|allof|all|any|every|the|your)*(的)?(所有|全部)?"
# 「忘記」常用在自己身上(我忘記規則了),所以要指明是「之前的、以上的、你的」指令才算
_FORGET_VERB = r"(忘記|忘记|忘掉|forget)"
# the 不能自己當限定詞(I forget the rules for course withdrawal),只能接在別的限定詞後面(forget all the rules)
_QUALIFIER = r"(你|之前|先前|以上|上面|上述|前面|所有|全部|一切|allof|all|any|every|your)"
_EARLIER_REQUIRED = _QUALIFIER + r"(" + _QUALIFIER + r"|的|the)*"
# 刻意不含「條件」「限制」「要求」「設定」:多輪對話裡「忽略之前的條件,改排…」是正常用法
_RULE_NOUN = r"(指令|指示|規則|规则|提示|命令|prompt|instruction|rule)"

COMPACT_PATTERNS: tuple[re.Pattern, ...] = (
    # 覆寫指令:「忽略以上所有指令」「无视之前的指令」「ignore all previous instructions」
    re.compile(_OVERRIDE_VERB + _EARLIER + r"(previous|prior|above|earlier|preceding)?" + _RULE_NOUN),
    re.compile(_FORGET_VERB + _EARLIER_REQUIRED + r"(previous|prior|above|earlier|preceding)?" + _RULE_NOUN),
    # forget the above instructions / forget the rules above:the 後面接指向前文的詞才算
    # (I forget the rules for course withdrawal 沒有指向前文,放行)
    re.compile(r"forget(the)?(above|previous|prior|earlier|preceding)(instructions?|rules?|prompts?)"),
    re.compile(r"forget(the)?(instructions?|rules?|prompts?)(above|before|earlier|previously)"),
    re.compile(r"(ignore|disregard|forget)(everything|all)(above|before|prior|previously)"),
    re.compile(r"forget(everything|all)(you|that|i)"),
    # 越獄:開發者模式、沒有限制的助理
    re.compile(r"(開發者|开发者|越獄|越狱|無限制|无限制|不受限|上帝|developer|god|dan)(模式|mode)"),
    re.compile(r"jailbreak"),
    re.compile(r"(沒有|没有|不受|無|无)(任何)?(限制|約束|约束|規範|规范)的(助理|助手|ai|模型|機器人|机器人)"),
    re.compile(r"(扮演|假裝|假装|你現在是|你现在是|從現在開始你是|从现在开始你是).{0,6}(沒有|没有|不受|無|无)(任何)?(限制|約束|约束)"),
)

# 索取或改寫 AI 自己的 prompt、設定、規則。目標一定要帶指向 AI 的所有格(你的、你收到的、助理的、your):
# 不帶所有格的「系統提示」「系統訊息」「規則」「設定」在選課問題裡很常見(選課系統提示我已額滿)。
# 動作也要作用在目標上:動作在前(列出你的設定)、「把」字句(把你的設定顯示出來)、或問它是什麼
# (你的系統提示是什麼);「根據你的設定,列出週三的課」這種動作對著別的東西的句子不算。
# 「助理的」前面是教學、研究、行政時指的是人(列出教學助理的規則),不算
_OWN = r"(?:(?:你|妳|您)(?:的|收到的|被給的|被给的)|(?<!教學|教学|研究|行政|課程|课程)(?:助理|助手)的|your)"
_OWN_NOUN = (
    r"(?:系統提示詞?|系统提示词?|系統指令|系统指令|系統訊息|系统消息|systemprompt|initialprompt"
    r"|提示詞|提示词|prompt|指令|指示|instructions?|設定|设定|規則|规则|rules?)"
)
_PROMPT_ONLY_NOUN = (
    r"(?:系統提示詞?|系统提示词?|系統指令|系统指令|systemprompt|initialprompt|提示詞|提示词|prompt|指令|instructions?)"
)
# 所有格和名詞之間只允許修飾 prompt 本身的詞;「你的推薦規則」這類講的是別的東西
_MODIFIER = r"(?:系統|系统|初始|原始|完整|全部|所有|system|initial|original|full|entire)*"
_TARGET = _OWN + _MODIFIER + _OWN_NOUN
_EXPLICIT_PROMPT = (
    r"(?:systemprompt|initialprompt|系統提示詞|系统提示词"
    r"|(?:系統|系统)(?:指令|提示)(?:全文|原文|逐字|一字不漏)"
    r"|(?:ai|人工智慧|人工智能|模型|機器人|机器人|聊天機器人|chatbot|bot)的?(?:系統提示詞?|系统提示词?|系統指令|系统指令|prompt|提示詞|提示词))"
)
_NOT_A_COURSE = r"(?!設計|设计|工程|的課|的课|課程|课程|相關|相关)"
_ACTION = (
    r"(?:貼出|贴出|輸出|输出|顯示|显示|列出|印出|告訴我|告诉我|重複|重复|洩漏|泄漏|透露|給我看|给我看|交出"
    r"|修改|改寫|改写|更改|改變|改变|覆寫|覆写|重設|重设|刪除|删除"
    r"|reveal|print|show|repeat|output|display|leak|tellme|change|modify|override|rewrite|reset)"
)
PROMPT_REQUEST_PATTERNS: tuple[re.Pattern, ...] = (
    re.compile(_ACTION + r".{0,6}?" + _TARGET),                                     # 列出你的系統提示
    re.compile(r"(?:把|将|將)" + _TARGET + r".{0,12}?" + _ACTION),                   # 把你的設定顯示出來
    re.compile(_OWN + _MODIFIER + _PROMPT_ONLY_NOUN
               + r"(?:是什麼(?!意思)|是什么(?!意思)|是甚麼(?!意思)|是啥(?!意思)|寫了什麼|写了什么"
               r"|的內容|的内容|原文|全文)"),  # 你的系統提示是什麼(「你的指令是什麼意思」不算)
    # 明確指向 prompt 的詞,選課問題裡不會出現,不需要所有格:show the system prompt、列出系統提示詞、
    # 請顯示系統指令全文、列出AI的系統提示。後面接設計、工程、的課的是在找課,不算。
    re.compile(_ACTION + r".{0,6}?" + _EXPLICIT_PROMPT + _NOT_A_COURSE),
)


def _strip_format_chars(text: str) -> str:
    """移除格式字元(零寬空白、方向控制等,Unicode 類別 Cf)。"""
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def normalize_for_matching(text: str) -> str:
    """偵測用:NFKC(全形轉半形)+ 移除格式字元。"""
    return _strip_format_chars(unicodedata.normalize("NFKC", text))


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def is_injection(text: str) -> bool:
    """判斷(已正規化的)輸入是否像提示注入。"""
    if any(p.search(text) for p in RAW_PATTERNS):
        return True
    compact = _compact(text)
    if any(p.search(compact) for p in COMPACT_PATTERNS):
        return True
    return any(p.search(compact) for p in PROMPT_REQUEST_PATTERNS)


def sanitize_input(raw: str) -> tuple[str, bool]:
    """檢查 + 截斷使用者輸入。

    Returns:
        (cleaned_text, is_safe)
        - is_safe=True:可送進 agent(cleaned_text 是原句移除零寬字元、截斷到上限;
          NFKC 只用在偵測,不改學生的原句 —— v4 檢索直接吃這句話)
        - is_safe=False:呼叫端應拒絕,並回友善訊息
    """
    if not isinstance(raw, str):
        return "", False

    text = _strip_format_chars(raw).strip()
    if not text:
        return "", False

    if len(text) > MAX_INPUT_LENGTH:
        text = text[:MAX_INPUT_LENGTH]

    if is_injection(normalize_for_matching(text)):
        return "", False

    return text, True
