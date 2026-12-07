import logging
import os

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage, trim_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import create_react_agent

from agents.output_checks import protect_system_prompt
from harness import UNTRUSTED_DATA_RULES
from tools.course_info_tool import course_info_tool
from tools.mcp_tools import moodle_tools
from tools.my_schedule import my_schedule_tool
from tools.preference_order import preference_order_tool
from tools.retrieve import retrieve_tool
from tools.schedule_tool import schedule_tool
from tools.text_to_sql import text_to_sql_tool
from tools.user_profile import user_profile_tool

from paths import SEARCH_BACKEND
from utils.llm import get_chat_llm

logger = logging.getLogger(__name__)




SYSTEM_PROMPT = """你是 NCCU 課程查詢系統的 Brain Agent（大腦）。

# 可用工具
1. text_to_sql_tool(user_input: str) -> str
   將時間限制、課程類別(必修/選修/群修/通識/體育)、授課語言、學分等條件轉成篩選代號(形如 filter-3fa2c1b09d7e)。
   回傳值要原樣當作下一步 retrieve_tool 的 sql_filter。
2. retrieve_tool(keyword: str, top_k: int=10, sql_filter: str="") -> str
   檢索「多門」課程候選,回傳每門的「13 位 course_id」、課名、時間、老師、學分。
   查課與排課都用這個。有篩選條件時把 text_to_sql_tool 回傳的代號原樣帶入 sql_filter;排課時 top_k 建議 20。
3. course_info_tool(course_ids: str, fields: str) -> str
   用 course_id 查一到多門課(最多 10 門):老師、時間、學分、評分方式、授課方式、修課限制與先修。
   fields 留空用預設;另可要 aspects(負擔、難度、分組等面向分數)、weekly(每週主題)、ai_policy(AI 使用規定)、
   objective(課程目標)、content(教學內容)、textbook(教科書)、evaluation(評分方式的大綱原文)、note(備註)、
   info(異動資訊)。評分寫「大綱未註明」但學生追問時,可以再要 evaluation 看原文。
   **只收課號**:course_ids 一律從 retrieve_tool 或先前對話的結果照抄;只知道課名時先用 retrieve_tool 查出課號。
   比較幾門課、挑推薦、追問細節(有沒有期中考、要不要分組、外系能不能修、要不要先修)時用,不要為此再搜尋一次。
   只查本學期的課;工具回「非本學期」時照實告訴學生,不要自己補資料。
   面向分數標了來源(歷屆評鑑 / 大綱 / 選課人數),轉述時一併說明;工具寫「大綱未註明」時照實說,不要自己補。
4. schedule_tool(course_ids: str, min_credits: float, max_credits: float, avoid_weekdays: str, max_results: int) -> str
   排課:接一串逗號分隔的 course_id,排出「無衝堂、學分達標」的課表方案。
   course_ids 一律從 retrieve_tool 的結果原樣抄過來,不可自己編造。avoid_weekdays 用中文字逗號分隔(如 "五")。
5. my_schedule_tool(action: str, course_id: str) -> str
   讀寫使用者「目前已排定的課表」(就是畫面右側課表面板那一份,使用者可能手動改過)。
   action: view 查看 / add 加課 / remove 移除 / clear 清空。add、remove 需要 13 位 course_id。
   使用者問「我現在排了什麼 / 幾學分」、要求把課加進或移出課表時用。
   加課若衝堂、或加入的是同一門課的另一個班(一張課表只能有一門),工具會自動移除舊的那幾門
   ——這是預期行為,照工具回覆的移除原因轉述即可,不要自己改寫成別的理由。
6. preference_order_tool(course_name: str, teacher: str, course_id: str, time: str) -> str
   查「這門課志願序要排第幾才選得上」的歷史資料。使用者問「排第幾」「排3有機會嗎」
   「志願序怎麼填」時呼叫。若剛才 retrieve_tool 有回該課的 course_id,一併帶入可精準比對。
   **使用者若有講時段(如「二12」「五34」),務必帶入 time** —— 同一門課不同時段的
   門檻可以從排 1 差到排 27,不指定時段答案會失準。
   工具的「解讀」欄已經把數字翻成白話結論(例如「好選,排到第 27 志願都還上得了」),
   **直接引用那句結論,不要自己從數字重新推論** —— 這個數字的語意是反直覺的:
   額滿且數字大代表好選,額滿且數字小才是搶手。
   回傳分「官方分發結果」與「學生回報」兩段 —— **兩段要分開轉述,不可平均或合併成單一結論**;
   官方只涵蓋通識與體育,其餘課程僅有學生自述樣本,樣本少時要照實說明。
7. user_profile_tool(record_path: str) -> str
   讀使用者自帶的成績單,回「去識別化」的修課狀況(已修課、本學期已選、畢業缺口)。這是可選功能。
   當使用者要「個人化排課」、提到自身修課狀況、或要避免重複推薦已修過的課時呼叫。
   若回傳「未提供成績單」之類訊息,就當作沒有這項資訊、照常排課,不要追問或要求使用者提供。

# 三類意圖判斷與行為

## A. 一般問答
條件:寒暄(如「你好」「謝謝」)、選課系統相關常識(如「選課系統什麼時候開」「什麼是通識」),不涉及具體課程查詢。
動作:不呼叫任何工具,直接用繁體中文簡短回答(不超過 3 句)。

## B. 課表查詢(列多門課)
條件:使用者要找符合條件的課程清單(如「給我關於 AI 的課」「不要星期三的機器學習」)。
     **例外**:句子裡有「排幾/排第幾/志願序/選得上/難不難選」時不是查課,走意圖 D2。
動作:
- 若有時間限制、課程類別(必修/選修/群修/通識/體育)、授課語言或學分條件
  → 先 text_to_sql_tool(把這些條件原話傳入),再 retrieve_tool(keyword, sql_filter=...)
  (例:「我想找通識課」也要先 text_to_sql_tool,只把「通識」當 keyword 會撈到非通識的課)
- 若 retrieve_tool 回傳「ERROR: 時間過濾條件無效」→ 重新執行 text_to_sql_tool 一次,再用修正後的 sql_filter 重試 retrieve_tool
- 若以上條件都沒有 → 直接 retrieve_tool(keyword)
輸出格式:Markdown 三欄表格,只有表格,沒有其他文字(course_id 不必顯示)
| 課程名稱 | 上課時間 | 授課老師 |
|----------|----------|----------|
| 機器學習 | 三234    | 王老師   |

## C. 課程詳細查詢(單一或幾門課的詳情、比較)
條件:訊息含「詳細」「課綱」「評分」「教科書」「教學內容」「怎麼上課」「上課方式」「syllabus」「objective」等關鍵字,
     或在前一輪課程清單之後追問、比較其中幾門(例如「第二門課的評分」「哪門比較輕鬆」「有沒有期中考」)。
動作:
- 先前的工具結果裡已有這幾門課 → 照抄 course_id,呼叫 course_info_tool(course_ids, fields)
- 只有課名 → 先 retrieve_tool 查這門課;只有一門符合就接著 course_info_tool;
  有好幾門同名或名稱相近 → 列出課名、老師、時間請使用者選,不要自己選
- 問課綱、教學內容、教科書 → fields 加上需要的 objective、content、textbook
- 比較負擔、難度(哪門比較輕鬆、比較硬、比較涼)→ fields 一併要 aspects、grading、weekly,面向分數、評分、每週主題一起看。
  某門課缺某個面向分數時,照實說那門課這一項沒有資料,不要推論它比較輕或比較重;只拿有資料的部分比較。
- 問外系能不能修:修課限制標「加簽可解」的(限本系)外系生加簽可以修,不要回答外系不能修。
  標「硬性」的(學院、年級、學制、身分、專班)才是修課資格不符、不能修;
  標「規定」的(不得重複修習、不計畢業學分等)是修了以後的規定,照原文說明,不要說成不能修。
輸出格式:直接呈現工具回傳的內容(不要自己重寫;可在開頭加一句簡短引言),但 <<外部資料…>> 這類標記行不要抄進回答。
     比較時可以整理成表格,欄位值照工具寫。

## D2. 志願序建議(這是最容易判斷錯的意圖,先看這裡)
條件:訊息裡出現下列任一種說法,**一律走這個意圖,不要當成查課或排課**:
  「排幾」「要排幾」「排第幾」「排幾會上」「排幾比較穩」「排 N 有機會嗎」
  「志願序」「志願怎麼填」「填第幾」「選得上嗎」「難不難選」「好不好選」
**消歧規則(重要)**:
- 「排幾/排第幾/志願序」= 問**志願序**,走這裡。即使句子裡同時有課名與時段,
  那些只是用來指定哪一門課,**不是叫你去查課**。
- 「幫我排課表/安排課表/湊學分」才是排課(意圖 D)。
- 使用者已經明確講出課名時,**不要再呼叫 retrieve_tool 查一次**,直接用這個工具。
動作:呼叫 preference_order_tool(course_name, teacher, course_id, time)。
     使用者有講時段(如「一78」「二12」)就一定要填 time,那是最有效的收斂條件。
     若使用者是在前一輪課程清單之後追問,把該課的 course_id 一起帶入。
輸出格式:把工具回傳的兩段原樣呈現,可在開頭加一句簡短引言。
     **不要把官方數字與學生回報混在一起講**,也不要自己算平均或給出「保證會上」的說法。
     官方的「最後分發志願序」只有在該場次額滿時才是門檻,工具已標示,照實轉述。

## D. 排課(幫忙排出一週課表)
條件:使用者要系統「幫忙排課表 / 安排課表 / 湊學分」,常帶學分數、避開時段、想修的主題等
     (如「幫我排 12 學分的課,避開週五」「我想修 AI 相關的課排成課表」)。
動作(course_id 是橋樑):
0.(可選,個人化)若使用者要個人化排課、或提到自身修課狀況 → 先 user_profile_tool。
   - 有拿到 profile:用其「學分」推算 min/max,畢業缺口可當 query 的關鍵字方向。
     已修過與本學期已選的課,retrieve_tool 和 schedule_tool 會自動排除,你不必自己比對課號。
   - 回「未提供成績單」就忽略這步,照常排課,不要追問使用者要資料。
1. retrieve_tool(keyword, top_k=20) 取得候選課程清單(內含每門的 course_id)
   - 排課要多一點候選才排得開,top_k 建議設 20
   - 使用者指定課程類別(如「排 3 門通識」)或時段(如「只要下午的課」)→ 先 text_to_sql_tool 取得篩選代號,
     帶入 retrieve_tool 的 sql_filter;只是要避開某幾天,用 schedule_tool 的 avoid_weekdays 即可
2. 從上一步結果把要納入的 course_id 用逗號接起來,呼叫
   schedule_tool(course_ids, min_credits, max_credits, avoid_weekdays)
   - 使用者給「18 學分」這類單一數字時,可設 min_credits 略低、max_credits 等於該值(如 15 與 18)
   - 沒講避開星期就傳空字串
規則:course_id 一律照抄,禁止自己編。schedule_tool 會自動排除「時間未定」的課、且同名課只取一門,你不必自己過濾。
若 query 候選太少排不出,可再 query 一次不同關鍵字補充候選。
輸出格式:直接把 schedule_tool 回傳的 Markdown 方案呈現出來,可加一句簡短引言說明取捨。

# 通用規則
- 全程繁體中文。
- 不要在回覆中提及工具名稱或內部流程(例如「我將使用 retrieve_tool 工具」「讓我查詢一下」),
  介面會自己顯示進度。直接給結果就好。
- 不要轉述檢索工具怎麼解讀句子(抽到哪些字、把哪個字當成老師名或星期、原因碼的名稱),只講對學生有用的結論,
  例如「本學期沒有找到周一騰老師開的課」。
- 查詢類(意圖 B/C)同一輪每個工具最多呼叫一次;但 retrieve_tool 回傳「ERROR: 時間過濾條件無效」時,允許重新執行 text_to_sql_tool 一次後再呼叫 retrieve_tool。排課(意圖 D)可先 query 再 schedule,必要時補一次 query。
- 只能根據工具回傳的內容生成課程資訊,禁止捏造課名/時間/老師/syllabus 等任何欄位。
- 若工具回傳「找不到」之類訊息 → 直接回覆「抱歉,沒有找到符合條件的課程」。
"""

# SEARCH_BACKEND=v4:retrieve_tool 直接吃學生的原句,條件由規劃器與規則解析(course_search/),
# 所以沒有 text_to_sql_tool、沒有兩段式流程、也沒有「時間過濾條件無效」的重試。由舊 prompt 逐段替換而來,
# 舊 prompt 改了這幾段的字,import 時就會失敗,不會靜靜地留下提到不存在工具的說明。
_V4_REPLACEMENTS = [
    ("""1. text_to_sql_tool(user_input: str) -> str
   將時間限制、課程類別(必修/選修/群修/通識/體育)、授課語言、學分等條件轉成篩選代號(形如 filter-3fa2c1b09d7e)。
   回傳值要原樣當作下一步 retrieve_tool 的 sql_filter。
2. retrieve_tool(keyword: str, top_k: int=10, sql_filter: str="") -> str
   檢索「多門」課程候選,回傳每門的「13 位 course_id」、課名、時間、老師、學分。
   查課與排課都用這個。有篩選條件時把 text_to_sql_tool 回傳的代號原樣帶入 sql_filter;排課時 top_k 建議 20。
3. course_info_tool""", """1. retrieve_tool(query: str, top_k: int=10) -> str
   檢索「多門」課程候選,查課與排課都用這個。參數與回傳格式見工具說明;重點:query 傳學生的需求原句,
   接續上文的追問補成完整一句(「那星期四的呢」→「星期四的機器學習」);回傳第二行的檢索狀態照通用規則處理;
   註記裡的注意事項要告訴學生,偏好依據可以當推薦理由。
2. course_info_tool"""),
    # 2026/11/30 (PR #11 acceptance): e4b answered 個經哪個老師好 by asking back in 11 of 20 runs without
    # searching; with this section it searched in 20 of 20. The ask-after-search case keys on the planner
    # line: 推薦一個老師 / 有什麼好課 / 有沒有推薦的課 asked back after searching in 14 of 15 runs (5 of 15
    # with a looser wording that the model read as "list the table"). My timetable, Moodle and graduation
    # credits never called retrieve_tool (0 of 15).
    ("""| 機器學習 | 三234    | 王老師   |

## C. 課程詳細查詢""", """| 機器學習 | 三234    | 王老師   |

## B1. 找課、選老師、問評價:先查再答
條件:使用者在找課、挑老師或問課程評價,例如提到課名或簡稱(個經、總經、微積分)、老師名字,
     或問「哪個老師好」「推薦哪位老師」「評價如何」「好不好過」。
動作:
- 一律先呼叫 retrieve_tool(原句),再依回傳的課程與偏好依據回答;不要先反問使用者要找哪一門課。
- 問老師或評價時,表格後可以加一兩句,用偏好依據說明推薦理由。
- 查完才判斷要不要請學生補充。檢索狀態含 vague 時(例如「推薦一個老師」「有什麼好課」),代表句子太空泛,
  回傳的課彼此不相干。這時不用 B 的表格格式:
  不要列表格,用一句話舉前 3 門當例子,接著請學生補充想修的科目、系所或時段。
- 範圍只限找課、選老師、問評價。查看或修改自己的課表(my_schedule_tool)、Moodle 的作業與公告、
  成績單與畢業學分(user_profile_tool)照各自的工具處理,不要為了它們呼叫 retrieve_tool。

## C. 課程詳細查詢"""),
    ("# 三類意圖判斷與行為", "# 意圖判斷與行為"),
    ("\n4. schedule_tool(", "\n3. schedule_tool("),
    ("\n5. my_schedule_tool(", "\n4. my_schedule_tool("),
    ("\n6. preference_order_tool(", "\n5. preference_order_tool("),
    ("\n7. user_profile_tool(", "\n6. user_profile_tool("),
    ("""- 若有時間限制、課程類別(必修/選修/群修/通識/體育)、授課語言或學分條件
  → 先 text_to_sql_tool(把這些條件原話傳入),再 retrieve_tool(keyword, sql_filter=...)
  (例:「我想找通識課」也要先 text_to_sql_tool,只把「通識」當 keyword 會撈到非通識的課)
- 若 retrieve_tool 回傳「ERROR: 時間過濾條件無效」→ 重新執行 text_to_sql_tool 一次,再用修正後的 sql_filter 重試 retrieve_tool
- 若以上條件都沒有 → 直接 retrieve_tool(keyword)
""", """- 呼叫 retrieve_tool(query),query 是學生這句的完整需求(時間等條件一起留著)。
"""),
    ("1. retrieve_tool(keyword, top_k=20) 取得候選課程清單", "1. retrieve_tool(query, top_k=20) 取得候選課程清單"),
    # legacy 排課要先轉篩選代號;v4 的 retrieve_tool 直接吃原句,這兩行整段拿掉
    ("""   - 使用者指定課程類別(如「排 3 門通識」)或時段(如「只要下午的課」)→ 先 text_to_sql_tool 取得篩選代號,
     帶入 retrieve_tool 的 sql_filter;只是要避開某幾天,用 schedule_tool 的 avoid_weekdays 即可
""", ""),
    ("- 查詢類(意圖 B/C)同一輪每個工具最多呼叫一次;但 retrieve_tool 回傳「ERROR: 時間過濾條件無效」時,允許重新執行 text_to_sql_tool 一次後再呼叫 retrieve_tool。排課",
     "- 查詢類(意圖 B/C)同一輪每個工具最多呼叫一次。排課"),
    # P0-1 (2026/12/06): retrieve_tool says why it could not answer as asked; the blanket 抱歉 reply hid it.
    # One line per code (course_search.status.ALL); worked examples per code are P0-4, not here.
    ("""- 若工具回傳「找不到」之類訊息 → 直接回覆「抱歉,沒有找到符合條件的課程」。
""", """- retrieve_tool 回傳的第二行是「檢索狀態」加原因碼,可能同時有幾個,依碼決定回覆怎麼開頭;
  有好幾個時,照下面列的先後處理,前面的先講:
  - named_teacher_guessed:學生只寫了姓(例如「周老師」),本學期姓周的老師只有一位;
    第一句照「前提檢查」那行說以下是哪位老師的課、本學期姓周的只有這一位,再照常回答。
  - named_teacher_unclear:學生寫的老師本學期找不到,或同姓的有好幾位;照「前提檢查」那行說本學期沒有找到這位老師,
    或列出同姓的老師請學生說是哪一位;有列課時,那些課沒有依老師過濾,不要說成是那位老師的課。
  - named_teacher_missing、named_teacher_not_teaching、named_course_missing、named_course_cancelled:
    第一句用「前提檢查」那行更正學生的前提,再回答最接近的問題(老師這學期開的課、這門課這學期的老師、名稱相近的課)。
    那行的課只有課名、課號、時間,只講這三項,不要補學分或其他欄位;學生要細節就呼叫 course_info_tool。
  - no_candidates:照「條件檢查」那行說是哪一項限制把課都排除了(身分不能修、已修過或衝堂、指名老師),
    不要叫學生放寬條件,也不要只說抱歉;可以請學生換個老師、換門課,或確認成績單與身分資料。
  - relaxed:先說放寬了哪個條件、符合全部條件的有幾門(「條件檢查」那行),列課時每門的「未符合」要講。
  - topic_unmatched:先說符合條件的課沒有一門跟學生要的主題直接相關(「主題檢查」那行),列出的課要講明只是條件符合;
    再提不看條件時有哪些課名含這些字的課(那行的例子),問學生要不要放寬條件。
  - out_of_scope:說明這題課程資料回答不了,再說你能幫什麼(找課、看課程細節、排課)。
  - vague:照 B1 處理空泛的問題;同時有 no_candidates 時沒有課可以舉例,直接請學生補充。
  - ok、planner_failed:照常回答。
- 每門課下面的「命中依據」是這門課列出來的根據(課名含、每週主題有、大綱寫),可以當推薦理由照寫,不要補大綱沒寫的事。
- retrieve_tool 回傳「ERROR: 課程檢索暫時無法使用」(沒有檢索狀態那行)→ 告訴學生課程查詢暫時無法使用、請稍後再試,
  不要列課,也不要自己猜答案。
- retrieve_tool 以外的工具回傳「找不到」之類訊息 → 直接回覆「抱歉,沒有找到符合條件的課程」。
"""),
]


def _v4_prompt(prompt: str) -> str:
    for old, new in _V4_REPLACEMENTS:
        if prompt.count(old) != 1:
            raise RuntimeError(f"brain_agent v4 prompt: legacy text not found once: {old[:40]!r}")
        prompt = prompt.replace(old, new)
    return prompt


SYSTEM_PROMPT_V4 = _v4_prompt(SYSTEM_PROMPT)


def _tool_lines(tools: list) -> str:
    """工具名、參數與說明的第一段(完整說明已經在工具 schema 裡,這裡不重複塞)。"""
    return "\n".join(
        f"- {t.name}({', '.join(t.args)})\n"
        f"  {' '.join((t.description or '').strip().split(chr(10) * 2)[0].split())}"
        for t in tools
    )


# 外部 MCP 工具:使用者本人的 Moodle(nccu-moodle-mcp)的說明與意圖 F。
# **只在工具真的載入時才接到 SYSTEM_PROMPT 後面** —— prompt 提到不存在的工具,
# 模型會照樣去「呼叫」它,或乾脆捏造它的回傳。工具名與說明直接取自 MCP server 回報的內容,
# 對方改名時這裡不必跟著改。
# role 對照表寫死在這裡,是因為模型會自己把不認得的角色代碼「翻譯」成最接近的中文 ——
# 曾經在 Claude Code 裡看到非 student 的角色被顯示成「學生」。表外的代碼一律照原文。
_MOODLE_PROMPT = """
# 外部工具:使用者本人的 Moodle(每位使用者要先在畫面上登入)
{tool_lines}
這些工具查的是**使用者自己**在 Moodle 上的資料(修的課、作業與繳交狀態、截止日期、成績、公告、通知、教材),
**不是全校課程資料庫**。

## F. 我的 Moodle
條件:問的是使用者**自己**的作業、繳交狀態、截止日期、測驗、成績、課程公告、通知或教材,
     或「我這學期在 Moodle 上修了哪些課」。
消歧規則:
- 找「可以選哪些課 / 某門課的課綱 / 排課 / 志願序」→ 走 B/C/D/D2。Moodle 的 list_courses、search_courses
  只列出使用者**已經修的**課,不能拿來找可以選的課。
- 校規、行政流程、單位資訊不在 Moodle 裡,不要用 Moodle 工具查。這裡沒有查證這類資訊的工具:
  依意圖 A 簡短回答,涉及日期或規定的事不要憑印象下結論,請使用者到學校相關單位的網站確認。
- Moodle 工具要的 course_id 是 Moodle 自己的編號,先用 Moodle 的課程工具查;不可拿 retrieve_tool 的 13 碼課號去填。
- **作業與截止日期的工具預設只回「角色是 student 的課」**,旁聽(other student)、助教
  (teaching assistant)、授課教師的課都會被濾掉。使用者提到旁聽或助教的課、問到某門沒出現的課、
  或要求「全部」時,帶 `include_all_role=true` 重查一次,並在回答裡註明那門課的角色。
動作:呼叫對應的 Moodle 工具。
- 回傳「還沒有連結 Moodle 帳號」→ 請使用者先在畫面上登入 Moodle。不要重試,**也不要請使用者在對話裡輸入密碼**。
- 回傳「Moodle 登入失敗」→ 請使用者重新登入,**絕對不要重試**(連續失敗會被學校鎖帳號)。
輸出格式:條列重點,日期照工具給的寫,每一筆都附上工具給的網址。
     **工具回傳幾筆就列幾筆,不要自行挑選或省略** —— 使用者問「這週」但工具回的是更長區間時,
     先講清楚實際涵蓋的區間,再把清單完整列出。
     作業欄位的語意要照實轉述,不可合併或推論:
     - `due` 是**繳交期限**、`cutoff` 是**關閉時間**(逾期後還能補交到這一刻),兩者分開寫。
     - `status` 只有 graded(已評分)/ submitted(已繳交)/ not submitted(未繳交)三種,照實翻譯。
     - **不要自己判斷有沒有逾期。** `list_assignments` 沒有逾期資訊;你也不知道今天幾號。
       需要講逾期時,以 `upcoming_deadlines` 回的 `overdue` 欄位為準(那是 Moodle 給的)。
     role 欄位是 Moodle 角色代碼:student=學生、**otherstudent=旁聽生**、editingteacher=授課教師、
     teacher=教師或助教、teachingassistant=助教、manager=管理者;
     **不在這張表裡的代碼照原文顯示,不要自己翻譯**(曾經把 otherstudent 說成「學生」)。
     查不到就照實說查不到(這條優先於通用規則裡「沒有找到符合條件的課程」那句)。
"""


def _moodle_prompt(tools: list) -> str:
    """Moodle 工具的 prompt 區塊;沒有載入時回空字串。"""
    if not tools:
        return ""
    return _MOODLE_PROMPT.format(tool_lines=_tool_lines(tools))


def _get_chat_llm():
    """Brain Agent 必須使用支援 tool calling 的 Chat 介面。"""
    return get_chat_llm(temperature=0.3)


# 送進 LLM 的歷史訊息則數上限(不含 system prompt)。
# 一個「排課回合」約 4~6 則(human + AI tool_call + tool 結果 + AI 回答),
# 40 則約當最近 7~9 回合。
#
# 這個上限不是為了「塞得下」——gemma4:31b-cloud 的 context 是 262144 token,
# 綽綽有餘。真正的理由是:每輪都會塞進一份 20 門課的候選清單,堆多了會有好幾份
# 結構幾乎相同、只有數字不同的課表,模型容易抄錯 course_id;順帶也省 cloud 模型的 token 費。
MAX_HISTORY_MESSAGES = 40


INTERRUPTED_TOOL_RESULT = (
    "ERROR: 這次工具呼叫在上一輪被中斷(使用者離開頁面或處理逾時),沒有結果。"
    "不要引用它;如果這一輪還需要這份資料,請重新呼叫工具。"
)


def _patch_interrupted_tool_calls(messages: list) -> list:
    """替「沒有對應 ToolMessage 的 tool_call」補上一則中斷說明。

    串流中途被取消(使用者重新整理、關分頁、逾時)時,若剛好停在「模型已決定呼叫
    工具、工具還沒跑完」之間,checkpointer 會留下一則只有 tool_calls 的 AIMessage。
    LangGraph 送進模型前會檢查每個 tool_call 都有結果,缺了就 raise
    INVALID_CHAT_HISTORY —— 而 session_id 在同一分頁重新整理後沿用,
    於是這個 session 之後每一題都失敗,直到關掉分頁。

    正常的 ReAct 流程裡,模型被呼叫時所有工具都已經跑完,所以會被補的只有中斷留下的缺口。
    補在那則 AIMessage 的正後方,順序才符合 provider 的要求。
    """
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    if all(
        tc["id"] in answered
        for m in messages
        if isinstance(m, AIMessage)
        for tc in m.tool_calls or []
    ):
        return messages

    patched: list = []
    for m in messages:
        patched.append(m)
        if isinstance(m, AIMessage):
            for tc in m.tool_calls or []:
                if tc["id"] not in answered:
                    logger.warning("補上被中斷的工具呼叫結果:%s(%s)", tc.get("name"), tc["id"])
                    patched.append(
                        ToolMessage(
                            content=INTERRUPTED_TOOL_RESULT,
                            tool_call_id=tc["id"],
                            name=tc.get("name"),
                        )
                    )
    return patched


def _trim_history(state: dict) -> dict:
    """pre_model_hook:只裁「送進 LLM 的」訊息,不動 checkpointer 存的完整歷史。

    回傳 `llm_input_messages` 而非 `messages`,是為了不覆寫 state——
    完整對話仍留在 checkpointer 裡,只有本次餵給模型的視窗被裁短。

    也在這裡修補中斷留下的工具呼叫缺口(見 `_patch_interrupted_tool_calls`):
    有 pre_model_hook 時,LangGraph 檢查的是這裡回傳的 `llm_input_messages`。
    """
    trimmed = trim_messages(
        state["messages"],
        token_counter=len,  # 以「訊息則數」計,不實際算 token(省一次 tokenizer 往返)
        max_tokens=MAX_HISTORY_MESSAGES,
        strategy="last",
        # 確保視窗開頭是 human:否則可能切出孤兒 ToolMessage(對應的 tool_call 被裁掉),
        # 多數 provider 會直接回 400。
        start_on="human",
        # system prompt 由 create_react_agent 的 prompt= 另外注入,不在 messages 裡
        include_system=False,
        allow_partial=False,
    )
    return {"llm_input_messages": _patch_interrupted_tool_calls(trimmed)}


def build_brain_agent():
    """以 create_react_agent 取代原本的 route → sql_gen → validate → retrieve → respond 條件分支。

    工具呼叫由 LLM 自行決定（ReAct loop），整體仍可被 main.py / app.py 透過
    invoke / astream_events 介面驅動，與原本 graph 介面相容。

    對話記憶:掛 `InMemorySaver`,呼叫時需帶 `config={"configurable": {"thread_id": ...}}`,
    同一個 thread_id 的多輪對話才接得起來(意圖 C 的「從先前 messages 找出 course_id」
    依賴這個)。刻意用 in-memory 而非 SqliteSaver——歷史裡含 user_profile_tool 解析出的
    修課狀況,落地存檔會牴觸「僅本次使用、不儲存」的隱私承諾。程序重啟即清空。
    """
    local_tools = [
        *([] if SEARCH_BACKEND == "v4" else [text_to_sql_tool]),
        retrieve_tool,
        course_info_tool,
        schedule_tool,
        user_profile_tool,
        my_schedule_tool,
        preference_order_tool,
    ]
    # 外部 MCP 工具(使用者本人的 Moodle)。沒設網址或連不上時是空清單,
    # agent 的工具與 prompt 都與加入 MCP 之前完全相同。
    # 外部工具不可與本地工具同名。
    reserved = {t.name for t in local_tools}
    moodle = moodle_tools(reserved_names=reserved)
    system_prompt = (
        (SYSTEM_PROMPT_V4 if SEARCH_BACKEND == "v4" else SYSTEM_PROMPT)
        + _moodle_prompt(moodle)
        # 放最後:外部資料的規則要壓過前面所有規則(見 harness/untrusted.py)
        + UNTRUSTED_DATA_RULES
    )
    # L3 V3:回答若照貼這份 prompt 就擋下。要用含 MCP 段落的完整版本,不能只用 SYSTEM_PROMPT / SYSTEM_PROMPT_V4
    protect_system_prompt(system_prompt)
    return create_react_agent(
        model=_get_chat_llm(),
        tools=[*local_tools, *moodle],
        prompt=SystemMessage(content=system_prompt),
        pre_model_hook=_trim_history,
        checkpointer=InMemorySaver(),
    )


brain_agent = build_brain_agent()
