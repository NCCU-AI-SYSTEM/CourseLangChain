# CourseLangChain 文件

> 最後確認：2026/12/06，對照 `origin/main`（`4272536`，PR #14 合併後）。
> 文件與程式不一致時，以程式為準，並請更新本文件。

政大選課助理的後端：接收學生的中文問題，由對話 agent 決定要查課、看課綱、排課表、查志願序或查 Moodle，
再把結果寫成回答，以 SSE 串流給前端。

---

## 摘要

學生不必記得課號或查詢語法，直接問我想修資訊相關的課，幫我排 15 學分，避開星期五。
語言模型負責理解問題、選擇要用的功能、把結果寫成回答；衝堂、學分加總、課號由程式處理，課號不經過模型轉述。

| 項目 | 現況 |
|---|---|
| 課程資料 | `contract.yaml` 的學期（115-1），資料包由 CourseDataPrep 產生 |
| 課程檢索 | 規則加小模型規劃器、e5 向量、GPU 上重排，見[課程檢索](RETRIEVAL.md) |
| 功能 | 查課、看課綱、排課表、管理課表、查志願序、讀成績單、查 Moodle 作業與成績 |
| 語言模型 | Brain Agent 與規劃器都走 OpenAI 相容端點（LiteLLM、Gemini、Ollama 等，寫法見 `.env.example`） |
| 安全 | 輸入清理、步數與錯誤防護、輸出驗證三層（`harness/`） |

## 在系統中的位置

```mermaid
flowchart LR
    NC["NCCUCourse<br/>課程爬蟲"] -->|"SQLite"| DP["CourseDataPrep<br/>建索引、出資料包"]
    DP -->|"data.sql.gz + contract.yaml"| BE["CourseLangChain<br/>後端與對話 agent"]
    PD["CoursePreferenceData（私有）<br/>志願序資料"] -->|"JSONL"| BE
    MM["nccu-moodle-mcp<br/>Moodle MCP server"] -->|"MCP"| BE
    BE -->|"SSE / REST"| FE["CourseLangChain-frontend<br/>網頁介面"]
    ALL["CourseLangChain-all<br/>部署"] -.->|"submodule"| BE
    ALL -.->|"submodule"| FE
    classDef here fill:#fde68a,stroke:#b45309,stroke-width:2px;
    class BE here;
```

---

## 功能與對應程式

| 功能 | 工具（模型可呼叫） | 程式 |
|---|---|---|
| 查課（列出多門候選） | `retrieve_tool` | [`tools/retrieve.py`](../tools/retrieve.py)、[`course_search/`](../course_search/)，詳見 [RETRIEVAL.md](RETRIEVAL.md) |
| 用課號看課程細節、比較幾門課（只收課號，課名先經 `retrieve_tool`） | `course_info_tool` | [`tools/course_info_tool.py`](../tools/course_info_tool.py)、[`tools/course_info_core.py`](../tools/course_info_core.py) |
| 排課表（不衝堂、學分達標） | `schedule_tool` | [`tools/schedule_tool.py`](../tools/schedule_tool.py)、[`tools/scheduler.py`](../tools/scheduler.py) |
| 讀寫右側課表面板 | `my_schedule_tool` | [`tools/my_schedule.py`](../tools/my_schedule.py)、[`tools/session_schedule.py`](../tools/session_schedule.py) |
| 志願序要排第幾、選上機率 | `preference_order_tool` | [`tools/preference_order.py`](../tools/preference_order.py)、[`tools/preference_survival.py`](../tools/preference_survival.py)（存活分析），資料在 [`data/`](../data/) |
| 讀成績單（去識別化） | `user_profile_tool` | [`tools/user_profile.py`](../tools/user_profile.py)、[`tools/transcript_parser.py`](../tools/transcript_parser.py) |
| Moodle 作業、成績、公告 | 由 MCP server 提供 | [`tools/mcp_tools.py`](../tools/mcp_tools.py)、[`tools/session_moodle.py`](../tools/session_moodle.py) |
| 課程卡片（前端點開的詳細資料） | 不經模型，REST API | [`tools/course_info.py`](../tools/course_info.py) |

對話 agent 是 LangGraph 的 `create_react_agent`，系統提示與工具接線在 [`agents/brain_agent.py`](../agents/brain_agent.py)。
串流與側通道（進度提示、候選課程、排課方案）在 [`main.py`](../main.py) 的 `astream`。

---

## 開發者指南

### 啟動

- 安裝、放資料、換資料版本（`ops.deploy`）：[SETUP.md](SETUP.md)
- 本機從零啟動：[START.md](START.md)
- 快速開始與檢索的 GPU、CPU 行為：根目錄 [README](../README.md)

後端啟動時要載入 e5、重排模型與 CPU 備援引擎，`docker ps` 顯示 Up 不代表就緒。確認方式：

```sh
until curl -sf http://localhost:8000/api/health >/dev/null; do sleep 2; done; echo 後端就緒
```

`/api/health` 回傳選到的裝置、重排開關、課程數、學期與 GPU、CPU 兩層的狀態。

### 設定

`.env` 只透過 `docker-compose.yml` 的 `environment:` 列出的變數進容器，沒列的不會生效；連到主機上服務的位址用
`DOCKER_` 開頭的變數（例如 `DOCKER_OPENAI_BASE_URL`、`DOCKER_PLANNER_BASE_URL`）。
Brain Agent 的模型讀三個變數：`OPENAI_BASE_URL`、`OPENAI_API_KEY`、`OPENAI_MODEL`（[`utils/llm.py`](../utils/llm.py)）；
另有 `BRAIN_REASONING_EFFORT` 控制 thinking：空白不送 `reasoning_effort`（端點預設），`none` 關掉，打錯字時開機失敗（[`paths.py`](../paths.py)）；
規劃器另有 `PLANNER_*`，見 [RETRIEVAL.md](RETRIEVAL.md#參數)。
改了 `.env` 要 `docker compose --profile app up -d --force-recreate app`；改了程式要加 `--build`。

### 目錄

```
agents/        對話 agent 與系統提示
tools/         模型可呼叫的工具，以及課表、Moodle、成績單的 session 狀態
course_search/ 課程檢索（來自 scheduling_test v5.0）
harness/       三層防護：L1 輸入清理、L2 步數與錯誤防護、L3 輸出驗證
utils/         LLM 建立、時間代碼解析、分詞
ops/           線上換資料包（ops.deploy）
mcp_servers/   MCP 的假 server，給測試與本機開發用
data/          志願序資料（從 CoursePreferenceData 複製）
db/init/       資料庫第一次啟動時還原的資料包
tests/         測試（獨立腳本，不依賴 pytest）
app.py         FastAPI 入口
main.py        CourseLangGraph：串流、側通道、三層防護的接線
paths.py       所有設定的唯一讀取點
contract.yaml  資料契約（從 CourseDataPrep 原樣複製，不要在這裡改）
```

### API

| 方法與路徑 | 用途 |
|---|---|
| `GET /api/ask?question=…&session_id=…` | 對話，SSE 串流 |
| `GET /api/health` | 檢索的裝置與 GPU、CPU 兩層的狀態 |
| `GET /api/terms` | 可選學期(啟動時算一次放記憶體;換資料包時 app 會重建,清單跟著更新) |
| `POST /api/warmup` | 選課助理頁打開時呼叫：Brain 模型不在記憶體就在背景載入（立刻回 202，`status` 為 accepted、already、busy、throttled 或 error）。全域同時一個，查詢 10 秒一次、載入 60 秒一次；每個 session 只在 accepted 後算用掉。模型已載入或 /api/ps 列了別的模型時什麼都不送，不會重設閒置計時（`utils/brain_warmup.py`） |
| `GET /api/courses/{course_id}` | 課程卡片 |
| `GET` / `POST` / `DELETE /api/schedule` | 課表面板的查看、加課、移除 |
| `POST /api/schedule/apply` | 一鍵套用排課方案 |
| `POST /api/preference/chances` | 志願序清單每門課排第 k 志願的選上機率（沒有官方資料的課回 `available: false`） |
| `POST /api/preference/optimize` | 建議排序：期望選上門數最大的排法（通識逐門相加、體育最多算一門；沒有官方資料的課位置不動） |
| `GET` / `POST` / `DELETE /api/profile` | 成績單（只存在記憶體） |
| `GET` / `POST` / `DELETE /api/moodle` | Moodle 登入狀態 |

前端的志願序清單用上面兩個 `/api/preference/*` 路由。欄位型別錯誤回 422，志願序資料檔讀不了回 503。
資料範圍的限制見「已知問題」。

SSE 的 `data` 有兩種：`{"data": "文字"}` 是回答（最後一則是 `SPECIAL_END_TOKEN`）；
`{"type": "status" | "progress" | "search" | "courses" | "plans" | "validation", …}` 是側通道。每 15 秒送一行
`: keepalive`（`app.py` 的 `_HEARTBEAT_SEC`），避免 nginx 判定連線閒置。`progress` 是回答過程的一句話（喚醒模型、
思考、正在做的事、拿到什麼結果）。正在做的事用模板把工具參數與規劃器讀出的欄位翻成人話（`agents/progress_phrases.py`，
例：正在找星期三的機器學習相關的課、正在查「統計學」的評分方式），每種工具兩三種說法輪替；`search` 是一次課程檢索的篩選過程（抽出的條件、每一關剩幾門、放寬了哪項）；
格式寫在 `main.py` 的 `astream` docstring。Brain 端點是 Ollama 時，第一次呼叫前會查同一端點的 `/api/ps`
（1.5 秒逾時，和 Brain 的第一次呼叫同時進行，誰也不等誰），查到沒有任何模型載入才送「正在喚醒模型」；
查不到或列了別的模型都不送。檢索的第一句在規劃器回來之前就送：用規則（`course_search.slots`，不呼叫 LLM）從句子抽到的條件組成，抽不到就用一般說法。模型在工具呼叫旁寫的話只放行中文句子，含英文、工具名、課號或標記的整句不送。這些事件都由既有資料產生，不另外呼叫 LLM。

### 測試

每支測試都是獨立腳本，要用 `-m`。下面是常用的幾支，完整清單見 `tests/`。
`test_schedule_plans`、`test_course_info` 會連 `DATABASE_URL`，要先起資料庫：

```sh
uv run python -m tests.test_contract
uv run python -m tests.test_scheduler
uv run python -m tests.test_schedule_plans          # 要資料庫
uv run python -m tests.test_course_code
uv run python -m tests.test_course_info             # 要資料庫
uv run python -m tests.test_harness_integration
uv run python -m tests.test_mcp_tools
for t in tests/test_cs_*.py; do uv run python -m tests.$(basename $t .py); done   # course_search，不需要資料庫或 GPU
```

一次跑完全部測試，最後印總計；連不上資料庫的測試標成略過：

```sh
uv run python -m tests                 # 全部
uv run python -m tests mcp harness     # 檔名含 mcp 或 harness 的
uv run python -m tests --require-db    # 連不上資料庫就算失敗，動到檢索、課表、課號驗證時在有資料庫的機器上跑
```

GitHub Actions（`.github/workflows/tests.yml`）在 push 與 PR 時跑全部測試。
CI 沒有資料庫，也不下載 embedding 模型。

### 三層防護（`harness/`）

| 層 | 做什麼 | 位置 |
|---|---|---|
| L1 輸入 | 擋提示注入的常見寫法：先做 NFKC、移除零寬字元、去空白再比對，含繁簡中文規則。送給 agent 的是原句（只移除零寬字元）。L1 只負責降噪，保證在 L3 與工具權限 | `harness/input_sanitizer.py` |
| L2 執行 | 步數上限、整體逾時、例外轉成友善訊息、模型沒回答時給保底訊息；invoke 與串流兩條路徑都有。串流在工具執行中被取消時，下一輪送進模型前會補上中斷說明，同一個 session 不會之後每題都失敗 | `harness/agent_wrapper.py`、`agents/brain_agent.py` 的 `_trim_history` |
| L3 輸出 | 先做 grounding：回覆裡的課號、課程表格的時間學分老師要對得上工具輸出，對不上就更正或換成保守回覆（細節見專案根目錄 README 的「輸出驗證(L3)」）。再跑驗證器與改寫器的登記表，`check_output(output, context)` 一次跑完。規則：衝堂（V1）、照貼 system prompt（V3）、外部連結只留 nccu.edu.tw（V4，改寫）、工具呼叫外洩（V5）。原本的 V2（課號必須存在於當期）併進 grounding | `harness/grounding/`、`harness/output_validator.py`、`agents/output_checks.py` |

工具回傳的外部內容（課綱的教師撰寫欄位、MCP 工具的回傳）會包進隨機代碼標記，疑似對 AI 下指令的句子直接移除（`harness/untrusted.py`）。

串流與 invoke 兩條路徑都在最終答案送出前呼叫 `main.py` 的 `_finalize_answer`（grounding 加 `check_output`）。串流的整體逾時在核對開始時會延長 8 秒，留給當期資料庫查詢（最壞約 4 秒）。
改了 system prompt、harness 或換模型之後，用 `evals/redteam/` 的紅隊評測重跑比較，要 LLM 與資料庫（見該目錄的 README）。

### 已知問題

- 排課方案的上課日以 Unicode 排序，會顯示成一三二四（`tools/scheduler.py` 的 `format_schedules_markdown` 與
  `plans_to_dicts`，兩處要一起改）。
- 志願序資料（`data/preference_*.jsonl`）：
  - 停在 114-2，之後學期的分發結果與學生回報還沒補。
  - 這個 repo 沒有產生兩個 JSONL 的腳本，更新要從 CoursePreferenceData 複製過來。
  - Dcard 有解析錯誤，部分列的課名與老師欄切錯位置，用課名或老師查會漏掉或對錯。
  - 官方資料只涵蓋通識與體育，其他課程只列學生回報，不給機率。
  - 大學英文有些學期額滿但官方沒列最後分發志願序。完全沒有門檻的班次不預測；
    有其他學期門檻的班次略過那些學期照算，估計可能偏高。
  - 36 筆「未額滿、有人選上、沒列最後分發志願序」的紀錄顯示成「可能沒人選」，也沒有計入機率。
  - 沒指定時段、只有一班可預測時，機率表沒有標是哪一班。
  - 志願序班次清單的往年 9 碼科目代號可以通過 grounding，回覆寫出它不代表本學期有開。這是刻意放寬。

### 外部 MCP 工具白名單

後端只載入白名單上的 MCP 工具（`tools/mcp_tools.py`），其餘略過，開機時記一行 warning 列出被略過的工具名。
名稱對不上（例如 nccu-moodle-mcp 改了工具名）時，看這行 log 就知道。

| 環境變數 | 預設 | 說明 |
|---|---|---|
| `MOODLE_TOOL_ALLOWLIST` | nccu-moodle-mcp 的 11 個讀取工具（清單見 [mcp_servers/README.md](../mcp_servers/README.md#工具白名單)） | Moodle MCP 允許的工具，逗號分隔 |

設了就整份取代預設，留空用預設。`submit_assignment`（替學生繳交作業）在程式寫死的 deny list（`DENIED_MCP_TOOLS`），
優先於白名單，環境變數列了也不會載入；比對前會正規化，大小寫、全形、空白、零寬字元的變體一樣擋。
Brain Agent 面對所有學生，不能由 LLM 代替學生繳交作業；要開放只能改程式並經過審查。

MCP annotations 是另一道擋：工具標了 `destructiveHint=true` 或 `readOnlyHint=false`，只有環境變數白名單明確列出名稱才載入，
預設名單不算數；沒標 annotations 的照白名單處理（目前 nccu-moodle-mcp 的工具都沒標）。

## 文件索引

| 文件 | 內容 |
|---|---|
| [RETRIEVAL.md](RETRIEVAL.md) | 課程檢索 |
| [decisions/README.md](decisions/README.md) | 決策紀錄（ADR） |
| [SETUP.md](SETUP.md) | 安裝、放資料、換資料版本 |
| [START.md](START.md) | 本機啟動 |
| [ARCHITECTURE_BLUEPRINT.md](ARCHITECTURE_BLUEPRINT.md) | 早期架構藍圖（檢索段落已過時，以 RETRIEVAL.md 為準） |
| [mcp_servers/README.md](../mcp_servers/README.md) | MCP 假 server |
| [weekly-notes/](weekly-notes/) | 週記 |
