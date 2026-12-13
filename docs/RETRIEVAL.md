# 課程檢索

> 最後確認：2026/12/07。對照程式：CourseLangChain `refactor/remove-legacy-search`（移除舊檢索之後）；
> 對照資料：115-1 學期、`contract.yaml` 第 10 版。
> 文件與程式不一致時，以程式為準，並請更新本文件。

`retrieve_tool` 只有一種實作：

| | |
|---|---|
| 程式 | `course_search/`，來自 scheduling_test tag `v5.0`（`2dd2834`）的查詢端 |
| 資料 | 資料包裡的 `course_struct` schema（CourseDataPrep `prep.struct`） |
| 條件 | 規則抽封閉條件，小模型規劃器填開放欄位，直接讀學生原句 |
| 主題比對 | e5 向量（`intfloat/multilingual-e5-large-instruct`），GPU 上再用 Qwen3-Reranker-0.6B 重排前 20 名 |
| 偏好 | 依評鑑與大綱的面向分數重新加分 |

舊的 BM25 加 `bge-base-zh-v1.5` 切塊向量的 RRF 檢索（`SEARCH_BACKEND=legacy`、`text_to_sql_tool`）與 SQLite/FAISS
路徑在 2026/12 移除，沒有留備援。要看舊做法請查 git 歷史（`dbe3562` 的 `tools/retrieve.py`、`tools/text_to_sql.py`、
本文件的 legacy 一節）。

---

## 正式環境的檢索

### 成果

以下數字都是 scheduling_test 研究環境對 114-2 學期量的，不是正式環境 115-1 的線上實測。兩組題目不同，不能互相比較。

v4 研究（`docs/v4/REPORT.md` §1）：176 題，從論壇真實問句改寫。

| 設定 | 以課程計 nDCG@10 | 一次查詢 |
|---|---|---|
| 當時的線上系統（BM25 加 bge 向量，已移除） | 0.508 | 4 ms |
| v4 研究設定，gemma4:12b 規劃 | 0.864 | 0.86 s |

v5 建議設定（`docs/v5/ROADMAP.md` §7，2026/11/02）：R 子集 194 題（排除無法回答的題，`docs/v5/LAB_NOTEBOOK.md`）。

| 設定 | 以課程計 nDCG@10 | 一次查詢 p50 |
|---|---|---|
| GPU：e4b 規劃加規則、只用 e5、重排 | 0.899 | 366 ms |
| 只有 CPU：不重排 | 0.876 | e4b 1.2–1.4 秒 |

v5 的規則是看著 R 子集的句子寫的，這兩個數字偏高（LAB_NOTEBOOK 自己也這樣註明），不能和 v4 的 0.864 直接比；
ROADMAP 也寫明之後重跑的數字和 §7 的 0.899 不能直接比。

`course_search/` 移植的是 v5 建議設定。最大的差距在有硬條件的題目：線上系統 nDCG 0.279，v4 研究設定 0.757 以上
（REPORT §1），原因是條件交給資料比對，不交給檢索去猜。報告在
[scheduling_test](https://github.com/NCCU-AI-SYSTEM/scheduling_test) 的 `docs/v4/REPORT.md` 與 `docs/v5/ROADMAP.md`。

### 一次查詢怎麼走

```mermaid
flowchart TD
    U["使用者：星期三下午有什麼 AI 相關的課？"] --> A["Brain Agent（ReAct）"]
    A -->|"retrieve_tool(query=原句, top_k)"| P["規則（slots.py）＋規劃器（planner_open.py）"]
    P --> M["硬條件遮罩，不夠時逐維放寬"]
    M --> I["學生身分與修課資格（有上傳成績單時）"]
    I --> D["e5 向量排序；GPU 上重排前 20 名"]
    D --> F["偏好加分（aspect 表）"]
    F -->|"規劃器解讀＋編號清單＋每門課的註記"| A
    F -.->|"側通道：候選課程（課號不經模型轉述）"| UI["前端畫面"]
```

順序寫在 `course_search/pipeline.py` 的檔頭：

1. 規劃。規則（`course_search/slots.py`）抽星期、時段、授課語言、學分、課別、通識類別，否定詞依子句判斷；
   規劃器（`PLANNER_MODEL`，預設 `gemma4:e4b`，走 OpenAI 相容端點）只填主題、指名課程與老師、系所、偏好、意圖。
   研究時發現小模型的提示詞每多一條規則，其他欄位就可能變差，所以封閉詞彙全交給規則（REPORT §1）。
   規劃器排不到位子、逾時、出錯或回傳壞掉時什麼都不搜，這一題回忙碌錯誤（`planner_busy`、`planner_unavailable`，
   見根目錄 README）。2026/12/07 以前是改用原句與規則搜尋。
2. 硬條件當遮罩。符合的課太少時依 `RELAX_ORDER` 逐維放寬：系所、課別（體育、選修等）、學分、評量、星期與時段、時段、
   星期、通識類別、通識、授課語言。放寬了哪些會寫在回傳的條件檢查那一行。
   - 通識類別（人文通識等）和「通識」排在時間之後（2026/12/07）：放掉類別後列出的課不算進那一類，換一天仍然可以修。
   - 「週五下午」這類綁在同一節課的星期與時段（`slot`）會先放掉時段、保留星期。
   - 課別或通識類別放寬之後，仍符合原本類別的課排在不符合的前面（2026/12/08）；它們不在前 50 名候選時，
     最多再併入 10 門通過其他條件的同類課。大綱未註明的課仍排在後面。
3. 身分與資格。有上傳成績單時，從 session profile 組出學生身分（`course_search/identity.py`），
   拿掉修不了的班別，已修過或修課中的課也拿掉；限本系、必修灌檔等照列並加註（`course_search/access.py`、`eligibility.py`）。
   指名老師也是遮罩，指名課程是精確課名加分。
4. 主題。在遮罩內用 e5 向量排序；`SEARCH_RERANK` 開時用 Qwen3-Reranker-0.6B 重排前 20 名。字元 BM25 不跑，
   v5 研究拿掉它反而比較好（ROADMAP §7）。
5. 偏好。問句提到負擔、難度、點名、分組等字詞時，依 `course_struct.aspect` 的 1–5 分重新加分（`planner.py` 的 `PREF_EVIDENCE`
   先確認問句裡真的有相關字詞）。面向分數的來源見 CourseDataPrep 的 `prep.struct.aspects`；
   評論抽出的給分與點名分數經人工抽查不可靠，沒有採用，所以 `aspect` 表沒有 `grading` 分數。規劃器仍會從甜、給分等字詞
   產生給分偏好，但這類偏好不改變排序，回傳的註記會寫偏好依據：沒有這些面向的資料。

### 回傳格式

第一行是規劃器的解讀，例如 `規劃器解讀：主題=人工智慧｜意圖=search`，有放寬條件時也寫在這行。
之後每門課一行；每門課下面縮排的幾行是註記（限本系、大綱未註明評分方式、符合與未符合的條件、
偏好依據）與命中依據，`parse_formatted_docs` 解析時會略過。程式在 `tools/retrieve.py` 的 `format_results`。

命中依據只用查詢自己的字詞與評量方式的固定詞（課名含、每週主題有、大綱寫、指名的課），不引用大綱原文。
低相關按課判斷：有重排的課看重排機率，其他課（CPU 備援、GPU 路徑排在 rerank_k 之後）看 e5 cosine，兩個門檻分開定；
沒有主題的查詢和指名課程本身不判。給模型的只有 `低相關` 三個字，數字只進 log。
兩個門檻目前都沒有設（2026/12/07），所以不會有課被標成低相關，評估與原因見 `RELEVANCE_THRESHOLDS.md`。

### 啟動檢查與 GPU、CPU

- 啟動時載入一次（`course_search/engine.py`）。資料包裡的文件文字雜湊對不上 `course_struct.meta.embedding_text_hash`，
  或向量模型不是 `contract.yaml` 的 `embed_model`，就拒絕啟動。
- `SEARCH_DEVICE=auto`：有 CUDA 且可用 VRAM 至少 4 GB 才用 cuda（e5 用 fp16、開重排），否則 cpu（fp32、不重排）。
- GPU 上出 GPU 類錯誤時，同一個請求改由 CPU 上的同一套檢索回答（PR #13）；兩層都失敗時 Agent 收到通用錯誤訊息。
  冷卻、`SEARCH_CPU_FALLBACK`、`GET /api/health` 回傳的欄位，見根目錄 [README](../README.md) 的「檢索怎麼做的」一節。

### 參數

| 環境變數 | 預設 | 作用 |
|---|---|---|
| `PLANNER_MODEL` | `gemma4:e4b` | 規劃器 |
| `PLANNER_BASE_URL`、`PLANNER_API_KEY` | 同 `OPENAI_BASE_URL`；金鑰只在端點相同時沿用 `OPENAI_API_KEY`，否則不送 | 規劃器端點 |
| `PLANNER_EXTRA` | `{"reasoning_effort": "none"}` | 規劃器請求多帶的欄位 |
| `PLANNER_TIMEOUT` | 15 | 規劃器一次最多等幾秒；逾時不重試，連線錯誤重試 1 次 |
| `PLANNER_MAX_CONCURRENT` | 2 | 同時送給規劃器的請求上限 |
| `PLANNER_QUEUE_WAIT` | 15 | 滿了排隊最多等幾秒，等不到回 `planner_busy` |
| `PLANNER_MAX_QUEUE` | 20 | 最多幾個請求同時排隊，再多立刻回 `planner_busy` |
| `SEARCH_DEVICE`、`SEARCH_RERANK` | `auto` | 裝置與重排 |
| `SEARCH_CPU_FALLBACK` | `preload` | GPU 失敗時的 CPU 引擎 |
| `SEARCH_FALLBACK_AFTER`、`SEARCH_FALLBACK_COOLDOWN` | 3、300 | 連續失敗幾次後冷卻幾秒 |

舊名稱（`V4_*`、`DOCKER_V4_PLANNER_BASE_URL`、`SEARCH_BACKEND`）留在 `.env` 或 compose 時，`paths.py` 拒絕啟動並列出新名稱；
`USE_SQLITE`、`EMBED_DEVICE`、`RRF_K`、`RRF_CANDIDATES` 已經沒有作用，只記一行 warning。

向量模型與維度不是環境變數，寫在 `contract.yaml` 的 `embed_model`、`embed_dim`。
`.env` 只透過 `docker-compose.yml` 的 `environment:` 列出的變數進容器，沒列的不會生效。容器內規劃器的端點讀
`DOCKER_PLANNER_BASE_URL`，沒設時退到 `DOCKER_OPENAI_BASE_URL`。

正式環境的規劃器原本跑在部署端的 `nccu-ollama`，模型是 `gemma4:e4b`，與預設值相同。2026/12/07 起改用
llama.cpp 上的 `qwen3.8-flash-next`，`PLANNER_EXTRA` 用 `{"chat_template_kwargs": {"enable_thinking": false}}`
關掉思考（llama.cpp 不認 `reasoning_effort`），沒有備援。p15 的比較：指名課程 qwen 35/54、e4b 12/54，
qwen 延遲 p50 2.64 秒、p95 3.80 秒（2 個並行）。

### 測試

`tests/test_cs_*.py`，不需要資料庫或 GPU，逐支用 `-m` 跑：

```sh
for t in tests/test_cs_*.py; do uv run python -m tests.$(basename $t .py); done
```

### 修改檢索時

- 查詢端從 scheduling_test 移植過來，研究的決策與理由在那邊的 `docs/v4/LAB_NOTEBOOK.md`、`docs/v5/LAB_NOTEBOOK.md`。
  改排序或條件之前，先在 scheduling_test 用同一份評估集量過。
- 資料端（結構化欄位、面向分數、e5 文件向量）在 CourseDataPrep 的 `prep.struct`。換向量模型要在那邊改 `contract.yaml`
  並重建資料包，再把 `contract.yaml` 原樣複製過來。

---

## 輸出與相關工具

### 輸出與前端

- `main.py` 的 `astream` 在 `retrieve_tool` 結束時，用 `parse_formatted_docs` 把回傳文字解析成結構化資料，
  以 `{"type": "courses", …}` 經 SSE 送給前端，課號不經模型轉述。同一輪查兩次時以課號去重。
- 送 courses 之前，`retrieve_tool` 用 LangChain 的 custom event 送出篩選過程（`tools/search_progress.py`），
  `astream` 轉成 `{"type": "search", …}`：抽出的條件、全部課程經過硬性限制與每個條件後剩幾門（`SearchDiag.funnel`，
  時間條件先算，只供顯示，檢索本身仍一次套用所有條件）、放寬了哪項、怎麼排序。
- 課號格式由 `tools/course_code.py` 統一定義。115-1 有 133 門課的科目代號含大寫字母（例如 `ZU1850001`、`044M01001`），
  PR #12 之前解析、補學期、志願序查表都只收數字，這些課拿不到候選卡片。
- 前端點課程卡片時呼叫 `GET /api/courses/{course_id}`（`tools/course_info.py`）：格式不對回 400、找不到回 404、
  資料庫連不上回 503。
- 查課程細節走 `course_info_tool`：只收課號，課名先用 `retrieve_tool` 查（指名加分）。結構化欄位讀 `course_struct`，大綱原文讀 `public.course`；只查 contract 的學期，其他學期的課號只回提示。

### 改輸出格式時

`retrieve_tool` 的輸出格式（`format_results`）與 `parse_formatted_docs` 的正規表示式要一起改，否則前端卡片會消失。

### 最近修正

- 英文字母課號（PR #12，2026/12/06 合併）：見上面輸出與前端一節。
- 工具內部的模型輸出被當成答案顯示（`75b5764`，2026/12/04）。當時 `text_to_sql_tool` 內部那次模型呼叫回的 JSON
  會出現在畫面上。`main.py` 的 `astream` 改為記住正在執行的工具，略過父節點是工具的模型輸出；這個過濾留著。

## 檔案地圖

| 檔案 | 內容 |
|---|---|
| [`tools/retrieve.py`](../tools/retrieve.py) | `retrieve_tool`、`format_results`、`parse_formatted_docs`、GPU 失敗改用 CPU |
| [`course_search/`](../course_search/) | `pipeline.py`（流程）、`slots.py`（規則）、`planner_open.py`（規劃器）、`engine.py`（載入與檢查）、`access.py`、`eligibility.py`、`identity.py`（身分與資格）、`reranker.py`、`device.py` |
| [`tools/course_code.py`](../tools/course_code.py) | 課號與科目代號的定義 |
| [`tools/course_info_tool.py`](../tools/course_info_tool.py)、[`tools/course_info_core.py`](../tools/course_info_core.py)、[`tools/course_info.py`](../tools/course_info.py) | 課程細節工具、課程卡片 API |
| [`main.py`](../main.py) | `astream`：側通道送出候選課程與排課方案 |
| [`agents/brain_agent.py`](../agents/brain_agent.py) | 系統提示 |
| [`paths.py`](../paths.py) | `PLANNER_*`、`SEARCH_*`、`contract.yaml` 讀取 |
| [`contract.yaml`](../contract.yaml) | 資料契約（從 CourseDataPrep 原樣複製） |

另見：[CourseDataPrep 文件](https://github.com/NCCU-AI-SYSTEM/CourseDataPrep/blob/main/docs/README.md)（資料怎麼建出來）。
