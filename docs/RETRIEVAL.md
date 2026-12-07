# 課程檢索

> 最後確認：2026/12/06。對照程式：CourseLangChain `main`（`4272536`，PR #14 合併後）；
> 對照資料：115-1 學期、`contract.yaml` 第 9 版。
> 舊路徑一節的實測數字是 2026/11/15 在後端容器裡對當時的資料庫（第 8 版）量的，標了日期。
> 文件與程式不一致時，以程式為準，並請更新本文件。

`retrieve_tool` 有兩種實作，由環境變數 `SEARCH_BACKEND`（`paths.py`）選：

| | `v4`（正式環境） | `legacy`（程式預設值，只在回滾時用） |
|---|---|---|
| 程式 | `course_search/`，來自 scheduling_test tag `v5.0`（`2dd2834`）的查詢端 | `tools/retrieve.py` 的 `_RRF_SQL` |
| 資料 | 資料包裡的 `v4` schema（CourseDataPrep `prep.v4`） | `public.course`、`public.course_chunk` |
| 條件 | 規則抽封閉條件，小模型規劃器填開放欄位，直接讀學生原句 | `text_to_sql_tool` 由 Brain Agent 的模型寫成 JSON，再轉成 SQL |
| 主題比對 | e5 向量（`intfloat/multilingual-e5-large-instruct`），GPU 上再用 Qwen3-Reranker-0.6B 重排前 20 名 | BM25（`pdb.jieba`）加 `bge-base-zh-v1.5` 切塊向量，RRF 融合 |
| 偏好 | 依評鑑與大綱的面向分數重新加分 | 沒有 |

正式環境設 `SEARCH_BACKEND=v4`。改回 `legacy` 並重啟就回退。兩種實作回傳同樣格式的清單，
`parse_formatted_docs` 與前端不必跟著改。

---

## v4：正式環境的檢索

### 成果

以下數字都是 scheduling_test 研究環境對 114-2 學期量的，不是正式環境 115-1 的線上實測。兩組題目不同，不能互相比較。

v4 研究（`docs/v4/REPORT.md` §1）：176 題，從論壇真實問句改寫。

| 設定 | 以課程計 nDCG@10 | 一次查詢 |
|---|---|---|
| 當時的線上系統（相當於 legacy） | 0.508 | 4 ms |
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
   規劃器（`V4_PLANNER_MODEL`，預設 `gemma4:e4b`，走 OpenAI 相容端點）只填主題、指名課程與老師、系所、偏好、意圖。
   研究時發現小模型的提示詞每多一條規則，其他欄位就可能變差，所以封閉詞彙全交給規則（REPORT §1）。
   規劃器逾時（`V4_PLANNER_TIMEOUT`，預設 20 秒）或回傳壞掉時，只用原句與規則搜尋。
2. 硬條件當遮罩。符合的課太少時依 `RELAX_ORDER` 逐維放寬：系所、課別（體育、選修等）、學分、評量、星期與時段、時段、
   星期、通識類別、通識、授課語言。放寬了哪些會寫在回傳的條件檢查那一行。
   - 通識類別（人文通識等）和「通識」排在時間之後（2026/12/07）：放掉類別後列出的課不算進那一類，換一天仍然可以修。
   - 「週五下午」這類綁在同一節課的星期與時段（`slot`）會先放掉時段、保留星期。
3. 身分與資格。有上傳成績單時，從 session profile 組出學生身分（`course_search/identity.py`），
   拿掉修不了的班別，已修過或修課中的課也拿掉；限本系、必修灌檔等照列並加註（`course_search/access.py`、`eligibility.py`）。
   指名老師也是遮罩，指名課程是精確課名加分。
4. 主題。在遮罩內用 e5 向量排序；`V4_RERANK` 開時用 Qwen3-Reranker-0.6B 重排前 20 名。字元 BM25 不跑，
   v5 研究拿掉它反而比較好（ROADMAP §7）。
5. 偏好。問句提到負擔、難度、點名、分組等字詞時，依 `v4.aspect` 的 1–5 分重新加分（`planner.py` 的 `PREF_EVIDENCE`
   先確認問句裡真的有相關字詞）。面向分數的來源見 CourseDataPrep 的 `prep.v4.aspects`；
   評論抽出的給分與點名分數經人工抽查不可靠，沒有採用，所以 `aspect` 表沒有 `grading` 分數。規劃器仍會從甜、給分等字詞
   產生給分偏好，但這類偏好不改變排序，回傳的註記會寫偏好依據：沒有這些面向的資料。

### 回傳格式

第一行是規劃器的解讀，例如 `規劃器解讀：主題=人工智慧｜意圖=search`，有放寬條件或規劃器沒有回應時也寫在這行。
之後每門課一行，格式和舊路徑相同；每門課下面縮排的幾行是註記（限本系、大綱未註明評分方式、符合與未符合的條件、
偏好依據）與命中依據，`parse_formatted_docs` 解析時會略過。程式在 `tools/retrieve.py` 的 `format_v4`。

命中依據只用查詢自己的字詞與評量方式的固定詞（課名含、每週主題有、大綱寫、指名的課），不引用大綱原文。
低相關按課判斷：有重排的課看重排機率，其他課（CPU 備援、GPU 路徑排在 rerank_k 之後）看 e5 cosine，兩個門檻分開定；
沒有主題的查詢和指名課程本身不判。給模型的只有 `低相關` 三個字，數字只進 log。
兩個門檻目前都沒有設（2026/12/07），所以不會有課被標成低相關，評估與原因見 `RELEVANCE_THRESHOLDS.md`。

### 啟動檢查與 GPU、CPU

- 啟動時載入一次（`course_search/engine.py`）。資料包裡的文件文字雜湊對不上 `v4.meta.embedding_text_hash`，
  或向量模型不是 `contract.yaml` 的 `v4_embed_model`，就拒絕啟動。
- `V4_DEVICE=auto`：有 CUDA 且可用 VRAM 至少 4 GB 才用 cuda（e5 用 fp16、開重排），否則 cpu（fp32、不重排）。
- GPU 上出 GPU 類錯誤時，同一個請求改由 CPU 上的同一套檢索回答（PR #13）；兩層都失敗時 Agent 收到通用錯誤訊息。
  冷卻、`V4_CPU_FALLBACK`、`GET /api/health` 回傳的欄位，見根目錄 [README](../README.md) 的 `SEARCH_BACKEND=v4` 一節。

### 參數

| 環境變數 | 預設 | 作用 |
|---|---|---|
| `SEARCH_BACKEND` | `legacy` | 正式環境設 `v4` |
| `V4_PLANNER_MODEL` | `gemma4:e4b` | 規劃器 |
| `V4_PLANNER_BASE_URL`、`V4_PLANNER_API_KEY` | 同 `OPENAI_BASE_URL`、`OPENAI_API_KEY` | 規劃器端點 |
| `V4_PLANNER_EXTRA` | `{"reasoning_effort": "none"}` | 規劃器請求多帶的欄位 |
| `V4_PLANNER_TIMEOUT` | 20 | 規劃器一次最多等幾秒，含 429 重試 |
| `V4_DEVICE`、`V4_RERANK` | `auto` | 裝置與重排 |
| `V4_CPU_FALLBACK` | `preload` | GPU 失敗時的 CPU 引擎 |
| `V4_FALLBACK_AFTER`、`V4_FALLBACK_COOLDOWN` | 3、300 | 連續失敗幾次後冷卻幾秒 |

向量模型與維度不是環境變數，寫在 `contract.yaml` 的 `v4_embed_model`、`v4_embed_dim`。
`.env` 只透過 `docker-compose.yml` 的 `environment:` 列出的變數進容器，沒列的不會生效。容器內規劃器的端點讀
`DOCKER_V4_PLANNER_BASE_URL`，沒設時退到 `DOCKER_OPENAI_BASE_URL`。

正式環境的規劃器跑在部署端的 `nccu-ollama`，模型是 `gemma4:e4b`，與預設值相同。

### 測試

`tests/test_cs_*.py`，不需要資料庫或 GPU，逐支用 `-m` 跑：

```sh
for t in tests/test_cs_*.py; do uv run python -m tests.$(basename $t .py); done
```

### 修改 v4 時

- 查詢端從 scheduling_test 移植過來，研究的決策與理由在那邊的 `docs/v4/LAB_NOTEBOOK.md`、`docs/v5/LAB_NOTEBOOK.md`。
  改排序或條件之前，先在 scheduling_test 用同一份評估集量過。
- 資料端（結構化欄位、面向分數、e5 文件向量）在 CourseDataPrep 的 `prep.v4`。換向量模型要在那邊改 `contract.yaml`
  並重建資料包，再把 `contract.yaml` 原樣複製過來。

---

## legacy：舊路徑

`SEARCH_BACKEND=legacy` 時的實作。正式環境不用，保留作為回滾。以下內容只適用於這條路徑。

### 做法

同一句查詢同時做兩種比對，再依名次融合：

| | 字面比對（BM25） | 語意比對（向量） |
|---|---|---|
| 擅長 | 老師名字、課名這類專有名詞 | 換句話說、口語描述 |
| 弱點 | 中文複合詞會被切開 | 放不進語意空間的專有名詞 |
| 實作 | ParadeDB `pg_search`，jieba 分詞 | `pgvector`，`bge-base-zh-v1.5`，每門課切成多塊 |

時段、授課語言、學分等條件由 Brain Agent 先呼叫 `text_to_sql_tool` 寫成 JSON，
程式轉成 SQL 後當作 `sql_filter` 傳給 `retrieve_tool(keyword, top_k, sql_filter)`，在檢索之前就先篩掉不符合的課。
查課預設 `top_k=10`，排課建議 20（`agents/brain_agent.py`）。

### 資料

| 表 / 欄位 | 內容 | 2026/11/15 量測（資料第 8 版） |
|---|---|---|
| `public.course` | 一門課屬於幾個類別就有幾列，`id` 不唯一 | 3,651 列、2,926 門 |
| `course.content_text` | BM25 的對象：課名、英文課名、老師、目標、簡介、進度、評量、書目 | — |
| `course.pk` | BM25 索引用的代理鍵 | — |
| `course.sessions`、`has_morning` 等 | 上課時段與早上、中午、下午、晚上旗標 | — |
| `public.course_chunk` | 向量那一路的對象，每塊一個 768 維向量 | 28,851 塊，2,926 門全部有向量 |

`content_text` 為什麼排除 `teaching_approach`、`ai_policy`、`detail_*`，向量為什麼逐欄切塊、不建 HNSW 索引，
見 [CourseDataPrep 文件](https://github.com/NCCU-AI-SYSTEM/CourseDataPrep/blob/main/docs/README.md)。
`public.course` 本身在 v4 下仍給 `course_info_tool`（大綱原文）、課表面板與課程卡片讀取。

### BM25 這一路

程式：`tools/retrieve.py` 的 `_RRF_SQL`，`bm25_raw` 與 `bm25` 兩段。

- 查詢運算子用 `|||`（OR），不用預設的 `@@@`。`@@@` 對多詞查詢是 AND，對話式的問句（例如我想學怎麼寫程式）會回 0 筆。
- 一門課取最高分。`course` 表一門課有多列，先撈 `RRF_CANDIDATES × 8` 列（`_DUP_FACTOR = 8`），依課號取 `MAX(score)` 後排名。
- jieba 的切法決定比對什麼（2026/11/15 用資料庫的分詞器查）：人工智慧切成人工、智慧、人工智慧，智慧財產的課也會命中；
  資料庫切成資料、庫，含資料的課全部湧進來。

### 向量這一路

程式：`_RRF_SQL` 的 `vec_raw` 與 `vec` 兩段；查詢向量由 `_encode_query` 產生。

- 查詢必須用和建資料時同一個模型編碼（`contract.yaml` 的 `embed_model`），由 `check_contract()` 在啟動時把關。
- 一門課取最接近的一塊（`MIN(dist)`）。先撈 `RRF_CANDIDATES × 16` 塊（`_CHUNK_FACTOR = 16`），合併成課之後排名。
- 沒有向量時退回純 BM25（`_BM25_ONLY_SQL`），並在 log 記一行警告。

### RRF 融合

$$\text{score}(c) = \frac{1}{k + r_{\text{BM25}}(c)} + \frac{1}{k + r_{\text{vec}}(c)}$$

- 只用名次，不用原始分數。BM25 分數與 cosine 距離量綱不同，直接相加沒有意義。
- `k = 60`（`RRF_K`）。k 越大，兩路都排前面的課越容易勝過只在一路排第一的課。
- 只出現在一路的課不會漏掉：`FULL OUTER JOIN` 加 `COALESCE(…, 0)`。
- 每路各取前 50 門（`RRF_CANDIDATES`），融合後依 `rrf DESC` 取 `top_k`。

### 硬條件

程式：`tools/text_to_sql.py` 的 `_pg_json_path`、`tools/constraints.py`。模型只負責寫 JSON，SQL 由程式產生：

```json
{"include_times": [{"weekday": 3, "start_hour": 13, "end_hour": 18}], "lang": "英文", "point_min": 3}
```

| JSON 欄位 | 轉成的 SQL 條件 |
|---|---|
| `include_times`，沒有 `weekday` | `has_afternoon = true` 這類旗標 |
| `include_times`，有 `weekday` | `EXISTS (SELECT 1 FROM jsonb_array_elements(sessions) … )`，時段有重疊就算 |
| `exclude_times` | 同上，加 `NOT` |
| `lang` | `lang = '英文'` |
| `kind` | `kind = 2`（只接受 1 到 4，其他值丟掉） |
| `point_min` / `point_max` | `point >= …` / `point <= …` |
| `unit` | `unit ILIKE '%…%'` |

- 抽取用 `get_chat_llm(extract=True)`：關掉 thinking、限制輸出長度（`utils/llm.py`）。
- `kind=0` 會被丟掉。模型常把沒問到的欄位填 0，而 115-1 有 46 門 `kind=0` 的課（`constraints.py` 的註解）。
- 條件在兩路的 `LIMIT` 之前就套用，候選從符合條件的課裡挑。
- 解析失敗時回 `ERROR: …`，系統提示允許重跑一次 `text_to_sql_tool`。

排課的避開星期五不走這條路，是 `schedule_tool` 的 `avoid_weekdays` 參數。

### 參數

| 設定 | 預設 | 位置 |
|---|---|---|
| `RRF_K` | 60 | 環境變數，`paths.py` |
| `RRF_CANDIDATES` | 50 | 環境變數，`paths.py` |
| `EMBED_DEVICE` | `cpu` | 環境變數；只算一句話，CPU 就夠 |
| `_DUP_FACTOR`、`_CHUNK_FACTOR` | 8、16 | `tools/retrieve.py` |

### 離線評估（未合併）

malingsuo 在 2026/10/18 做過 legacy 的離線評估：60 題，查老師名字與查精確課名各 30 題，相關性由規則標註。

| 方法 | Recall@10 | MRR@10 | nDCG@10 |
|---|---|---|---|
| 只用 BM25 | 0.894 | 0.687 | 0.761 |
| 只用向量 | 0.753 | 0.755 | 0.721 |
| 混合（RRF k=60） | 0.954 | 0.855 | 0.853 |

向量查老師名字的 Recall@10 只有 0.506，BM25 查課名 0.833，融合後兩種題型都在 0.94 以上。
只涵蓋字面型的查詢，主題與口語長句兩種題型沒有標註。
評估程式在 `docs/retrieval` 分支的 `evaluation/`，沒有合併進 `main`，這裡的數字無法在 `main` 上重跑。

### 實測案例（2026/11/15）

在後端容器裡直接呼叫 `_pg_retrieve(keyword, 5, sql_filter)`，不經過語言模型：

| 查詢 | 前 5 名 | 解讀 |
|---|---|---|
| 人工智慧 | 人工智慧方法與工具 ×2、計算思維與人工智慧 ×2、人工智慧實務專題 | 字面與語意一致 |
| 一位老師的名字 | 第 1、4 名是他開的課，其餘三門無關 | BM25 找到名字，向量那一路只帶進雜訊 |
| 資料庫 | 資料分析與程式設計入門 ×4、生活中的資訊資源與應用 | 複合詞被切開；兩門資料庫應用排第 10、11 名 |
| 想學統計但數學不太好 | 教育統計學、傳播統計、多變量分析 ×2、數值分析 | 抓到統計，數學不太好沒有反映在排序上 |
| 人工智慧 + 星期三下午 | 媒體科技與創新法律、資料科學核心技術專題… | 符合時段的 340 門裡課名與 AI 相關的只有 2 門，其餘用弱相關的課補滿 |

### 已知問題

1. `sql_filter` 原樣接進 SQL，而且資料庫用超級使用者連線。`sql_filter` 由模型填寫，直接以字串插入查詢（`_pg_retrieve`）；
   `constraints.py` 的 `unit` 與 `lang` 也是字串插入；連線帳號是 `postgres`（`docker-compose.yml`）。
   經由提示詞注入，模型可能在 `sql_filter` 裡放進任意 SQL。v4 不收 `sql_filter`，沒有這個問題；
   改回 legacy 時要注意。改法：唯讀角色連線，`retrieve_tool` 改收 JSON，字串值改用參數綁定。
2. 沒有相關度門檻，條件很嚴時用弱相關的課補滿 `top_k`。
3. 複合詞切詞（資料庫切成資料與庫）。
4. 同分時順序不固定：`_RRF_SQL` 最後的 `ORDER BY rrf DESC` 沒有次要排序，可補上 `, id`。
5. 檢索 SQL 與 `constraints_to_where` 沒有單元測試。

---

## 兩條路共用的部分

### 輸出與前端

- `main.py` 的 `astream` 在 `retrieve_tool` 結束時，用 `parse_formatted_docs` 把回傳文字解析成結構化資料，
  以 `{"type": "courses", …}` 經 SSE 送給前端，課號不經模型轉述。同一輪查兩次時以課號去重。
- 課號格式由 `tools/course_code.py` 統一定義。115-1 有 133 門課的科目代號含大寫字母（例如 `ZU1850001`、`044M01001`），
  PR #12 之前解析、補學期、志願序查表都只收數字，這些課拿不到候選卡片。
- 前端點課程卡片時呼叫 `GET /api/courses/{course_id}`（`tools/course_info.py`）：格式不對回 400、找不到回 404、
  SQLite 模式回 501、資料庫連不上回 503。
- 查課程細節走 `course_info_tool`：只收課號，課名先用 `retrieve_tool` 查（指名加分）。結構化欄位讀 v4，大綱原文讀 `public.course`；只查 contract 的學期，其他學期的課號只回提示。

### 改輸出格式時

`retrieve_tool` 的輸出格式（`_format_rows`、`format_v4`）與 `parse_formatted_docs` 的正規表示式要一起改，否則前端卡片會消失。

### 最近修正

- 英文字母課號（PR #12，2026/12/06 合併）：見上面輸出與前端一節。
- 工具內部的模型輸出被當成答案顯示（`75b5764`，2026/12/04）。legacy 的 `text_to_sql_tool` 內部那次模型呼叫回的 JSON
  會出現在畫面上。`main.py` 的 `astream` 改為記住正在執行的工具，略過父節點是工具的模型輸出。

## 檔案地圖

| 檔案 | 內容 |
|---|---|
| [`tools/retrieve.py`](../tools/retrieve.py) | `retrieve_tool` 兩種實作、`_RRF_SQL`、`format_v4`、`parse_formatted_docs`、GPU 失敗改用 CPU |
| [`course_search/`](../course_search/) | v4：`pipeline.py`（流程）、`slots.py`（規則）、`planner_open.py`（規劃器）、`engine.py`（載入與檢查）、`access.py`、`eligibility.py`、`identity.py`（身分與資格）、`reranker.py`、`device.py` |
| [`tools/text_to_sql.py`](../tools/text_to_sql.py)、[`tools/constraints.py`](../tools/constraints.py) | legacy 的條件抽取與 JSON 轉 SQL |
| [`tools/course_code.py`](../tools/course_code.py) | 課號與科目代號的定義 |
| [`tools/course_info_tool.py`](../tools/course_info_tool.py)、[`tools/course_info_core.py`](../tools/course_info_core.py)、[`tools/course_info.py`](../tools/course_info.py) | 課程細節工具、課程卡片 API |
| [`main.py`](../main.py) | `astream`：側通道送出候選課程與排課方案 |
| [`agents/brain_agent.py`](../agents/brain_agent.py) | 系統提示；`SEARCH_BACKEND=v4` 時換成不含 `text_to_sql_tool` 的版本 |
| [`paths.py`](../paths.py) | `SEARCH_BACKEND`、`V4_*`、`RRF_*`、`contract.yaml` 讀取 |
| [`contract.yaml`](../contract.yaml) | 資料契約（從 CourseDataPrep 原樣複製） |

另見：[CourseDataPrep 文件](https://github.com/NCCU-AI-SYSTEM/CourseDataPrep/blob/main/docs/README.md)（資料怎麼建出來）。
