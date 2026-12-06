# CourseLangChain

政大課程查詢 / 排課 agent。這個 repo 只負責**查詢**;課程資料的準備(schema、時間欄位、
embedding)在另一個 repo [`course-data-prep`](#資料從哪裡來),產出一份 PostgreSQL 成品(`.sql.gz`)給這邊用。

## 需求

- Docker(跑 PostgreSQL)
- [`uv`](https://github.com/astral-sh/uv) 與 `python >= 3.13`(用到 PEP 702 的 `warnings.deprecated`)
- 一個 OpenAI 相容的 LLM 端點(LiteLLM proxy、Gemini、Ollama `/v1`…,寫法見 `.env.example`)

## 快速開始

已經有課程資料成品(`.sql.gz`)的話:

```sh
cp .env.example .env          # 至少要填 OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL
cp <某處拿到的>data.sql.gz db/init/

docker compose up -d postgres # 首次啟動會自動還原 db/init/ 裡的成品
uv sync
uv run python app.py          # FastAPI,http://localhost:8000/api/ask?question=...
```

CLI 模式:`uv run python main.py`;用 Docker 跑 app:`docker compose --profile app up -d`。

> [!IMPORTANT]
> **完整流程看 [docs/SETUP.md](docs/SETUP.md)** —— 資料準備的每一個步驟、各階段怎麼驗證、
> 以及常見問題(換資料沒生效、容器連不到 LLM、契約不符開不起來…)。
> 沒有 `.sql.gz` 檔、或要重新產生一個學期的資料,請從那份開始看。


# 架構

<img width="984" height="559" alt="image" src="https://github.com/user-attachments/assets/c5ed59e0-442e-4a1b-b03f-e31e3102ca3b" />


## 檢索怎麼做的

PostgreSQL 上的混合檢索,BM25 與向量各跑一次,再用 RRF 融合:

```
score(course) = 1/(60 + BM25名次) + 1/(60 + 向量名次)
```

兩路各自擅長的東西,是量出來的,不是猜的(115-1 實測):

- **BM25**(ParadeDB `pg_search`,分詞器 `pdb.jieba`):字面比對,強在**罕見的專有名詞** ——
  老師名、教科書作者(「Varian」)這種向量放不進語意空間的字。反過來,中文短複合詞是它的弱點:
  jieba 把「資料庫」切成 資料/庫,查詢又是 OR,於是所有含「資料」的課都進來,「資料庫應用」
  反而擠不進前八名。
- **向量**(`pgvector`,逐欄分塊、無索引):語意相近,正好補上那個弱點 —— 同一個「資料庫」
  查詢,「資料庫應用」的 textbook / schedule / evaluation / objective 四塊全排在最前面。
  但它對專有名詞無能為力:單用向量查老師名,回的是一堆不相干的語言課。
- **RRF** 只看名次不看原始分數 —— BM25 分數與 cosine 距離量綱不同,直接相加沒有意義。
  `k=60` 讓「兩路都排前面」贏過「單路第一名」。

> [!IMPORTANT]
> 查詢用的是 `|||`(OR)而**不是**預設的 `@@@`。ParadeDB 的 `@@@` 對多詞查詢預設是
> **AND**,查「我想學怎麼寫程式」會回 **0 筆** —— 對話式輸入正是這個系統的主要用法,
> 用 AND 等於檢索直接失效。

資料庫用 `paradedb/paradedb` 官方 image,`pg_search` 與 `pgvector` 都已內建預編,
不需要自己編任何擴充。

### `SEARCH_BACKEND=v4`(course_search)

上面是預設的舊路徑(`SEARCH_BACKEND=legacy`)。`v4` 改用 `course_search/`,程式來自
scheduling_test v5.0(`2dd2834`)的查詢端,資料是成品裡的 `v4` schema(CourseDataPrep `prep.v4`
建的)。改回 `legacy` 並重啟就回退。

- `retrieve_tool(query, top_k)` 吃學生的原句。規劃器(`V4_PLANNER_MODEL`,預設 `gemma4:e4b`,走
  OpenAI 相容端點)只填主題、指名課程與老師、系所、偏好、意圖;星期、時段、語言、學分、課別、
  通識類別由規則(`course_search/slots.py`)抽。Brain Agent 不再有 `text_to_sql_tool`。
- 規劃器一次請求最多等 `V4_PLANNER_TIMEOUT` 秒(預設 20,含 429 重試)。端點停掉、卡住或回傳壞掉時,
  只用原句與規則搜尋,log 記一行 warning,回傳第一行寫「規劃器沒有回應」。這個上限只管規劃器;
  Brain Agent 的 LLM 呼叫走 `utils/llm.py`,不受影響。
- 只用 e5 向量(`v4_embed_model`),不跑字元 BM25;前 20 名在 GPU 上用 Qwen3-Reranker-0.6B 重排。
- 有上傳成績單時,從 session profile 組出學生身分,過濾修不了的班別並標註限本系、必修灌檔等。
- GPU 優先:`V4_DEVICE=auto` 在有 CUDA 且可用 VRAM >= 4 GB 時用 cuda(e5 用 fp16、開重排),
  否則 cpu(fp32、不重排);`V4_DEVICE` / `V4_RERANK` 可強制。選擇與原因寫進 log,也在
  `GET /api/health` 回傳。
- 啟動時載入一次;成品的文件文字雜湊或向量模型跟這份程式對不上就拒絕啟動。
- GPU 上的 v5 檢索出 GPU 類錯誤(CUDA out of memory、CUDA error)時,同一個請求改由 CPU 上的 v5 回答:
  同一份成品、e5 用 fp32、不重排,沿用 GPU 那次已經跑完的規劃器結果。CPU 引擎共用 GPU 引擎載入的
  成品資料,只多一份 CPU 上的 e5;`V4_CPU_FALLBACK=preload`(預設)啟動時就載入,`lazy` 第一次 GPU
  失敗才載入,`off` 不用。主引擎本來就在 CPU 時沒有第二層。
- CPU 也失敗,或錯誤不是 GPU 類(記憶體、模型檔、資料庫、程式錯誤,兩個引擎都一樣會遇到),Agent 收到
  `ERROR: 課程檢索暫時無法使用，請稍後再試。`,不帶內部細節;錯誤種類、哪一層失敗只寫進 log。
- 冷卻:同一層連續失敗 `V4_FALLBACK_AFTER` 次(預設 3,至少 1)後,`V4_FALLBACK_COOLDOWN` 秒內(預設
  300,0 = 不冷卻)跳過那一層:GPU 冷卻中直接用 CPU,CPU 也在冷卻中就回上面的錯誤訊息。冷卻結束只讓
  一個請求去試,其他請求照舊。log:每次失敗一行 warning(哪一層、種類、`failures=n/N` 或
  `cooldown started`),冷卻結束與恢復各一行 info;冷卻中跳過的請求只記 debug。
- `GET /api/health` 的 `fallback.route` 是下一個請求會走的路:`v5-gpu`、`v5-cpu`(GPU 冷卻中)或
  `unavailable`;另有 `gpu`、`cpu` 兩層各自的冷卻狀態與最近一次失敗的種類和時間、各路徑服務過的請求數
  (`served`)、CPU 引擎是否已載入。不含提問內容與例外訊息。
- 回傳格式與舊路徑相同(`parse_formatted_docs` 與前端不用改)。第一行是規劃器的解讀,每門課下一行
  縮排的是註記(注意事項、符合與未符合的條件、偏好依據),解析時會略過。

## 資料從哪裡來

`course-data-prep` 負責準備資料,而且**自己帶一個 PostgreSQL**(port 5433,與這裡的 5432
並存)。原始課程資料、中間狀態都留在那邊,**這個 repo 只收準備好的成品**:

```sh
# 在 course-data-prep 底下
docker compose up -d postgres         # 起自己的資料庫
LOAD_SQLITE=<爬蟲>.db docker compose --profile load run --rm pgloader
uv run python -m prep.migrate         # 套 DDL、寫 schema_meta
uv run python -m prep.populate_time   # time_raw → 結構化時間欄位
uv run python -m prep.embed           # 逐欄分塊 → 向量(這步吃 GPU)
uv run python -m prep.check           # 出貨前檢查,dump 指令見那邊的 README
```

embedding 刻意放在 host 上跑:Docker Desktop 在 macOS 沒有 GPU passthrough,Linux 要
`nvidia-container-toolkit`,在容器裡跑等於強制用 CPU。逐步說明見 [docs/SETUP.md](docs/SETUP.md)。

### contract.yaml

`contract.yaml` (embedding model, dimension, semester, schema version) is a
**copy that ships with the artifact** and describes what is inside that
`.sql.gz`. course-data-prep writes the same values into the database's
`schema_meta` table; this side compares them at startup and refuses to serve on
a mismatch.

Do not edit it here. Changing the model or semester happens in course-data-prep
— edit, rerun the pipeline, build a new artifact — and then `.sql.gz` and
`contract.yaml` are replaced together.

擋的是這個失敗模式:那邊換了 embedding 模型重新灌資料,這邊沒跟上 —— query 向量與庫裡的
向量來自不同模型,**檢索不會報錯,只會安靜地回一堆語意無關的課**。

## Log 與錯誤回報

程式在 `observability/`,`app.py` 第一行就設定好,所以開機時的紀錄(裝置選擇、CPU 備援預載)也會出現。

- 每行一個 JSON 物件:`ts`、`level`、`logger`、`msg`,請求中另有 `request_id`、`session_hash`、`route`,有例外時另有 `exc_type` 與 `traceback`。設 `LOG_DIR` 時另寫 `app.jsonl`,每天輪替,保留 `LOG_RETENTION_DAYS` 天。
- request id:沿用 nginx 傳來的 `X-Request-ID`(格式不對就重新產生),回應 header 帶回;SSE 的第一個事件是 `{"type": "meta", "request_id": ...}`。出錯時送 `{"data": 給使用者的訊息, "error": 錯誤代碼, "request_id": ...}`,不帶例外訊息:harness 之外的例外,錯誤代碼是例外類別名稱;L2 擋下的失敗是 `timeout`、`recursion_limit` 或例外類別名稱,`data` 是友善訊息。模型最後沒回答時的保底訊息不算錯誤,以一般回答送出。
- Brain Agent 每個工具與模型呼叫的耗時、錯誤種類(`observability/agent_callback.py`),不記輸入與輸出。
- 不會寫出去的東西:提問原文(只記 sha256 前 12 碼與長度)、session id(只記雜湊)、Moodle 帳密、成績單內容、連線字串裡的密碼。這些字串連在例外訊息與 traceback 裡也會換成 `<redacted>`。uvicorn 的存取紀錄關掉了,因為它會記下含提問的網址;改由 middleware 記,不含查詢字串。
- `SENTRY_DSN` 有值時把 ERROR 以上送到 GlitchTip:不送請求內容、查詢字串、cookie、區域變數與使用者;每個事件帶 `request_id` tag,使用者回報畫面上的錯誤編號就找得到。

```bash
docker compose logs nccu-app | jq -c 'select(.level != "INFO")'          # 只看警告與錯誤
docker compose logs nccu-app | jq -c 'select(.request_id == "<錯誤編號>")'  # 一個請求的所有紀錄
```

## 已棄用:`USE_SQLITE=true`

SQLite + FAISS 是 PostgreSQL 之前的舊架構,現在兩邊做的是同一件事。它仍可運作但
**不再是支援對象**,呼叫到會發 `DeprecationWarning`,預計後續版本移除。

新的部署一律用 `USE_SQLITE=false`(預設值)。理由:兩套檢索堆疊會各自漂移 —— 而且已經
漂過一次,PostgreSQL 那邊一度悄悄少了向量融合、退化成純 BM25 都沒人發現。

> `DeprecationWarning` 預設被 Python 藏起來,要看到請跑
> `uv run python -W default::DeprecationWarning app.py`。

## 測試

不依賴 pytest,每支都可以單獨跑。**要用 `-m`**(直接跑檔案路徑會 `ModuleNotFoundError`,
因為專案根目錄不在 `sys.path` 上):

```sh
uv run python -m tests.test_contract
uv run python -m tests.test_observability
uv run python -m tests.test_scheduler
uv run python -m tests.test_schedule_tool
uv run python -m tests.test_regression_fixes
uv run python -m tests.test_harness_integration
uv run python -m tests.test_user_profile
```

`course_search/`(SEARCH_BACKEND=v4)的測試是 `tests/test_cs_*.py`,同樣逐支跑,不需要資料庫或 GPU:

```sh
for t in tests/test_cs_*.py; do uv run python -m tests.$(basename $t .py); done
```

## 前端

**[CourseLangChain-frontend](https://github.com/NCCU-AI-System/CourseLangChain-frontend)**

## Report

[report](https://docs.google.com/document/d/1hH0jlfn79adLXgyjeiVMhIZCQxVbqo9Zi4HFuDOKfxo/edit?usp=sharing)
