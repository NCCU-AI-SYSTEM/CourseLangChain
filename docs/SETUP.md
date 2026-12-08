# 安裝與執行指南

從零到能查詢。整個系統分兩個階段,**分屬兩個 repo**:

| 階段 | 誰要做 | 在哪裡 | 需要 GPU? |
|---|---|---|---|
| **一、資料準備** | 每學期一次,資料維護者 | [`course-data-prep`](../../course-data-prep/README.md) | 建議 |
| **二、執行** | 每個開發者 | 本 repo(以下) | 不用 |

**大部分人只需要階段二。** 拿到別人產好的 `.sql.gz` 就能跑 —— 不用 GPU、不用下載 embedding
模型、也不用碰 `course-data-prep`。

> 沒有 `.sql.gz`、或要重新產生一個學期的資料?
> **完整的資料準備步驟在 [`course-data-prep/README.md`](../../course-data-prep/README.md)**,
> 那裡有逐步說明與每一步的預期輸出。做完之後回到這裡的 2-2。

---

## 事前準備

| 需求 | 說明 |
|---|---|
| Docker | 資料庫一定要用(ParadeDB:PostgreSQL + `pg_search` + `pgvector`) |
| [`uv`](https://github.com/astral-sh/uv) | 在 host 上跑 app 用;純 Docker 跑法可略過 |
| Python ≥ 3.13 | 用到 PEP 702 的 `warnings.deprecated`;`uv` 會自己裝 |
| LLM 端點 | 任何 OpenAI 相容 API:LiteLLM proxy、Gemini、Ollama `/v1`…(寫法見 `.env.example`) |
| Langfuse(可選) | 追蹤用,預設 `http://localhost:3000` |

先確認 LLM 端點連得到(換成你的網址與金鑰):

```sh
curl -s -H "Authorization: Bearer $OPENAI_API_KEY" http://localhost:4000/v1/models
```

用 Ollama 的話,server 一定要這樣起,否則 context 只有 4096、agent 會悄悄失效
(原因見 `.env.example`):

```sh
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

---

# 階段二:執行

## 2-1. 設定

```sh
cp .env.example .env
```

至少要填 `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL`。
設定都寫在 `.env` 裡。

(embedding 模型、維度、學期這些「資料的屬性」不在 `.env`,在 `contract.yaml` ——
要改請看 [course-data-prep](../../course-data-prep/README.md)。)

## 2-2. 放資料

把成品 `.sql.gz` 放進 `db/init/`:

```sh
cp <某處拿到的>data.sql.gz db/init/
```

> [!IMPORTANT]
> **`db/init/` 只放一個資料檔。** 這個目錄會直接掛成容器的 `/docker-entrypoint-initdb.d`,
> entrypoint 會把裡面所有 `.sql` / `.sql.gz` 依**檔名順序全部執行**。放兩份的話兩份都會跑,
> 第二份會因為表已存在而失敗(`ON_ERROR_STOP=1` → 容器起不來)。
>
> 這個 repo **只收準備好的成品**。原始課程 SQL 屬於資料準備階段,請放
> [`course-data-prep`](../../course-data-prep/README.md),不要放這裡。

## 2-3. 起資料庫

```sh
docker compose up -d postgres
docker compose logs postgres | grep initdb
# /usr/local/bin/docker-entrypoint.sh: running /docker-entrypoint-initdb.d/data.sql.gz
```

還原是 postgres 官方 entrypoint 原生做的(`.sql.gz` 會自動 gunzip 後餵給
`psql -v ON_ERROR_STOP=1`),這邊沒有任何自訂腳本。

> [!IMPORTANT]
> restore **只在資料庫第一次建立時**發生(容器 initdb 機制)。之後換新學期的資料包,
> 不要再放進 `db/init/`,用下面的 `ops.deploy`;放進去不會生效,也不會有任何錯誤訊息。

### 換版:`ops.deploy`

資料庫已經在跑之後,新的資料包用這支換上去:

```sh
# .env(本機屬性,見 paths.py 的 DEPLOY_*)
DEPLOY_SOURCE=/srv/course-releases/current      # course-data-prep 的 releases/current,或 http(s) 網址
# DEPLOY_RESTART_CMD 預設 docker compose --profile app up -d --force-recreate app
# DEPLOY_HEALTH_URL  預設 http://localhost:8000/api/terms

uv run python -m ops.deploy deploy      # 有新版才換;同一版什麼都不做,可以放排程
uv run python -m ops.deploy status
uv run python -m ops.deploy rollback    # 切回上一版
```

它把新資料包匯入另一個資料庫 `academic_next`,檢查 `schema_meta` 和資料包附的
`contract.yaml` 一致、有該學期的課,才改名切換(舊的留成 `academic_prev`),
接著換上新的 `contract.yaml` 並重啟 app。重啟後健康檢查沒過,就自動把資料庫和
`contract.yaml` 換回去。匯入與檢查期間服務照常;中斷只有改名(約一秒)加上 app 重啟。

部署之後,伺服器上的 `contract.yaml` 由這支程式管理:它會和 git 裡的版本不同,
不要手動改,也不要 `git checkout` 蓋回去。(手動改了的話,下一次 `deploy` 會依線上
資料庫記錄的 contract 改回並重啟。)`DEPLOY_SOURCE` 只接受本機資料夾或 https 網址。

排程範例(選課期間每天、比資料準備晚一小時)。cron 的 PATH 通常沒有 `uv` 和 `docker`,
所以寫絕對路徑並補上 PATH:

```cron
PATH=/usr/local/bin:/usr/bin:/bin:/home/<user>/.local/bin
17 4 * * * cd /path/to/CourseLangChain && mkdir -p db/releases && uv run python -m ops.deploy deploy >> db/releases/deploy.log 2>&1
```

中途被中斷(重開機、Ctrl-C)的切換,下一次 `deploy` 或 `rollback` 開始時會先整理回一致的狀態;
`status` 只顯示、不修。

檢查資料進去了:

```sh
docker compose exec postgres psql -U postgres -d academic -c \
  "SELECT (SELECT COUNT(DISTINCT id) FROM course) courses,
          (SELECT COUNT(*) FROM course_struct.doc) docs;"
```

檢索讀的是 `course_struct` schema,`course_struct.doc` 是每門課一列的文件與 e5 向量。`course_struct.doc` 是空的資料包,`ops.deploy` 會拒絕切換。

### contract 第 9 版升到第 10 版,以及退回

第 10 版改了 PostgreSQL schema 與契約鍵名,舊程式讀不了新資料包,新程式也讀不了舊的,所以程式和資料要一起換、一起退。

升級:

1. 取得新程式(`git pull`)。伺服器上的 `contract.yaml` 若被 `ops.deploy` 改過而擋住 pull,先 `git checkout contract.yaml`。
2. `uv sync`,`DEPLOY_SOURCE` 指到第 10 版資料包,跑 `uv run python -m ops.deploy deploy`。它換資料庫時一起換上 `contract.yaml`,再重啟 app。
3. 健康檢查沒過時,`ops.deploy` 會把資料庫和 `contract.yaml` 換回第 9 版,但磁碟上的程式還是新版、起不來:把程式切回舊版再重啟 app。

退回第 9 版時,順序要看 `contract.yaml` 放在哪裡。原因是舊程式讀到第 10 版的檔案會啟動失敗。

- 用 repo 內的 `contract.yaml`(預設):**先**把程式切回舊版(`git checkout <舊 commit>`,檔案跟著回到第 9 版)並 `uv sync`,**再**跑 `uv run python -m ops.deploy rollback`。
- 用 `CONTRACT_PATH` 指到 repo 外的檔案:**先**用新程式跑 `DEPLOY_RESTART_CMD= DEPLOY_HEALTH_URL= uv run python -m ops.deploy rollback`(只退資料庫和 contract,不重啟),**再**把程式切回舊版並重啟 app。

線上資料庫如果是 `db/init/` 首次還原來的(沒有 `deploy_info`),`ops.deploy` 切換前會替它補記 contract;`contract.yaml` 已經是新版時,照那個資料庫自己的 `schema_meta` 記,退回時才起得來。

## 2-4. 跑 app —— 兩種方式擇一

### (A) 用 uv 在 host 上跑(預設)

```sh
uv sync
uv run python app.py              # FastAPI,http://localhost:8000
```

CLI 版:`uv run python main.py`

### (B) 用 Docker 跑(不想在本機裝 Python)

```sh
docker compose --profile app up -d
```

> [!NOTE]
> **第一次啟動會慢好幾分鐘。** e5(`intfloat/multilingual-e5-large-instruct`)與重排模型沒有打進
> image,app 啟動時載入,第一次要下載。下載期間 app 還沒就緒,`/api/health` 不會回應。
> 快取放在主機的 HF 快取(見 `docker-compose.yml` 的 volumes),所以只有第一次要等。
> host 上已經有這個模型的話,直接複製更快。
> **`mkdir` 那行不能省** —— `docker cp` 在目標目錄不存在時會把來源*當成*該目錄,
> 結果是模型內容被攤平進 `hub/`,快取看起來有東西卻完全找不到模型:
> ```sh
> docker compose exec -u root app mkdir -p /home/user/.cache/huggingface/hub
> docker cp ~/.cache/huggingface/hub/models--intfloat--multilingual-e5-large-instruct \
>   courselangchain-app-1:/home/user/.cache/huggingface/hub/
> docker compose exec -u root app chown -R user:user /home/user/.cache/huggingface
> # 確認:應該印出 models--intfloat--multilingual-e5-large-instruct
> docker compose exec app ls /home/user/.cache/huggingface/hub
> ```

> [!IMPORTANT]
> **`down` 要帶 `--profile app`。** app 服務在 profile 底下,`docker compose down -v`
> 不帶 profile **不會移除 app 容器** —— 它會活下來繼續跑舊 image 的舊程式碼,
> 而資料庫已經換過了。症狀是查詢報 `column does not exist` 之類、但你確定改過那段碼。
> 換資料或改程式後重來:`docker compose --profile app down -v`。

> [!IMPORTANT]
> 容器用的是 `.env` 裡的 `DOCKER_OPENAI_BASE_URL` / `DOCKER_LANGFUSE_BASE_URL`
> (預設 `host.docker.internal`),**不是** `OPENAI_BASE_URL` / `LANGFUSE_BASE_URL` ——
> 那兩個是 host 用的 `localhost`,帶進容器會變成連容器自己。用 Gemini 這類遠端端點時,
> `DOCKER_OPENAI_BASE_URL` 設成同一個網址即可。
>
> LLM 跑在 host 上(Ollama、LiteLLM)時,它要聽所有介面容器才連得到,否則查詢會回
> 「系統暫時無法處理您的要求」。Ollama 是 `OLLAMA_HOST=0.0.0.0 ollama serve`。

## 2-5. 確認能動

```sh
curl -s --get --data-urlencode "question=我想學怎麼寫程式，推薦一門課" \
     --data "stream=false" http://localhost:8000/api/ask
```

應該會看到程式設計相關的課。這句話刻意挑過:一個字都對不上課名,回得出來就代表向量檢索有在作用。

(別拿某一門課名去驗:課名是逐學期變的,拿某一門課當驗證基準,換個學期就對不上了。)

跑測試(不依賴 pytest;**要用 `-m`**,直接跑檔案路徑會 `ModuleNotFoundError`):

```sh
uv run python -m tests                  # 全部,最後印總計
uv run python -m tests scheduler        # 只跑檔名含 scheduler 的
uv run python -m tests --require-db     # 連不上資料庫就算失敗(本機完整驗證用)
uv run python -m tests.test_scheduler   # 單一個檔
```

需要 PostgreSQL 的測試在資料庫沒開時會標成略過(⊘ SKIP),不是失敗。CI(`.github/workflows/tests.yml`)
沒有資料庫,所以那些測試只在本機跑得到 —— 動到檢索、課表、課號驗證時記得加 `--require-db` 跑一次。
不要用 pytest 跑:檔名雖然是 `test_*.py`,但它們是獨立腳本,pytest 會誤把參數當成 fixture。

## 2-6.(可選)開啟 Langfuse 追蹤

`.env` 的 key 留空 = 追蹤直接關掉,而且**只在 log 印一行提示、不會報錯**,很容易
以為有在收其實沒有。要用就把 Langfuse 跑起來,填入專案的 API key:

```sh
LANGFUSE_PUBLIC_KEY="pk-lf-..."
LANGFUSE_SECRET_KEY="sk-lf-..."
LANGFUSE_BASE_URL="http://localhost:3000"
```

確認真的有收到:

```sh
curl -s -u "pk-lf-...:sk-lf-..." \
  "http://localhost:3000/api/public/traces?limit=5" | jq '.meta.totalItems'
```

一筆 trace 裡看得到整個 ReAct 迴圈:`[AGENT] agent` → `[GENERATION] ChatOpenAI`
→ `[TOOL] retrieve_tool` → `[CHAIN] should_continue`。

---

# 疑難排解

> embedding / 產 dump 那邊的問題(模型下載失敗、維度不符)看
> [`course-data-prep/README.md`](../../course-data-prep/README.md) 的疑難排解。

### 開機就被擋:「資料成品與 contract.yaml 不一致」

兩個 repo 的 `contract.yaml` 設定值沒對齊,或 dump 是舊的。訊息會直接指出哪個欄位對不上:

```
- schema_version: 資料成品是 '8',contract.yaml 是 7
```

這是刻意的 —— 模型/維度不一致時檢索**不會報錯**,只會安靜地回一堆語意無關的課,
那是最難 debug 的失敗模式,所以寧可不啟動。

`contract.yaml` is a **copy that ships with the artifact — do not edit it
here.** It describes what is inside that `.sql.gz`. Changing the model or
semester happens in course-data-prep: edit, rerun the pipeline, build a new
artifact, then replace both files together. Editing it here only makes it
disagree with the data.

`contract.yaml` is mounted read-only, so replacing it needs no rebuild —
`docker compose restart app` is enough.

### 「資料庫沒有 schema_meta 表」

這個 DB 還沒被準備過。把 dump 放進 `db/init/` 後
`docker compose down -v && docker compose up -d postgres`。

### 換了 dump 卻沒生效

沒有 `down -v`。restore 只在 volume 全新時跑。

如果 `down -v` 跑了還是沒生效,檢查有沒有帶 `--profile app` —— 不帶的話 app 容器不會被
移除,它會拿舊 image 的舊程式碼去查新資料庫。

### 查詢回「處理時間過長」

harness 預設 600 秒,這個值已經照本機模型抓過:9B 的 thinking 模型跑「檢索 20 門再排課」
約 165 秒,實測最多 5 步 397 秒(2026 年上半年量的)。還是不夠就改 `.env`:

```sh
AGENT_TIMEOUT_SEC=900
```

host 與容器都吃這一份 —— `paths.py` 用 `load_dotenv` 讀它,compose 也拿它做變數展開。
改完 host 直接重跑,容器 `docker compose --profile app up -d app`。

雲端模型(例如 Gemini)快得多,可以往下調。

Ollama 一次只跑一個請求。前一個查詢被 client 端砍掉時,伺服器那邊還會繼續算完,
後面的請求就排在後面等 —— 症狀是連 `curl /api/chat` 都沒反應,但 `/api/tags` 秒回。
不是當機,等它算完就好;要確認的話看 `ollama runner` 的 CPU 是不是還在動。

### Docker 跑 app,查詢都回「系統暫時無法處理」

多半是容器連不到 LLM。檢查 `DOCKER_OPENAI_BASE_URL`,並確認 host 上的 LLM 有聽
`0.0.0.0`(見 2-4(B))。

### 檢索結果很不準

先看 `GET /api/health` 的 `runtime`:在 CPU 上跑時不重排,排序會比 GPU 差。每次檢索的原因碼、放寬了哪些條件、
各課的分數記在 logger `retrieve_scores`(見根目錄 README 的 Log 一節)。
