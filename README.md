# CourseLangChain

政大課程查詢 / 排課 agent。這個 repo 只負責**查詢**;課程資料的準備(schema、時間欄位、
embedding)在另一個 repo [`course-data-prep`](#資料從哪裡來),產出一份 PostgreSQL 成品(`.sql.gz`)給這邊用。

## 需求

- Docker(跑 PostgreSQL)
- [`uv`](https://github.com/astral-sh/uv) 與 `python >= 3.13`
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

`retrieve_tool` 用 `course_search/`,程式來自 scheduling_test v5.0(`2dd2834`)的查詢端,資料是成品裡的
`course_struct` schema(CourseDataPrep 建的)。設計與量測見 [docs/RETRIEVAL.md](docs/RETRIEVAL.md)。

- `retrieve_tool(query, top_k)` 吃學生的原句。規劃器(`PLANNER_MODEL`,預設 `gemma4:e4b`,走
  OpenAI 相容端點)只填主題、指名課程與老師、系所、偏好、意圖;星期、時段、語言、學分、課別、
  通識類別由規則(`course_search/slots.py`)抽。
- 規劃器只有一個端點(正式環境是 llama.cpp 上的 `qwen3.8-flash-next`),沒有備援,也不能關。
  它讀不出句子時什麼都不搜,這一題回忙碌錯誤(`course_search/planner_gate.py`):
  - 同時最多 `PLANNER_MAX_CONCURRENT` 個請求(預設 2),其他的排隊,最多等 `PLANNER_QUEUE_WAIT` 秒(預設 15)。
    等不到位子:`planner_busy`。已經有 `PLANNER_MAX_QUEUE` 個在排隊(預設 20)時不再排,立刻回 `planner_busy`:
    排隊的請求各佔 asyncio 預設 executor 一條執行緒,`app.py` 的 `to_thread` 也用它。
  - 一次呼叫最多等 `PLANNER_TIMEOUT` 秒(預設 15;p95 量到 3.8 秒)。逾時或回 429、503:`planner_busy`,不重試。
  - 連線錯誤(連不上、被重設、名稱查不到)重試 1 次,共用同一個逾時;再失敗,或其他 HTTP 錯誤、回傳沒有 JSON:
    `planner_unavailable`。
  - 學生按停止或 L2 逾時之後,工具執行緒不會跟著停;還在排隊的請求看到這一題已結束(`answer_over`)就放棄,
    不會送到規劃器。已經送出的那一個收不回來。
  - 學生看到「系統忙碌中，請稍後再試。」或「課程查詢暫時無法使用，請稍後再試。」與錯誤編號(SSE 錯誤事件帶
    `error` 與 `request_id`,和其他 Agent 失敗同一條路)。log 記一行 warning:錯誤碼、原因、耗時,不記提問與
    主機名稱。最久等 `PLANNER_QUEUE_WAIT` + `PLANNER_TIMEOUT` 秒。
  - 這些上限只管規劃器;Brain Agent 的 LLM 呼叫走 `utils/llm.py`,不受影響。
  - 2026/12/07 以前規劃器失敗時改用原句與規則搜尋(回傳第一行寫「規劃器沒有回應」,原因碼 `planner_failed`),
    -all 也能用 `PLANNER=off` 不起規劃器。兩者都拿掉了;環境裡還有 `PLANNER` 時拒絕啟動。
- 只用 e5 向量(`embed_model`),不跑字元 BM25;前 20 名在 GPU 上用 Qwen3-Reranker-0.6B 重排。
- 有上傳成績單時,從 session profile 組出學生身分,過濾修不了的班別並標註限本系、必修灌檔等。
- GPU 優先:`SEARCH_DEVICE=auto` 在有 CUDA 且可用 VRAM >= 4 GB 時用 cuda(e5 用 fp16、開重排),
  否則 cpu(fp32、不重排);`SEARCH_DEVICE` / `SEARCH_RERANK` 可強制。選擇與原因寫進 log,也在
  `GET /api/health` 回傳。
- 啟動時載入一次;成品的文件文字雜湊或向量模型跟這份程式對不上就拒絕啟動。
- GPU 上的檢索出 GPU 類錯誤(CUDA out of memory、CUDA error)時,同一個請求改由 CPU 上的同一套檢索回答:
  同一份成品、e5 用 fp32、不重排,沿用 GPU 那次已經跑完的規劃器結果。CPU 引擎共用 GPU 引擎載入的
  成品資料,只多一份 CPU 上的 e5;`SEARCH_CPU_FALLBACK=preload`(預設)啟動時就載入,`lazy` 第一次 GPU
  失敗才載入,`off` 不用。主引擎本來就在 CPU 時沒有第二層。
- CPU 也失敗,或錯誤不是 GPU 類(記憶體、模型檔、資料庫、程式錯誤,兩個引擎都一樣會遇到),Agent 收到
  `ERROR: 課程檢索暫時無法使用，請稍後再試。`,不帶內部細節;錯誤種類、哪一層失敗只寫進 log。
- 冷卻:同一層連續失敗 `SEARCH_FALLBACK_AFTER` 次(預設 3,至少 1)後,`SEARCH_FALLBACK_COOLDOWN` 秒內(預設
  300,0 = 不冷卻)跳過那一層:GPU 冷卻中直接用 CPU,CPU 也在冷卻中就回上面的錯誤訊息。冷卻結束只讓
  一個請求去試,其他請求照舊。log:每次失敗一行 warning(哪一層、種類、`failures=n/N` 或
  `cooldown started`),冷卻結束與恢復各一行 info;冷卻中跳過的請求只記 debug。
- `GET /api/health` 的 `fallback.route` 是下一個請求會走的路:`gpu`、`cpu`(GPU 冷卻中)或
  `unavailable`;另有 `gpu`、`cpu` 兩層各自的冷卻狀態與最近一次失敗的種類和時間、各路徑服務過的請求數
  (`served`)、CPU 引擎是否已載入。不含提問內容與例外訊息。
- `GET /api/health` 的 `planner`:模型名稱、同時請求上限、進行中(`in_flight`)與排隊中(`waiting`)的請求數、排隊上限、
  最近一次失敗(`last_failure`:錯誤碼、原因、時間)。不含端點網址與主機名稱。
- 編號的課程行由 `parse_formatted_docs` 解析,送前端畫卡片。第一行是規劃器的解讀,每門課下一行
  縮排的是註記(注意事項、符合與未符合的條件、偏好依據),再下一行是命中依據(課名含、每週主題有、大綱寫),
  解析時都會略過。低相關的判斷在 `course_search/relevance.py`,門檻目前沒有設,不會有課被標成低相關;
  原因與以後怎麼定見 `docs/RELEVANCE_THRESHOLDS.md`。

## 排隊與示範題快取

Brain 所在的 Ollama 一次只算一個請求(`OLLAMA_NUM_PARALLEL=1`)。`/api/ask` 在跑 Agent 前先拿名額
(`utils/ask_gate.py`):

- 同時最多 `ASK_MAX_CONCURRENT` 個(預設 1,對齊 `OLLAMA_NUM_PARALLEL`),其他的先進先出排隊。排隊時送 SSE
  `queue` 事件:`ahead` 是前面還有幾人(正在回答的加上排在前面的),`eta_sec` 是約幾秒,用最近 5 題正常答完的
  平均耗時估,還沒有資料時不送。位置或預估一變就再送,沒變也每 15 秒送一次(兼當心跳);輪到時送
  `{"type": "queue", "ahead": 0, "started": true}`,之後和平常一樣。
- 已有 `ASK_MAX_QUEUE` 個在排隊(預設 10)時不再排,回錯誤事件 `ask_busy`:「目前使用的人比較多，請稍後再試。」
- 名額在串流的 `finally` 歸還:答完、出錯、L2 逾時、關分頁、按停止、斷線都會走到(uvicorn 收到斷線,
  Starlette 取消回應,取消落在排隊的等待或 Agent 那條)。`tests/test_ask_gate.py` 起真的 uvicorn 驗斷線。
- 只管 `/api/ask`(串流與非串流);`/api/warmup` 與其他 API 不受影響。`GET /api/health` 的 `ask` 有計數。

示範題快取(`utils/demo_cache.py`),展期用,預設關:

- `DEMO_CACHE=on` 時,`ops/demo_questions.txt` 裡的題目(正規化後完全相同:NFKC、去空白、去句尾標點、
  英文不分大小寫)在對話第一輪、而且這個 session 沒有上傳修課資料、沒有連 Moodle、課表是空的時候,
  直接重播錄好的 SSE 事件(進度、篩選漏斗、候選課、方案、答案),原本的順序,壓到約 4 秒。
  不呼叫 Brain 與規劃器,不排隊。錄下的那一輪對話(含工具結果)寫進這個 session,追問照常。
- 快取鍵含 contract 版本、學期與成品的文件文字雜湊,換資料包或學期就找不到舊的。檔案在 `DEMO_CACHE_DIR`
  (部署端資料目錄,不進 git),一題一個 JSON,只有題目、事件與對話狀態。
- 快取目錄可寫時,沒有快取的示範題照常回答並錄下;出錯、被 L3 更正或換掉、沒有答案的不存。部署端的 app
  唯讀掛載,只重播、不錄。`python -m ops.demo_cache rebuild` 在一次性的行程裡載入檢索、建 Agent,走和
  `/api/ask` 同一段程式,刪掉目前資料包的快取後逐題問一次(一次最多 12 題),目錄要可寫、`DEMO_CACHE=on`;
  `list` 看每題有沒有快取(只讀 `course_struct.meta`,不載入檢索),`clear` 全刪。
- 對話紀錄 `SESSION_LOG`(預設 off):`/api/ask` 每輪結束寫一行 JSON 到 `$LOG_DIR/sessions/YYYY-MM-DD.jsonl`(問題、最終答案、進度句子、篩選漏斗、課程卡、方案、驗證、排隊秒數、總耗時、錯誤碼),保留 30 天。AI 助手的後端不在這裡,由前端每輪完成後 `POST /api/session-log/assistant`(限 48 KB、限頻率、只收固定欄位)。session id 只存雜湊;有成績單或 Moodle 登入的 session 只留問題與旗標。後台 `GET /api/admin/sessions`、`/api/admin/sessions/{assistant}/{key}` 用 `X-Admin-Token` 對 `ADMIN_TOKEN`(常數時間比對、失敗次數限制,`utils/admin_auth.py`)。程式在 `utils/session_log.py`、`routers/admin_sessions.py`。
- `GET /api/demo` 回開關與題目原文,前端在開啟時把首頁範例以外的題目也做成按鈕。log 只記命中次數與題目編號。
- 錄製不收草稿事件(`answer_delta`、`answer_retract`),只收最終答案。`STREAM_ANSWER=on` 時重播把最終答案
  切成最多 6 段完整行當草稿先送,再送整段答案,總長不變。

答案邊生成邊顯示(`agents/answer_stream.py`),預設關:

- `STREAM_ANSWER=on` 時,Brain 生成中多送 `{"type": "answer_delta", "text": ...}`,前端接成草稿、標示核對中;
  最後照舊送整段最終答案(完整 L3 之後),前端拿它取代草稿。那次呼叫最後變成工具呼叫、或這一題失敗,
  送 `{"type": "answer_retract"}` 叫前端清掉草稿。
- 草稿只送完整行,而且每次送出前檢查收到的全部原文:去掉空白後開頭是 `{` 或 ``` 、文中有 ``` 行、`{"`、
  `"arguments"`、`xxx_tool`、`<think` 就停送;system prompt 的 30 字比對(V3)也跑在全部原文上,並且一行要等
  後面再收到 30 個正規化字元才放行,所以被判定為洩漏的字不會先送出。可放行的前綴再過 grounding(不查當期
  資料庫)與 L3 登記表,有列對不上就送更正後的版本,要整段換掉、驗證不過或改寫器改了字就停送。
- 停送只是不再送草稿,畫面停在已送出的部分,等最終答案取代。閘門出錯也是停送。

## 輸出驗證(L3)

最終答案送出前,`main.py` 的 `_finalize_answer` 先跑 grounding(`harness/grounding/`),再跑
`harness/output_validator.py` 的登記表(目前是排課衝堂檢查)。串流(`GET /api/ask` 預設)與非串流
兩條路徑都會跑。串流路徑的最終答案本來就整段一次送出,先驗證再送不影響串流體驗。

grounding 核對三種主張,證據是同一個對話(thread)裡的工具輸出與使用者說過的話:

- 回覆裡的課號:13 碼(含字母的科目代號也算,大小寫不分)與 9 碼科目代號(至少 6 個數字,緊接在
  「學號」後面的不算;純數字的要前後文像課號才算,例如前面有課號、代碼,後面接這門、課程,或在括號裡)。13 碼要是工具成功回傳、被解析成課程事實的課號,或使用者自己打的;9 碼要是
  這些課號的後 9 碼、成績單裡的課號、志願序班次清單的科目代號,或使用者打的。只出現在工具文字裡的課號(「找不到 course_id=X」
  的回顯、沒登記 extractor 的工具)要當期資料庫查得到才放行。使用者打的以外,回覆裡的課號都會查一次
  當期資料庫(`tools/session_schedule.existing_course_ids`,連線與查詢各 2 秒上限,最壞約 4 秒);
  查詢失敗時,有課程事實支撐的放行,只出現在工具文字裡的不放行。外部 MCP 工具(目前只有 Moodle)
  輸出裡的往期課號(前 4 碼不是 contract.yaml 的本學期)放行而且不查當期;本學期前綴的照查,
  因為外部工具也可能回顯模型丟給它的查詢詞。
- Markdown 表格:表頭有課名欄,而且有時間或老師欄才核對(表頭比對前去掉 `**`、空白與括號註記)。
  只有學分欄的表格,要對到本輪推薦類課程的列比只對到已修課的多才核對(成績單、畢業學分表不核對);
  有學期欄的表格,學期全是本學期才核對(志願序歷史不核對)。`合計` 之類的列不核對。
  有課號欄時以課號為準。時間比節次,`三 234` 等於 `三234`;老師的稱謂(老師、教授、等)不算差異。
  課名逐字比對不到時,去掉括號裡的課號與英文課名再比,比得到就把課名改成資料的寫法;
  (一)(二)、上下、I II 這類等級是課名的一部分,不會被去掉。
- 詳情條列(`- 課程名稱：` … `- 學分：`),格式與 `course_info_tool` 每門課開頭的基本資料相同。

同一門課可能有好幾筆事實(retrieve、course_info、前提檢查各一筆,格式與詳略不同)。它們依課號
併成一組:回覆的值跟組內任何一筆一致就算對;要更正時用結構化程度最高的來源(retrieve、course_info、
表格類工具、前提檢查與只有課名的依序)。用課號比對時,有時間、老師或學分的事實優先於只有課名的。

對不上時:

| 情況 | 處理 |
|---|---|
| 課存在,但時間、學分或老師寫錯 | 改成工具資料的值 |
| 表格列的課號對到課、課名寫錯 | 改課名 |
| 課號欄的課號對不到課、課名唯一對到一門課 | 改課號 |
| 表格列的課找不到,或同名多班無法判定是哪班 | 刪掉那一列 |
| 有找不到、當期不存在或無法查證的課號,條列對不上,表格刪到不剩或刪掉超過一半 | 整段換成本輪查到的課(13 碼課號)的表格;本輪沒查到課就回抱歉句 |
| grounding 本身出錯 | 回抱歉句(fail closed),log 只記例外型別 |

送出的版本會寫回 checkpointer(客戶端中途斷線也會寫),下一輪模型讀到的是使用者看到的內容。
核對在執行緒裡跑,不擋 event loop;串流的整體逾時在核對開始時延長 8 秒(`main._GROUNDING_GRACE_SEC`),
答案已經生成時,不會因為逾時落在核對中途而丟掉。L3 登記表(衝堂、system prompt 洩漏、工具呼叫外洩、
外部連結改寫)在 grounding 之後跑;原本登記表裡的 V2(課號必須存在於當期)併進 grounding。
不呼叫 LLM 重試。log 只記錯誤代碼、次數與課號,不記提問與回覆全文。

**還沒核對的**:散文裡的時間與學分(例如「這門課星期三下午、3 學分」)、散文裡不帶課號的課名。
**已知漏放**:課全部是捏造、而且表格只有學分欄(沒有時間、老師欄)的推薦表不核對,
因為這種表格跟成績單分不開;只要有一列對到本輪查到的課,整張就會核對。
**已知誤判**:13 位數字的時間戳記會被當成課號;`週三下午`、`三2-4` 這類時間寫法解析不出節次,會被
當成寫錯而更正。

各工具在自己的模組裡用 `register_evidence_extractor(tool_name, fn)` 登記怎麼從輸出抽出課程事實
(`retrieve`、`course_info_tool`、`schedule_tool`、`my_schedule` 有完整屬性;`preference_order` 只有課名,班次清單另有 9 碼科目代號;
`user_profile` 有已修與本學期已選的課名與 9 碼課號)。新工具若會輸出課程資料,照這個方式登記,
否則模型引用它的課會被當成找不到。

更正或換掉時,文字之後多送一個 SSE 事件;通過時不送。前端不認得的 `type` 會忽略。

```json
{"type": "validation", "status": "corrected",
 "message": "部分課程資訊已依課程資料庫更正。",
 "issues": [{"code": "time_mismatch", "course": "機器學習"}]}
```

`status` 是 `corrected` 或 `replaced`。`issues[].code` 是 `unknown_course_id`、`unverified_course_id`、
`course_id_not_in_term`、`unknown_course`、`ambiguous_course`、`name_mismatch`、`course_id_mismatch`、
`time_mismatch`、`credits_mismatch`、`teacher_mismatch`、`l3_rejected`、`grounding_error` 其中之一;`course` 是課名或課號,不含使用者提問。

## 資料從哪裡來

`course-data-prep` 負責準備資料,而且**自己帶一個 PostgreSQL**(port 5433,與這裡的 5432
並存)。原始課程資料、中間狀態都留在那邊,**這個 repo 只收準備好的成品**:

```sh
# 在 course-data-prep 底下
docker compose up -d postgres         # 起自己的資料庫
uv run python -m prep.release build --source <爬蟲>.db   # 建一學期的成品,步驟見那邊的 README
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
- 每次課程檢索一行(logger `retrieve_scores`):`query_hash`(工具收到的查詢句的雜湊,和 request log 的 `question_hash` 不同)、走哪條路(`gpu`、`cpu`)、原因碼、放寬的條件、
  列出的課號與各自的 e5 cosine、重排機率、是否低相關。不記提問原文與規劃器的解讀。
- 不會寫出去的東西:提問原文(只記 sha256 前 12 碼與長度)、session id(只記雜湊)、Moodle 帳密、成績單內容、連線字串裡的密碼。這些字串連在例外訊息與 traceback 裡也會換成 `<redacted>`。uvicorn 的存取紀錄關掉了,因為它會記下含提問的網址;改由 middleware 記,不含查詢字串。
- `SENTRY_DSN` 有值時把 ERROR 以上送到 GlitchTip:不送請求內容、查詢字串、cookie、區域變數與使用者;每個事件帶 `request_id` tag,使用者回報畫面上的錯誤編號就找得到。

```bash
docker compose logs nccu-app | jq -c 'select(.level != "INFO")'          # 只看警告與錯誤
docker compose logs nccu-app | jq -c 'select(.request_id == "<錯誤編號>")'  # 一個請求的所有紀錄
```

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
uv run python -m tests.test_grounding
uv run python -m tests.test_grounding_extractors
uv run python -m tests.test_stream_validation
uv run python -m tests.test_user_profile
```

`course_search/` 的測試是 `tests/test_cs_*.py`,同樣逐支跑,不需要資料庫或 GPU:

```sh
for t in tests/test_cs_*.py; do uv run python -m tests.$(basename $t .py); done
```

## 前端

**[CourseLangChain-frontend](https://github.com/NCCU-AI-System/CourseLangChain-frontend)**

## Report

[report](https://docs.google.com/document/d/1hH0jlfn79adLXgyjeiVMhIZCQxVbqo9Zi4HFuDOKfxo/edit?usp=sharing)
