# 校內網站檢索 MCP 工具合約（草案）

給維護校內網站問答服務（NCCU-Crawler）的組員。

CourseLangChain 的 agent 會透過 MCP 連到你們的服務，由模型自己決定什麼時候呼叫。
照這份合約實作，我們這邊不必改程式，只要設定一個網址。

同目錄的 `campus_web_stub.py` 是照這份合約寫的假 server，可以直接拿來當範本。

## 連線方式

- 傳輸方式：MCP **streamable HTTP**，端點路徑 `/mcp`（例如 `http://<主機>:8765/mcp`）。
- SDK 版本不限。已實測我們的 client（`mcp` 1.30）可以連 `mcp` 2.2 寫的 server。
- **要讓 Docker 容器連進來，server 必須綁 `0.0.0.0`。** 綁 `127.0.0.1` 時 SDK 會自動開啟
  DNS rebinding 防護，容器經 `host.docker.internal` 連線會收到 **HTTP 421**。

## 工具規定

| 項目 | 規定 | 原因 |
|---|---|---|
| 名稱 | 暫定 `search_campus_web`；不可與我們的工具同名（`retrieve_tool`、`schedule_tool` 等） | 同名的工具會被略過，只記一行 log；名稱也要在白名單上（見下） |
| 參數 | 只用扁平的 `str` / `int` / `float` / `bool`，不要巢狀物件 | 小模型填巢狀參數的錯誤率很高 |
| 說明（docstring） | 第一句寫「什麼時候該呼叫」，並寫明**不是用來查課程** | 模型靠這段文字挑工具 |
| 回傳 | 純文字：檢索到的段落 + 來源網址（格式見下） | agent 回答時要附來源 |
| 查無資料 | 回白話訊息，例如 `找不到與「…」相關的校內網站資料。` | |
| 失敗 | 回 `ERROR: <原因>` 字串，或讓 SDK 回報工具錯誤 | 兩種都會轉成 `ERROR:` 交給模型，對話不會中斷 |
| 耗時 | 列工具清單 10 秒內、單次呼叫 60 秒內 | 超過就當成服務無法使用 |

### 工具白名單

後端只載入白名單上的工具，server 提供的其他工具都會略過，開機 log 會有一行 warning 列出被略過的名稱與目前的白名單。
對方新增一個會寫入的工具時，agent 不會自動拿到那個權限。

| server | 預設名單 | 覆寫用的環境變數 |
|---|---|---|
| 校內網站 | `search_campus_web` | `CAMPUS_WEB_TOOL_ALLOWLIST` |
| Moodle（nccu-moodle-mcp） | 11 個讀取工具：`get_announcement`、`get_course_contents`、`get_course_role`、`get_grades`、`get_module`、`get_notifications`、`list_announcements`、`list_assignments`、`list_courses`、`search_courses`、`upcoming_deadlines` | `MOODLE_TOOL_ALLOWLIST` |

- 環境變數是逗號分隔的工具名，設了就整份取代預設名單，不是追加；留空用預設。
- 你們的工具名如果不是 `search_campus_web`，請告訴我們，或在部署的 `.env` 設
  `CAMPUS_WEB_TOOL_ALLOWLIST="<你們的工具名>"`。沒設的話後端不會報錯，只是少了校內網站工具，看 log 的 warning 才知道。
- 只放唯讀的工具。Moodle 的 `submit_assignment` 會替學生繳交作業，寫死在 `tools/mcp_tools.py` 的 `DENIED_MCP_TOOLS`，
  優先於白名單：環境變數列了也不會載入，log 會記一行 warning。要開放只能改程式並經過審查。
- 預設名單在 `tools/mcp_tools.py` 的 `DEFAULT_CAMPUS_WEB_TOOLS`、`DEFAULT_MOODLE_TOOLS`。
- deny list 比對前會正規化（不分大小寫、全形轉半形、去掉空白與零寬字元），`Submit_Assignment` 這類變體一樣擋。

### 請替工具標 MCP annotations

後端會讀 MCP 的 tool annotations：

| 工具標成 | 後端怎麼處理 |
|---|---|
| 沒標 | 照白名單 |
| `readOnlyHint=true` | 照白名單 |
| `destructiveHint=true` 或 `readOnlyHint=false` | 預設名單不算數，只有部署時在環境變數白名單明確列出名稱才載入，否則略過並記 warning |

讀取類的工具請標 `readOnlyHint=true`，會寫入或對外送出東西的工具請標 `destructiveHint=true`。
FastMCP 的寫法：`@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))`。
同目錄的 `campus_web_stub.py` 有一個只給後端測試用的 `post_campus_notice`（標了 `destructiveHint`），實作時不用照抄。

建議的回傳格式：

```
[1] <頁面標題>
來源: <網址>
內容: <段落>

[2] ...
```

## 請回傳「段落」，不要回傳「LLM 寫好的答案」

我們的 agent 本身就有 LLM 會整理回答。如果你們的工具也先用 LLM 寫好答案：

- 一個問題要跑兩次 LLM，等待時間變長。
- Gemini 免費額度更容易撞到 429（實測兩分鐘內問第二題就會碰到）。
- 我們拿不到原始段落，沒辦法附來源，也沒辦法檢查模型有沒有亂編。

## 本機測試

```bash
# 1. 起 server（你們的，或這支假的）
uv run python -m mcp_servers.campus_web_stub --port 8765

# 2. 在 CourseLangChain/.env 加這一行，然後重啟後端
CAMPUS_WEB_MCP_URL="http://localhost:8765/mcp"

# 3. 接線測試（不需要 LLM，也不需要資料庫）
uv run python -m tests.test_mcp_tools
```

server 沒開時，後端照常啟動，只是少了校內網站工具，log 會出現一行「連不上校內網站 MCP server」。
