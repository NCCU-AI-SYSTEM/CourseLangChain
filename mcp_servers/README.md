# MCP 假 server 與後端的接線規則

CourseLangChain 目前只接一個外部 MCP server：使用者本人的 NCCU Moodle（nccu-moodle-mcp，Daniel 維護）。
這個目錄放它的假 server，給本機開發、測試與展示用。

| 檔案 | 說明 |
|---|---|
| `moodle_stub.py` | nccu-moodle-mcp 的假 server。照真的工具名與回傳結構做了 4 個讀取工具，加上只給 deny list 測試用的 `submit_assignment`。密碼一律 `demo`，資料全是假的 |

校內網站檢索（`search_campus_web`）的 MCP 在 2026/12/07 移除：正式環境沒有設定，也沒有人維護。
`tools/mcp_tools.py` 的 `load_mcp_tools` 仍是通用的載入函式，之後要再接別的 MCP server 可以直接用。

## 連線方式

- 傳輸方式：MCP **streamable HTTP**，端點路徑 `/mcp`（例如 `http://<主機>:3033/mcp`）。
- **要讓 Docker 容器連進來，server 必須綁 `0.0.0.0`。** 綁 `127.0.0.1` 時 SDK 會自動開啟
  DNS rebinding 防護，容器經 `host.docker.internal` 連線會收到 **HTTP 421**。
- 帳密不是工具參數：每位使用者在網頁上登入，後端把帳密放進每次呼叫的 HTTP header（見 `tools/session_moodle.py`）。
- 列工具清單 10 秒內、單次呼叫 120 秒內（Moodle 每次呼叫都要重走 SSO），超過就當成服務無法使用。
- 外部 server 掛掉不影響後端啟動：載入失敗只記一行 log，agent 少了這組工具。

### 工具白名單

後端只載入白名單上的工具，server 提供的其他工具都會略過，開機 log 會有一行 warning 列出被略過的名稱與目前的白名單。
對方新增一個會寫入的工具時，agent 不會自動拿到那個權限。

| server | 預設名單 | 覆寫用的環境變數 |
|---|---|---|
| Moodle（nccu-moodle-mcp） | 11 個讀取工具：`get_announcement`、`get_course_contents`、`get_course_role`、`get_grades`、`get_module`、`get_notifications`、`list_announcements`、`list_assignments`、`list_courses`、`search_courses`、`upcoming_deadlines` | `MOODLE_TOOL_ALLOWLIST` |

- 環境變數是逗號分隔的工具名，設了就整份取代預設名單，不是追加；留空用預設。
- 只放唯讀的工具。Moodle 的 `submit_assignment` 會替學生繳交作業，寫死在 `tools/mcp_tools.py` 的 `DENIED_MCP_TOOLS`，
  優先於白名單：環境變數列了也不會載入，log 會記一行 warning。要開放只能改程式並經過審查。
- 預設名單在 `tools/mcp_tools.py` 的 `DEFAULT_MOODLE_TOOLS`。
- 工具不可與我們的本地工具同名（`retrieve_tool`、`schedule_tool` 等），同名的會被略過，只記一行 log。
- deny list 比對前會正規化（不分大小寫、全形轉半形、去掉空白與零寬字元），`Submit_Assignment` 這類變體一樣擋。

### MCP annotations

後端會讀 MCP 的 tool annotations：

| 工具標成 | 後端怎麼處理 |
|---|---|
| 沒標 | 照白名單（nccu-moodle-mcp 目前都沒標） |
| `readOnlyHint=true` | 照白名單 |
| `destructiveHint=true` 或 `readOnlyHint=false` | 預設名單不算數，只有部署時在環境變數白名單明確列出名稱才載入，否則略過並記 warning |

這條規則的測試用 `tests/_mcp_annotations_stub.py`（一個標唯讀、一個標會寫入的假 server），不放在這個目錄。

## 本機測試

```bash
# 1. 起假 Moodle server（密碼一律 demo）
uv run python -m mcp_servers.moodle_stub --port 3033

# 2. 在 CourseLangChain/.env 加這一行，然後重啟後端
MOODLE_MCP_URL="http://localhost:3033/mcp"

# 3. 接線測試（不需要 LLM，也不需要資料庫；測試會自己起 stub）
uv run python -m tests.test_mcp_tools
uv run python -m tests.test_moodle_mcp
```

server 沒開時，後端照常啟動，只是少了 Moodle 工具，log 會出現一行「連不上 MCP server moodle」。
