# 移除校內網站檢索 MCP

- 狀態：現行
- 日期：2026/12/07

## 背景

`search_campus_web` 一直只有 stub，沒有人照合約實作，提示詞、白名單、設定與測試卻要多顧一條用不到的路。

## 考慮過的選項

- 保留 stub 等外部實作。
- 整套移除，保留 Moodle MCP 與共用的載入程式。

## 決定

使用者決定整套移除。

- 刪掉工具載入、提示詞段落、環境變數、stub 檔。
- `load_mcp_tools` 的來源參數改成必填，避免新來源沿用校網的白名單。
- Moodle 提示詞遇到校規、行政流程時，改成簡短回答並請學生到單位網站確認。
- 原本走校網的評測案例改走 Moodle。

## 功能上的後果

- 校規、行政流程類問題沒有可查證的資料來源。
- 之後接校網或處室文件系統時，要重新設定來源、白名單與評測案例。

## 相關連結

- [#20](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/20)、[#23](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/23)
