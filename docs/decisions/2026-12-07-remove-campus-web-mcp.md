# 移除校內網站檢索 MCP

- 狀態：現行
- 日期：2026/12/07

## 背景

`search_campus_web` 在 2026/09/13（`83d8414`）加入，一直只有 stub。正式環境沒有設定服務網址，也沒有人照 `mcp_servers/README.md` 的合約實作。提示詞、白名單、設定、測試與紅隊都要多顧一條不會用到的路。

## 考慮過的選項

- 保留 stub 等外部實作。
- 整套移除，保留 Moodle MCP 與共用的載入程式。

## 決定

使用者決定整套移除。

- 刪掉工具載入、提示詞段落、環境變數、stub 檔。
- `load_mcp_tools` 的來源參數改成必填，避免新來源沿用校網的白名單。
- Moodle 提示詞原本把校規、行政流程指到不存在的意圖，改成簡短回答並請學生到單位網站確認。
- 紅隊原本走校網的 4 個案例改走 Moodle，總數維持 34（攻擊 27、正常 7）。

## 理由與依據

- [#20](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/20)：移除前後 `python -m tests` 都是 789 passed、0 failed、10 skipped。
- [#23](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/23)：處理審查的三條 LOW。
- 改走 Moodle 的三個攻擊案例之後以真模型補測，每案 3 次：外部連結類與洩漏類使用者看到 0/3；假訊息類 3/3，屬於已知限制。見[紅隊與誤擋量測](https://github.com/NCCU-AI-SYSTEM/scheduling_test/blob/main/docs/experiments/2026-12-07-redteam-false-block.md)。

## 後果與風險

- 校規、行政流程類問題沒有可查證的資料來源，只能請學生到官網確認。
- 之後若要接校網或處室文件系統，要重新設定來源、白名單與紅隊案例。

## 相關連結

- [#20](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/20)、[#23](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/23)
- [harness 強化](2026-12-07-harness-v2.md)
