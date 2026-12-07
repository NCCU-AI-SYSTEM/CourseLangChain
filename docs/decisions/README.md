# 決策紀錄（ADR）

每份記一個決定：背景、考慮過的選項、決定、理由與數字、後果、相關連結。日期用台北時間。

引用的內部報告（計畫、審查、驗收回報）保存在維護者本機，不在 repo。文中主機一律用代稱，例如 `<部署主機>`、`<Brain 主機>`、`<規劃器主機>`。

## 索引

| 日期 | 決定 | PR |
|---|---|---|
| 2026/12/06 | [檢索遇到 GPU 錯誤時改用 CPU](2026-12-06-search-gpu-failure-uses-cpu.md) | #11、#13 |
| 2026/12/07 | [harness 三層防護強化](2026-12-07-harness-v2.md) | #18、#19 |
| 2026/12/07 | [P0-6：用工具結果核對最終答案](2026-12-07-output-grounding.md) | #21 |
| 2026/12/07 | [P0-1～3：原因碼、前提檢查、放寬順序](2026-12-07-retrieval-reason-codes.md) | #22、#30、#32、#33 |
| 2026/12/07 | [移除校內網站檢索 MCP](2026-12-07-remove-campus-web-mcp.md) | #20、#23 |
| 2026/12/07 | [時鐘時間與節次解析](2026-12-07-time-parsing-rules.md) | #27、#33 |
| 2026/12/07 | [course_info 合併讀取工具](2026-12-07-course-info-tool.md) | #24 |
| 2026/12/07 | [檢索卡片，低相關門檻不設](2026-12-07-retrieval-cards-no-threshold.md) | #25 |
| 2026/12/07 | [多班課的核對](2026-12-07-multisection-grounding.md) | #28 |
| 2026/12/07 | [週五下午沒課 = 找那段的課](2026-12-07-free-slot-means-find-courses.md) | #29 |
| 2026/12/07 | [已修課排除只放行適應體育](2026-12-07-adapted-pe-repeatable.md) | #31 |
| 2026/12/07 | [接手 #26](2026-12-07-takeover-pr26.md) | #26、#31 |
| 2026/12/07 | [移除舊檢索與版本號名稱](2026-12-07-remove-legacy-search.md) | #34 |
| 2026/12/07 | [規劃器改為單一外部端點](2026-12-07-planner-single-endpoint.md) | #35、#36 |
| 2026/12/07 | [Brain Agent 維持 31b](2026-12-07-brain-stays-31b.md) | 無 |

相關紀錄：實驗報告在 [scheduling_test/docs/experiments](https://github.com/NCCU-AI-SYSTEM/scheduling_test/tree/main/docs/experiments)，部署紀錄在 [CourseLangChain-all/CHANGELOG.md](https://github.com/NCCU-AI-SYSTEM/CourseLangChain-all/blob/main/CHANGELOG.md)。

## 之後的做法

- 每個重大決定寫一份 ADR，檔名 `YYYY-MM-DD-<slug>.md`，並加進上面的索引。
- 審查摘要貼成 PR 留言，不要只留在本機檔案。
- 每次正式環境部署時更新 CourseLangChain-all 的 `CHANGELOG.md`。
- 不寫主機名稱、IP、帳號、網域、信箱、學生資料、token。
