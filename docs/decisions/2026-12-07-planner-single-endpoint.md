# 規劃器改用外部的 qwen 端點，不留備援

- 狀態：現行，2026/12/07 21:44 上線
- 日期：2026/12/07

## 背景

規劃器（把學生句子轉成檢索條件的小模型）原本是部署主機上的 gemma4:e4b。它常把課名放進主題欄、沒填指名課程，前提檢查因此抓不到。指導老師同意把學生提問送到 `<規劃器主機>` 上 llama.cpp 服務的 qwen3.8-flash-next。

## 考慮過的選項

- 維持 e4b。
- 換成 qwen，e4b 當備援（比較報告的建議）。
- 換成 qwen，不留備援，失敗回忙碌訊息。
- 換成 `<Brain 主機>` 上的 gemma4:31b。
- Brain Agent 和規劃器都用 qwen。
- 保留 `PLANNER=off`，用原句加規則搜尋。

## 決定

使用者決定：

- 規劃器只用 qwen 一個端點，關閉思考模式。e4b 備援、原句加規則的搜尋、`PLANNER=off` 全部刪除。
- 同時最多 2 個請求，排隊最多 15 秒、最多 20 個；逾時 15 秒。
- 排不到、逾時、429、503 回 `planner_busy`；連線錯誤重試 1 次後仍失敗、其他 HTTP 錯誤或壞 JSON 回 `planner_unavailable`。錯誤事件帶 `request_id`。
- 規劃器和 Brain Agent 端點不同時，Brain 的金鑰不送給規劃器。
- 不選 gemma4:31b，因為它和 Brain Agent 共用一張 GPU。

## 理由與依據

比較用同一份提示詞與規則（[規劃器比較](https://github.com/NCCU-AI-SYSTEM/scheduling_test/blob/main/docs/experiments/2026-12-07-planner-model-comparison.md)）：

| 指標 | e4b | qwen |
|---|---|---|
| 指名課程填對（金標 54 題） | 12 | 35 |
| 前提原因碼（24 題） | 15 | 20 |
| 延遲 p50 / p95 | 1.75 / 2.41 秒 | 2.64 / 3.80 秒 |
| JSON 失敗 | 0 | 0 |

e4b 的延遲是較早在 CPU 上量的，時段與負載不同，只能粗略參考。80 題子集上指名課程填對，e4b 1/12、qwen 10/12、31b 11/12。

不留備援符合使用者對重複路徑的一貫偏好，也寧可給學生明確的忙碌訊息，不給品質降低的結果。

實作驗證（[#35](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/35)、[#36](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/36)）：真端點 10 題全部成功，p50 1.46 秒；錯誤位址、卡住的端點、排隊逾時都回對應錯誤。#35 由整理過 commit 的 #36 取代。部署後原本放 e4b 的容器已移除。

## 後果與風險

- 外部端點故障時課程搜尋停擺，只回忙碌訊息。
- 端點是共用機器，並行上限 2。老師同意的用量是否涵蓋尖峰流量，未驗證。
- qwen 有新的錯誤型態，例如把 `營養學分` 讀成營養學。
- 規劃器位址只放在部署端的 `.env`，不進 repo。

## 相關連結

- [#36](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/36)、[CourseLangChain-all #12](https://github.com/NCCU-AI-SYSTEM/CourseLangChain-all/pull/12)
- [Brain 維持 31b](2026-12-07-brain-stays-31b.md)
