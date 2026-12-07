# 規劃器改用外部的 qwen，失敗回忙碌

- 狀態：現行
- 日期：2026/12/07

## 背景

規劃器把學生句子轉成檢索條件。原本的小模型 gemma4:e4b 常把課名放進主題欄、沒填指名課程，前提檢查因此抓不到。

## 考慮過的選項

總控（協調工作的 AI 助理）比較三種配置，建議先做 A：

- A：規劃器用 qwen，Brain Agent 用 31b。
- B：Brain Agent 用 qwen，規劃器用 31b。
- C：兩個都用 qwen。

另外考慮過 e4b 是否留作備援，以及 `PLANNER=off`（原句加規則搜尋）是否保留。

## 決定

使用者確認指導老師同意之後選了 A。之後使用者又決定拿掉 e4b 備援，也刪掉 `PLANNER=off`。

- 規劃器只用一個外部的 qwen 端點，關閉思考模式。失敗時不改用原句加規則搜尋。
- 同時最多 2 個請求，排隊最多 15 秒、最多 20 個；逾時 15 秒。
- 排不到、逾時、429、503 回 `planner_busy`；連線錯誤重試 1 次後仍失敗、其他 HTTP 錯誤或壞 JSON 回 `planner_unavailable`。錯誤事件帶 `request_id`。
- 規劃器和 Brain Agent 端點不同時，Brain 的金鑰不送給規劃器。

不用 31b 當規劃器是總控的建議，理由是它會和 Brain Agent 搶同一套運算資源。Brain Agent 現行維持 31b，之後的評估結果支持維持。

理由摘要：qwen 抽指名課程與前提明顯比 e4b 準，延遲略高。不留備援之後，學生看到的是明確的忙碌訊息，不是品質降低的結果。

## 功能上的後果

- 學生提問會送到外部的模型服務。
- 外部端點故障時課程搜尋停擺，只回忙碌訊息。
- qwen 有新的錯誤型態，例如把 `營養學分` 讀成營養學。
- 比較結果詳見本地紀錄。

## 相關連結

- [#35](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/35)、[#36](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/36)
