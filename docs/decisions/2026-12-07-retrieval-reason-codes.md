# P0-1～P0-3：檢索原因碼、前提檢查與放寬順序

- 狀態：現行，之後由 #30、#32、#33 調整
- 日期：2026/12/07

## 背景

檢索查無結果時，提示詞要模型直接回找不到。學生問的課這學期沒開、老師沒開這門課、或條件過嚴，回答都看不出原因。

## 考慮過的選項

- 前提檢查用 SQL 或用記憶體裡的課程目錄。記憶體目錄排除停開課，只有 SQL 分得出停開和沒開。
- 放寬階梯是否包含模型抽出的偏好。偏好只影響分數、不過濾，所以不進階梯。
- 評量條件放在時段、星期之前或之後。
- 原因碼只回給模型，或同時改提示詞。

## 決定

- 工具輸出加上檢索狀態、前提檢查、條件檢查三種行，原因碼由程式判斷。
- 前提檢查用 SQL。
- 放寬順序：系所條件、評量條件、時間。評量條件放在時間之前，因為放寬時間可能拿到衝堂的課。
- 提示詞把找不到就道歉那條換成原因碼對照表。

## 理由與依據

工具層 321 題、同一份規劃結果（部署主機驗收 H3、H4）：

| 指標 | 新分支 | main |
|---|---|---|
| 原因碼正確：前提錯誤 | 15/24（95% 區間 0.43–0.79） | 0/24 |
| 原因碼正確：條件過嚴 | 24/24 | 0/24 |
| 原因碼正確：題意模糊 | 15/16 | 6/16 |

Brain Agent 端到端（gemma4:31b，102 次對話）：前提錯誤 16/24、條件過嚴 24/24、模糊 15/16。同一組 24 題和 main 比，只有 2 題判定不同，都是新分支較好，McNemar p=0.5，樣本看不出顯著差異。評分由實作者逐則人工判讀。詳見 [P0 驗收](https://github.com/NCCU-AI-SYSTEM/scheduling_test/blob/main/docs/experiments/2026-12-07-p0-acceptance.md)與 [#22](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/22)。

## 後續調整

- [#30](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/30)：規劃器把 `統計課` 這類泛稱填成指名課程，正式環境誤報本學期沒開並略過條件過濾。改成清掉指名、當主題搜尋。320 題只有 1 題改變。
- [#32](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/32)：
  - 被標超出範圍但在找課的句子照常搜尋。
  - 通識類別改成在時間之後才放寬，因為類別外的課不能抵那一類。
  - 只剩姓的老師名只比對姓。
  - 新增主題沒對上的提示。第一版在 114-2 發了 11 題、9 題誤發，收窄後發 3 題。
- [#33](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/33)：老師名含 `周一` 不當星期；找不到的老師且句子沒有其他內容時不送卡片；前提行改成對學生說的話。

## 後果與風險

- 只指名課程、沒指名老師時，前提檢查要靠規劃器填課名。舊規劃器 24 題前提錯誤漏 9 題；換規劃器後的比較見[規劃器 ADR](2026-12-07-planner-single-endpoint.md)。
- 2026/12/07 21:44 部署後實測，找不到老師的問句仍送出 10 張無關卡片，尚未修正。
- 類別放寬之後，保住類別的課不一定排在前面，尚未處理。

## 相關連結

- [#22](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/22)、[#30](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/30)、[#32](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/32)、[#33](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/33)
- [scheduling_test #1 失敗型題目 72 題](https://github.com/NCCU-AI-SYSTEM/scheduling_test/pull/1)
