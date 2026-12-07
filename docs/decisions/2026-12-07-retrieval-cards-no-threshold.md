# 檢索回小卡片與命中依據，低相關門檻先不設

- 狀態：現行。門檻之後用正式環境的分數分布重新評估。
- 日期：2026/12/07

## 背景

搭配[先搜尋再讀取](2026-12-07-course-info-tool.md)，`retrieve_tool` 只回課號與小卡片。另一個待解問題是相關度低的課要不要標示。

## 考慮過的選項

- 對重排機率設逐門門檻。
- 對 e5 cosine 設逐門門檻。
- 先不設門檻，只記錄分數。
- 之後改成整批判斷（整批分數都低才標），需要另收反例題。

## 決定

- 每門課多一行命中依據，只用查詢自己的字詞與固定詞，不引用大綱原文。
- 每次檢索寫一行 `retrieve_scores` log：查詢雜湊、路徑、原因碼、放寬條件、各課分數。不記提問原文。
- 不設門檻。`course_search/relevance.py` 的 `THRESHOLDS` 維持 None，提示詞不放低相關規則。

## 理由與依據

R-set 58 題在 114-2 成品上，前 10 名評審判不相關的約占 9%（[評估紀錄](../RELEVANCE_THRESHOLDS.md)、[實驗報告](https://github.com/NCCU-AI-SYSTEM/scheduling_test/blob/main/docs/experiments/2026-12-07-relevance-threshold.md)）：

- 重排機率要達到標註 precision 0.9，門檻是 0.0016，只標到 11 門、recall 0.20；bootstrap 1000 次有 403 次找不到合格門檻。
- e5 cosine 降到 precision 0.7 仍找不到門檻，相關與不相關的中位數只差 0.027。
- 評審 qwen3:14b 和重排模型同屬 Qwen 家族，可能偏向重排模型。
- 課沒開或停開的 8 題列出的課主題相關，屬於前提檢查的工作。

## 後果與風險

- 目前沒有任何課會被標成低相關。
- 門檻評估在 CPU fp32 上做，正式環境是 GPU fp16，差異未驗證。

## 相關連結

- [#25](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/25)
