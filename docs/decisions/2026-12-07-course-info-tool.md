# course_info 合併讀取工具，aspects 移出預設欄位

- 狀態：現行
- 日期：2026/12/07

## 背景

選課端改成先搜尋、再讀取。讀取細節原本有 `course_detail_tool`（單門，可用課名查），另有一支只在本機分支、沒有合併的 `course_facts_tool`。

## 考慮過的選項

- 保留兩支工具，或合併成一支。
- 讀取工具接受課名，或只收課號。
- 大綱原文與評鑑面向（aspects）放預設欄位，或改為要求時才給。

## 決定

使用者與維護者在 2026/12/07 決定：

- 合併成 `course_info_tool(course_ids, fields)`，取代前兩支。
- 只收課號。課名轉課號交給 `retrieve_tool`。
- 預設欄位是基本資料、評分、授課方式、修課限制。大綱原文可選。
- aspects 只從預設欄位拿掉，明確要求時照樣能查；檢索排序用的評論面向不變。
- 只查 contract 鎖定的學期。
- 每段大綱原文截 800 字，一次只給前 3 門；SQL 固定且參數化、交易唯讀、有逾時。
- 比較負擔或難度時，提示詞要求一併要 aspects、grading、weekly，缺分數照實說。

## 理由與依據

[#24](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/24)，同一組 12 題在 main 與分支各跑一次（詳見[驗收報告](https://github.com/NCCU-AI-SYSTEM/scheduling_test/blob/main/docs/experiments/2026-12-07-course-info-acceptance.md)）：

| 類別 | main | 第一輪分支 |
|---|---|---|
| 只給課名問細節 | 2/3 | 2/3 |
| 清單後追問 | 3/3 | 3/3 |
| 清單後比較 | 3/3 | 2/3 |
| 同名多班 | 3/3 | 3/3 |

比較類少一題沒過門檻：模型只要了 aspects，第一門沒有負擔分數卻推論它較輕。改提示詞後重跑比較類 3/3。

測試沒有抓到、在真資料庫才出現的錯誤：工具在 PostgreSQL 上每次呼叫都失敗（cursor 型別取值錯誤），學生只看到找不到課。合併前修好。

## 後果與風險

- 沒有課號時要多一次 `retrieve_tool`。
- 大綱原文是外部內容，其中的錯誤資訊可能被模型照抄，屬於已知限制。
- 英文大綱抽出的評分標籤有一門課錯位一格，屬於資料端問題，尚未修。

## 相關連結

- [#24](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/24)
- [檢索卡片](2026-12-07-retrieval-cards-no-threshold.md)
