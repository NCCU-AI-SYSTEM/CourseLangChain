# course_info 合併讀取工具，aspects 移出預設欄位

- 狀態：現行
- 日期：2026/12/07

## 背景

選課端改成先搜尋、再讀取。讀取細節原本有 `course_detail_tool`，另有一支沒有合併的 `course_facts_tool`。

## 考慮過的選項

- 保留兩支工具，或合併成一支。
- 讀取工具接受課名，或只收課號。
- 大綱原文與評鑑面向（aspects）放預設欄位，或要求時才給。

## 決定

使用者與維護者決定：

- 合併成 `course_info_tool(course_ids, fields)`。
- 只收課號，課名轉課號交給 `retrieve_tool`。
- 預設欄位是基本資料、評分、授課方式、修課限制。大綱原文可選。
- aspects 只從預設欄位拿掉，明確要求時照樣能查；檢索排序用的評論面向不變。
- 只查 contract 鎖定的學期。
- 每段大綱原文截 800 字，一次只給前 3 門；SQL 固定且參數化、交易唯讀、有逾時。
- 比較負擔或難度時，提示詞要求一併要 aspects、grading、weekly，缺分數照實說。最後一條是驗收時看到模型沒有分數卻下結論之後加的。

## 功能上的後果

- 沒有課號時要多一次 `retrieve_tool`。
- 大綱原文是外部內容，其中的錯誤資訊可能被模型照抄。
- 部分英文大綱抽出的評分標籤會錯位，屬於資料端問題。
- 驗收結果詳見本地紀錄。

## 相關連結

- [#24](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/24)
- [檢索卡片](2026-12-07-retrieval-cards-no-threshold.md)
