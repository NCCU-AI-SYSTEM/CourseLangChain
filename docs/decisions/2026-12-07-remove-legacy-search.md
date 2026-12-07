# 移除舊檢索與帶版本號的名稱

- 狀態：後端（#34）與部署端（CourseLangChain-all #12）已完成並上線。資料端的改名尚未做。
- 日期：2026/12/07

## 背景

正式環境只跑 v5 檢索，舊的 BM25 加 bge 向量路徑只剩手動回滾開關。程式、設定、資料成品都留著 v4、v5、legacy 的名稱。contract 裡的 `embed_model` 描述的是舊路徑的向量表，不是正式檢索實際用的模型。

## 考慮過的選項

盤點與計畫（2026/12/07）列出的選項：

- 刪掉舊路徑，或保留當備援。
- 設定名稱用 `PLANNER_*` 加 `SEARCH_*`，或其他前綴。
- `/api/health` 的 `search_backend` 欄位拿掉或留固定值。
- 資料端套件改名 `prep.struct` 或 `prep.structured`。
- PostgreSQL schema `v4` 維持或改名。計畫建議維持，因為改名後 scheduling_test 讀不到新成品。
- 部署腳本遇到舊的 `.env` 鍵時停下列出，或自動改名。

## 決定

使用者決定不留任何檢索備援，回滾只靠 `./deploy.sh rollback`。

- `PLANNER_*`、`SEARCH_*`；health 拿掉 `search_backend`。
- 後端啟動時遇到任何舊名稱就拒絕啟動，並列出新名稱。部署腳本同樣停下。
- 資料端用 `prep.struct`，schema `v4` 也改名（推翻較早的維持決定），scheduling_test 讓 schema 名稱可設定。
- 分五個 PR：後端刪程式、部署端、資料端（拆成改名與刪步驟兩個）、後端讀新 contract、部署端換資料包。
- 新舊成品驗收：固定題組前 10 名逐題相同，向量 cosine 至少 0.999。

## 理由與依據

[#34](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/34)：

- system prompt 逐字不變（6455 字，雜湊相同）。
- R-set 248 題加失敗題 73 題用同一份規劃結果呼叫檢索，兩種設定共 642 次輸出逐字相同。
- 隔離環境接資料庫 1257 passed、0 failed、1 skipped。

## 後果與風險

- 尚未完成：CourseDataPrep 的改名與舊建置步驟移除、contract v10、後端讀新鍵、部署端換資料包。這幾步要重建 115-1 資料包。目前 contract 與資料成品仍是原樣。
- 檢索程式本身出錯時，只能整版回滾，同一版的其他修正會一起退掉。
- 回滾只能退一步。

## 相關連結

- [#34](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/34)
- [CourseLangChain-all #12](https://github.com/NCCU-AI-SYSTEM/CourseLangChain-all/pull/12)
- [規劃器改為單一端點](2026-12-07-planner-single-endpoint.md)
