# 移除舊檢索與帶版本號的名稱

- 狀態：後端已完成（#34）；資料端的改名尚未做
- 日期：2026/12/07

## 背景

實際只用新版檢索，舊的 BM25 加 bge 向量路徑只剩手動開關。程式與設定仍留著 v4、v5、legacy 的名稱，contract 的 `embed_model` 描述的也是舊路徑。

## 考慮過的選項

- 刪掉舊路徑，或保留當備援。
- 設定名稱用 `PLANNER_*` 加 `SEARCH_*`，或其他前綴。
- `/api/health` 的 `search_backend` 欄位拿掉或留固定值。
- 資料端套件改名 `prep.struct` 或 `prep.structured`。
- PostgreSQL schema `v4` 維持或改名。改名後研究 repo 讀不到新成品。

## 決定

使用者決定不留任何檢索備援。

- `PLANNER_*`、`SEARCH_*`；health 拿掉 `search_backend`。
- 後端啟動時遇到 `V4_*`、`DOCKER_V4_*`、`SEARCH_BACKEND`（#36 起加上 `PLANNER`）就拒絕啟動並列出新名稱；`USE_SQLITE`、`EMBED_DEVICE`、`RRF_K`、`RRF_CANDIDATES` 只記 warning。
- 資料端用 `prep.struct`，schema `v4` 也改名，研究 repo 讓 schema 名稱可設定。
- 新舊成品驗收：固定題組前 10 名逐題相同，向量 cosine 至少 0.999。

## 功能上的後果

- 移除前後的檢索輸出一致，詳見本地紀錄。
- 尚未完成：CourseDataPrep 的改名與舊建置步驟移除、contract 改版、後端讀新鍵、換用新資料包、研究 repo 的 schema 名稱設定。
- 檢索程式出錯時只能整版退回。

## 相關連結

- [#34](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/34)
- [規劃器改為單一端點](2026-12-07-planner-single-endpoint.md)
