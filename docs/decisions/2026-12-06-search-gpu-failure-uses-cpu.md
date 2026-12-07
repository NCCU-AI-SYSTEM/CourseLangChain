# 檢索遇到 GPU 錯誤時改用 CPU 上的同一套檢索

- 狀態：現行。`SEARCH_BACKEND=legacy` 手動開關已在 2026/12/07 隨舊檢索一起移除，路徑名稱改為 `gpu`、`cpu`。
- 日期：2026/12/06

## 背景

v5 檢索以 [#11](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/11) 併入，用 `SEARCH_BACKEND=v4` 啟用。程式來自 scheduling_test v5.0（`2dd2834`）。正式環境啟用後量到兩個問題：

- 規劃器服務暫停時，每個查詢要等 60.5 秒才降級，逾時寫死 60 秒。
- 模型載入後發生 GPU OOM，`retrieve_tool` 直接回錯誤，學生拿不到任何課。

## 考慮過的選項

1. GPU 失敗時退回舊的 BM25 加向量檢索（legacy）。第一版照這個做法寫好並經過兩輪審查。
2. GPU 失敗時用同一套 v5 檢索在 CPU 上回答同一個請求。
3. 直接回錯誤訊息。只用在非 GPU 類錯誤。

CPU 引擎另外比較了啟動時預載（preload）與第一次失敗才載入（lazy）。

## 決定

- 拿掉 legacy 退回，相關程式與測試一併刪除。使用者決定不要走舊路徑。
- 只剩兩層：GPU 類錯誤（CUDA OOM、CUDA error）改由 CPU 上的 v5 回答；CPU 也失敗就回通用錯誤訊息，細節只進 log。
- 記憶體不足、模型檔、資料庫、程式錯誤不改用 CPU。
- CPU 引擎預設 preload。CPU 上不重排。
- 同一層連續失敗後冷卻一段時間，期滿只放一個請求去試。
- 規劃器逾時改為可設定，預設 20 秒。

## 理由與依據

- 記憶體、模型檔、資料庫、程式錯誤在兩個引擎都會遇到，換到 CPU 只多花時間。
- CPU 引擎共用已載入的成品資料，只多建一個 e5（fp32 權重 2.09 GiB）。部署主機當時可用記憶體 52 GB。
- preload 的理由是 GPU 失敗通常發生在 GPU 被佔滿時，第一個請求不該再等載入。開發機量到 lazy 的首次請求 4.0 秒，之後 0.27 秒。
- CPU 路徑在開發機（Apple Silicon，不含規劃器時間）每題中位數 0.20 到 0.38 秒。
- CPU 上重排前 20 名約 8 秒（`course_search/device.py` 註解），所以不重排。
- 出處：[#13](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/13)，v4 韌性修正回報（第三版，2026/12/06）。

## 後果與風險

- CPU 路徑少了重排，排序可能和 GPU 不同。兩者的品質差異在這次工作中未驗證。
- 部署主機 CPU 上的延遲在這次工作中未驗證。
- 端到端測試在沒有 GPU 的開發機上用注入錯誤的方式做，沒有在正式 GPU 上製造真的 OOM。
- 規劃器逾時後來在規劃器改為單一端點時改成 15 秒，見 [規劃器 ADR](2026-12-07-planner-single-endpoint.md)。

## 相關連結

- [#11](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/11)、[#13](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/13)
- [移除 legacy 檢索](2026-12-07-remove-legacy-search.md)
