# 檢索遇到 GPU 錯誤時改用 CPU 上的同一套檢索

- 狀態：現行
- 日期：2026/12/06

## 背景

新版檢索（#11）啟用後，有兩種情況學生拿不到課：規劃器沒有回應時要等很久才降級；GPU 發生錯誤時 `retrieve_tool` 直接回錯誤。

## 考慮過的選項

1. GPU 失敗時退回舊的 BM25 加向量檢索。
2. GPU 失敗時用同一套檢索在 CPU 上回答同一個請求。
3. 直接回錯誤訊息。

CPU 引擎另外考慮啟動時預載，或第一次失敗才載入。

## 決定

使用者決定不要走舊路徑。

- GPU 類錯誤（CUDA OOM、CUDA error）改由 CPU 上的同一套檢索回答；CPU 也失敗就回通用錯誤訊息，細節只進 log。
- 記憶體不足、模型檔、資料庫、程式錯誤不改用 CPU，因為兩邊都會遇到。
- CPU 引擎預設啟動時預載，讓第一個失敗的請求不用等載入。CPU 上不重排。
- 同一層連續失敗後冷卻一段時間，期滿只放一個請求去試。
- 規劃器逾時改為可設定。

## 功能上的後果

- CPU 路徑沒有重排，排序可能和 GPU 路徑不同。
- 依據的量測與實驗詳見本地紀錄。

## 相關連結

- [#11](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/11)、[#13](https://github.com/NCCU-AI-SYSTEM/CourseLangChain/pull/13)
- [移除舊檢索](2026-12-07-remove-legacy-search.md)
- [規劃器改為單一端點](2026-12-07-planner-single-endpoint.md)
