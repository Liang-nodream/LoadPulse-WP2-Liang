# v4 交付前驗證

- 以 NumPy 2.3.5 / pandas 2.2.3 / scikit-learn 1.8.0 在交付環境測試。
- 原版 14 項 unittest 全部通過（test_smoke、test_solar、test_v31）。
- 新版 5 項 unittest 全部通過（test_v4）。
- 原 v3.1 的 14 個 Python 檔案逐 byte 比對一致。
- 完整 mock --solar 預設四個月份成功執行，60 次擬合/fold，共 240 次；
  320 組 fold 指標、80 組 pooled 指標、236160 筆逐時預測列，80 個 wide predictions 表。
- Mock 驗證小時合計 2952（744+720+744+744）。此數據是人工資料，不是 AEMO 模型研究結果。
- 測試涵蓋 additive GAM 重現、週期邊界、交互作用的均勻日曆邊際中心化、
  合成訊號學習、特徵權限、開發日期鎖、共同 QC 遮罩、預測期標籤/PV 隔離、
  Gross-minus-PV 算術關係、歷史 Review 不合併、pooled 指標計算。
- 真實 AEMO v2.2.0 套件與資料未在本次交付環境實跑；使用者需在原先可用的環境執行。
- M3、GBDT、A 組評估套件正式整合及新的獨立確認期仍未完成。
