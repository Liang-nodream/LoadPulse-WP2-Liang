# v5 評估協議（開發與歷史 Review）

完全保留 v4_evaluation_protocol.md 的 UTC 唯一鍵、當地日曆、疫情排除、QC、共同有效樣本、日前 origin、固定 fold fit、label availability cutoff 與資料庫 v2.2.0 pinned commit。每個 fold 只在共同訓練有效列 fit，測試資料只用於 predict 及評分；GBDT 不做 early stopping。seed=42；參數、資料、程式雜湊、套件版本、執行設定與日誌記入輸出。

預設 development：2024/01 起，2025/01、04、07、10 逐月驗證，擴張窗，所有模型同一時程；開發資料不得讀取 2026/01 起。--review E1 E2 E3 E4 為 v4 已知歷史期間；其中 E1 與開發 1 月重合，E2 同 E1 評估月，E3/E4 共用 2026/01，不跨輪 pooled。年期不足，標為期間性 Review，非獨立測試。正式凍結和未見完整年度驗收另行安排。

同一模式、fold、層級比較 GBDT 與 GAM-D / A / Ridge；同一架構各層的增量為前層誤差減後層誤差。fold_robustness.csv 和 development_robustness.csv 同時展示 GAM-D 與 GBDT 同一資訊加入順序的增量（MAE/RMSE）與方向一致與否，無顯著性推論、不強迫逐層改善，也不事後每層調參。研究用途是診斷資訊族群而非單純追求最小 MAE。

所有模型同一 run 使用相同訓練與驗證時點，不因 GBDT 使用缺值機制放寬 QC；共同有效列預測必為有限值；缺失時點保留網格與原因，不補零、不去除高損失。逐時殘差為 actual − prediction。可選 --solar 保留 v4 的 gross 與兩個同期 PV oracle 診斷，Net-only 才是工作單 M0–M2 正式資訊口徑；跨目標不直接比較。A 組寬表依候選/fold/mode 分開，無 M3 欄；統計套件整合待共同驗證。
