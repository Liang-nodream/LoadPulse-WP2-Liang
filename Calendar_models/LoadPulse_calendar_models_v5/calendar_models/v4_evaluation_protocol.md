# LoadPulse v4｜開發與評估協議

沿用 v3.1 / v3-PV 的 data_loader、QC、防洩漏時間定義與資料版本。
主研究目標為淨負載，日曆固定模型於每個 fold 第一天的前一日當地 12:00 完成 fit；
各預測日以前一日當地 12:00 為 origin，訓練只用 timestamp + 1h + release_delay <= 第一個 origin 的負載。
release_delay 預設 0 為暫定假設；資料/假日歷史公開修訂版本仍未核實。
UTC 區間起點為唯一時間鍵，當地時間建特徵、分組；疫情日期依區域時區排除 2020-01-30 至 2023-05-05（含）。
資料套件固定 2.2.0 的 Git commit（requirements.txt）；每個輸出記錄來源版本與雜湊。
所有缺值保持缺值；保留評估網格與 QC 排除標記。使用 PV 時，PV=0 若 QC 合格則合法，不補零。
已知高誤差或負淨負載不是排除依據。
v4 對共同無效時點保留列、實際觀測值及原因，但預測留空；不以該列計算損失。

## 開發模式（預設）
開發資料上限 2026-01-01 當地時間（排他）；不讀取 2026/01 或以後。
起點 2024-01-01，使用 2025/01、04、07、10 完整月份，擴張式訓練窗口，
每個 fold 固定 fit 並評估同一月份。其他日期以 YYYY-MM-DD 指定，需至少 12 個名義訓練月，
且每個驗證月完整處於開發上限內。保留 2025/01 為探索性開發，並非新的獨立資料。
預設每個 fold 5 架構 × 4 層 × 3 擬合模式 = 60 次（--solar），4 folds 共 240 次。
第 4 模式（Gross-minus-observed-PV）重用 Gross 預測，故共 320 組逐時結果。
Net-only 每 fold 20 次，共 80 次。模型無隨機訓練步驟。
四個不重疊驗證月以有效時數加權，pooled MAE = sum abs / n，RMSE = sqrt(sum squared / n)，Bias = sum residual / n；
同一 fold/層/候選/模式嚴格對齊。比較使用「參考 MAE − 候選 MAE」，正值表示候選誤差較低；
delta_bias 是有符號差異，非改善量。所有結果只是描述性，不事後每層挑最好的候選。

## 歷史 Review（--review E1 E2 E3 E4）
固定 v3-PV 四輪日期窗口；E1、E2 共用 2025/01；E3、E4 共用 2026/01。
此模式刻意與開發分開，已看過這些月份，不能視為獨立評估或追加調參依據。
輸出只有各輪指標與比較，不計跨輪 pooled；避免重複計權。同樣的日期與 QC 可對照先前結果，
但 Ridge 求解器為 v3.1 的 SVD，舊 v3-PV 為 LSQR。
不提供自動選模或 confirmation 模式；待團隊共同凍結 architecture 和評估規格後，
另選未使用的確認期間，在可能時完整一年；不足一年標為期間性 Review。

## 輸出與 A 組
predictions.csv 保留所有 fold × candidate × level × mode × timestamp；共同樣本內所有預測必為有限值，
若任何有效時點模型失敗則 raise，不用刪除個別模型時點處理。
wide/<fold>/<mode>/<candidate>/predictions.csv 提供 timestamp、actual、M0、M1、M2、M0-H、
資訊模式、有效狀態與版本；predictions_common_valid.csv 為同一有效時點的 M0-M2 表。
不提供虛構或空白 M3，也未宣稱成功整合 loadpulse_stats。
A 組需按 fold、mode、candidate、target、timestamp、actual（及有效標記）對齊，不能混合不同目標或 Oracle 與可取得資訊。
fold_comparisons / development_comparisons 只比較相同目標之配對誤差，逐時 loss 可由 predictions.csv 重建。
不同架構在同一資訊層、同一模式的比較不表示資訊增量；層間比較固定架構。
