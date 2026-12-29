# E3 原始審計資料離線重算（實測資料，不是 mock）

輸入：使用者上傳的 `pilot_2025-01-01_2026-01-01_2026-02-01_v3_solar.zip` 的 `sample_audit.csv` 與 `experiment.json`。資料為 QLD1 2025 年訓練、2026 年 1 月評估，沿用共同有效樣本遮罩（8747/744），不重新讀取 library。M0/M1 不使用假日特徵，故能忠實重建時間編碼；未重算 M2/M0-H。原始資料 ZIP 未附在新版套件，請保留使用者本機原檔。CSV 是 `replay_audit.py` 在 scikit-learn 1.8.0、NumPy 2.3.5、pandas 2.2.3 執行所得。原 LSQR 與 SVD 的 Ridge M1 MAE 僅相差約 0.0045 MW，Trend 係數差異小於 0.001 MW/年。這不支持求解器精度是 E3 大誤差的主要來源。不能由此單獨證明共線性或其他因素造成異常。
