# C 組 v0.2 工作單｜階段性交付清單

| 工作項目 | v5 狀態 | 可交付證據 |
|---|---|---|
| 共用模型、特徵權限、配置 | 已實作 M0–M2；M0-H 額外診斷 | models.py、gam_model.py、gam_interactions.py、gbdt_model.py、v5_model_spec.md |
| 第一週切分與模型原型 | 已有開發規格，正式凍結待團隊確認 | v4、v5 evaluation protocol |
| M0–M2 訓練、樣本外輸出 | GAM/Ridge 的 v4 已真實跑完；GBDT 實作、mock 測試，真實結果待跑 | run_experiment_v5.py、fold_metrics.csv、predictions.csv |
| M3 溫度模型 | 暫緩（依使用者決定，不宣稱完成） | metadata m3_status |
| 時序防洩漏、共同樣本 | 保留 v4 測試，新增 GBDT 測試 | test_v4.py、test_v5.py、fold_audit.csv、sample_audit.csv |
| A 組調用 | 格式已準備，尚未實際驗證 loadpulse_stats | wide/、後續共同驗收 |
| 完整後續一年 | 本輪是期間性 Review/開發期；尚未完成正式獨立評估 | experiment.json、v5_evaluation_protocol.md |
| 重現與封裝 | 依賴、版本、固定種子、設定、run log；真實結果跑後提供 | requirements.txt、experiment.json、run_log.txt、README.md |
| P4 GBDT 第二模型 | 已加入固定候選；僅 M0–M2（含 M0-H），真實穩健性結果待跑；M3 未完成 | gbdt_model.py、gbdt_fit_audit.csv、fold_robustness.csv |

**本次交付有意縮小範圍：** 不將 M3 暫緩、A 組整合未驗證或不足一年掩蓋為工作單全部完成。GBDT 與 GAM 結果無論一致與否，均需呈現。資料與參數先固定；不使用已看過的評估期改善配置後聲稱獨立驗證。
