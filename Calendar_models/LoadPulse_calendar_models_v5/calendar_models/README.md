# LoadPulse Calendar Models v5 — GAM / GBDT 第二模型比較

版本獨立建立自 v4，原本 v4、v3.1 未改動。保留 v4 的 `architecture_experiment.py` 及所有歷史入口；新版本請執行 `run_experiment_v5.py`（等同 `family_experiment.py`）。

## 1. Windows PowerShell 安裝

解壓縮後，在最內層有 `requirements.txt` 的 `calendar_models` 資料夾執行：

```powershell
cd calendar_models
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import loadpulse_data; print(loadpulse_data.__version__)"
```

最後應為 `2.2.0`。原本 v4 環境若已安裝上述依賴，也可以使用其完整 python.exe 路徑，不必重裝。GBDT 直接使用 scikit-learn；不需要 XGBoost、LightGBM 或額外 pip 套件。`requirements.txt` 沿用資料 library 的固定 commit；實際 Python 套件版本記錄在 experiment.json。以下以 `python` 表示已啟用 venv 的 Python。

## 2. 第一輪建議（參數已固定，不用測試月挑參數）

```powershell
# 確定新增模型可以執行（人工資料）
python -m unittest test_v5
# 快速執行一個開發月；保留與 v4 --solar 相同的 QC樣本
python run_experiment_v5.py --solar --validation-starts 2025-01-01
# 完整開發期：2025/01、04、07、10
python run_experiment_v5.py --solar
# 歷史 review；固定 E1~E4 日期與 v4 一致
python run_experiment_v5.py --solar --review E1 E2 E3 E4
```

若時間有限，先跑完整開發期與歷史 review 的 Net-only：

```powershell
python run_experiment_v5.py
python run_experiment_v5.py --review E1 E2 E3 E4
```

提示：不帶 --solar 的共用 QC 樣本可能與 --solar 不同；同一 run 裡所有候選內部對齊，可公平比較。但若要精確對照你之前的 v4 --solar 報告，請用 --solar，並確認資料雜湊及 audit 一致。`--review E3` 也可單獨執行作歷史重現，非獨立驗證。已看過的月份不應再作事後調參依據。完整期間確認性測試待團隊另定，本版沒有新增 confirmation 模式。

## 3. 模型與資訊權限

| 候選 | 用途 |
|---|---|
| ridge_base | 原本 alpha=1、SVD 參考 |
| gam_A_additive | 原始 GAM 基準 |
| gam_B_hour_month | 小時×月份消融 |
| gam_C_hour_weekday | 小時×星期消融 |
| gam_D_both | v4 主候選（兩種交互作用） |
| gbdt_fixed | P4 第二模型，HistGradientBoostingRegressor |

GBDT 固定 squared_error、learning_rate=0.06、200 rounds、max_leaf_nodes=31、max_depth=6、min_samples_leaf=40、L2=1、seed=42、early_stopping=False，**調參次數 0**。每資訊層、fold、模式全部重新估計；不以評估資料 early stop。這是固定初始候選，不是宣稱最優參數。hour/month 用數值及固定週期 sin/cos 表示，weekday 用 7 類 one-hot；資訊內容與 GAM 相同，表示法不同。樹的非線性組合可學習交互作用，但樹的 Trend 超出訓練範圍可能呈常數外推，不能當作 GAM 線性趨勢的同形效果。

| 層級 | 輸入 |
|---|---|
| M0 | Hour, Day of Week, Month |
| M1 | M0 + Trend |
| M2 | M1 + Holiday |
| M0-H | M0 + Holiday（額外消融診斷） |
| M3 | 暫緩，不輸出虛構欄位 |

所有 Calendar-only 模型皆不使用同期 PV、歷史負載、氣溫、QC 旗標、疫情旗標或其他天氣；PV 模式僅用於事後診斷，明確區分。兩種 PV oracle 以當期實測 PV 為已知值，不代表可部署預測。完整說明見 v5_model_spec.md、v5_evaluation_protocol.md。

## 4. 輸出與交付

開發期：`outputs/family_development/QLD1/<run_id>/`；歷史 Review：`outputs/family_review/QLD1/<run_id>/`。各 fold 6 架構 × 4 層 × 3 擬合模式（--solar）=72 fits，4 folds=288 次（96 組/fold 含重用 gross 的第四模式）。Net-only 各 fold 24 fits，4 folds=96 次。全部是同一 fit cutoff，保留共同無效時點明確標記。

| 檔案 | 用途 |
|---|---|
| fold_metrics.csv / development_summary.csv | MAE、RMSE、Bias、有效筆數 |
| fold_comparisons.csv / development_comparisons.csv | GBDT 對 GAM-D/A/Ridge；各架構層間增量及可選 PV 診斷 |
| fold_robustness.csv / development_robustness.csv | GAM-D 與 GBDT 的 M0→M1、M1→M2、M0→M2、M0→M0-H 的 MAE/RMSE 增量、方向是否一致 |
| gbdt_fit_audit.csv | 實際 iterations、編碼後特徵、固定參數、擬合筆數 |
| predictions.csv / hourly_metrics.csv | 保留逐時預測、實際、損失、有效標記與依小時摘要 |
| wide/ | 每 fold、mode、candidate 一份 timestamp、actual、M0/M1/M2 寬表；metadata 見同目錄完整 predictions.csv；共同有效版本供 A 組讀取 |
| experiment.json / run_log.txt | 資料與程式版本、參數、random seed、時窗、日誌（SUCCESS 代表正常完成） |
| fold_audit.csv / sample_audit.csv | 訓練截止、QC、疫情、排除及共同樣本 |
| model_coefficients.csv / interaction_effects.csv | Ridge/GAM 係數及 GAM 交互作用面；GBDT 沒有線性係數，不造假 |

增量的定義為 reference MAE − candidate MAE（RMSE 同理）。正值代表後者較好。方向一致是描述性的，不證明資訊不足；不一致也完整保留。歷史 review 不跨 E1–E4 pooled，因評估時段重複。開發期 pooled 則按有效樣本數正確計算。跑完後把整個 run_id 資料夾壓成 zip 傳回分析即可。

## 5. 工作單部分交付狀態

參考 `WP2_delivery_checklist.md`。M0–M2 模型及工程驗證支援；M3 暫緩；真實 GBDT 結果須本次執行後才可交付；A 組統計套件未驗證整合，寬表只是介面準備。先不做 M3 或完整未見年度也需明確標示為未完成，而非通過四層驗收。
