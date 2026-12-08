# LoadPulse WP2 | Calendar models v3

**狀態：期間性 Review／工程 Pilot，不是正式 Confirmation。** 以 GitHub `LoadPulse_calendar_models_v2/calendar_models` 為基礎，保留 Ridge 原特徵、編碼、solver、alpha、資料介面、訓練遮罩及固定模型發布協議；新增同資訊的週期 P-spline GAM。獨立目錄，不覆蓋 v1/v2，也不需先安裝 v2。來源：https://github.com/Liang-nodream/LoadPulse-WP2-Liang/tree/main/LoadPulse_calendar_models_v2/calendar_models 。依據 `LoadPulse_C__v0.2.md` 與 `C_modeling_v025.md`，這次先完成無氣象 M0–M2；M0-H 為既有診斷旁支。

## 安裝與執行（Windows PowerShell / VS Code）

解壓縮後進入 `LoadPulse_calendar_models_v3/calendar_models/`，Python 3.10+：

```powershell
python -m pip install -r requirements.txt
python main.py
```

若已使用 v2 的環境，既有依賴足夠，可直接執行。原資料套件 `loadpulse-data==2.1.0`、資料版本前綴 v2.1.0；安裝來源 GitHub 未固定 commit，實際版本與載入表雜湊寫入 metadata。預設 QLD1，2024 當地全年名義訓練，2025/01 評估，右端不含；前日中午發布，因此訓練最後 12 小時不可用（預設發布延遲 0）。若資料完整，QLD1 為 8,772 訓練點、744 評估點。

```powershell
python main.py --region NSW1
python main.py --period post
python main.py --period pre
python main.py --help
python main.py --mock --no-plots
python -m unittest -v test_smoke
```

`post` 為 2024→2025 全年候選；`pre` 為 2018→2019；仍屬 Pilot。也可用 `--train-start`、`--test-start`、`--test-end` 自訂期間。`--gam-lam 10` 為候選固定值，不可看完 2025/01 再挑參數並宣稱獨立確認。`run_experiment.py` 與 `main.py` 等價。無網路的 mock 不需要 loadpulse-data，只需 numpy/pandas/scikit-learn/matplotlib/tzdata。

## 模型

| 層級 | Ridge | GAM | 資訊 |
|---|---|---|---|
| M0 | ✓ | ✓ | hour, weekday, month |
| M1 | ✓ | ✓ | M0 + trend_years |
| M2 | ✓ | ✓ | M1 + holiday_weekday, holiday_weekend |
| M0-H | ✓ | ✓ | M0 + holiday，無趨勢（診斷） |
| M3 | 待定 | 待定 | 溫度尚未取得 |

GAM 為 Gaussian identity-link 的 penalized additive regression，以 sklearn 的週期三次 B-spline 建立基底，NumPy 解增廣最小平方法，加入循環二階差分懲罰；不是 pyGAM，也不宣稱完整重現 Zimmermann & Ziel (2025)。Hour、Month 平滑，weekday 類別、Trend 線性、Holiday 二指標。兩家族均無 hour×weekday 交互作用、天氣、歷史負載 lag。各層獨立重新估計，所有比較使用共同訓練遮罩。詳見 model_spec.md。

## 輸出

每次執行建立唯一 `outputs/<region>/<period_dates_run_id>/`：

- `ridge/`、`gam/`：各自四層 `predictions_M0.csv` 等、逐時 long table、配對損失、指標、係數、線圖及 experiment.json；家族內沿用 M0 等 model_id。
- `ridge/predictions.csv`、`gam/predictions.csv`：完整 UTC 時間表，actual、M0/M1/M2/M0-H、品質、各層 valid、共同有效遮罩及 metadata；不補零。`predictions_common_valid.csv` 為兩家族主三層共同有效的 A 組簡表（明確排除；另有 audit）。無 M3 欄位，不可假冒四層已完成。
- `model_metrics_comparison.csv`：8 模型 MAE、RMSE、Bias、有效筆數；`common_sample_metrics.csv`：8 模型共同有效樣本指標。
- `ridge_vs_gam_summary.csv`：四組同層比較，正 mean_delta_loss_mw = GAM 絕對誤差較小。
- `paired_losses.csv` / `paired_loss_summary.csv`：每家族 6 組、跨家族 4 組，共 16 組；M1→M0-H 非巢狀對照，不解讀成單一資訊增量。
- `oos_predictions_pilot.csv`：8 模型長表，model_id 為 ridge_M0、gam_M0 等；合併資料需保留 family/level。
- `gam_smooth_effects.csv`：Hour、Month 平滑項以全類別等權均值中心化的效果（MW），不是因果效果；`model_coefficients.csv` 的 spline 係數不是各小時效果。
- `M0_comparison.png` 等：同一層級 Actual / Ridge / GAM 與殘差對照；各 family 另有原風格模型圖。`--no-plots` 可省略。
- `experiment.json`：日期、版本、固定參數、cutoff、程式及資料表雜湊、各類筆數與假設，`training_exclusion_audit.csv` / `data_exclusion_audit.csv`：排除記錄。

正式統計由 A 組定義；不自訂 failure 或 p 值。`loadpulse_stats` 尚未確認 API，未宣稱已串接。先用雙方共同時間表對接，統計套件若需完整 M3，待天氣資料加入。

## 測試與限制

本次離線 5 項單元/整合測試通過，包含 8 模型/16 配對、8772/744 時間切分、Ridge 原函數數值重算一致、未來負載擾動不改變預測、禁止特徵擾動、週期端點、缺列、負值、partial hour、DST/SA1 與疫情邊界。未執行真實 AEMO：此環境無 loadpulse-data、Parquet reader 或網路安裝能力。mock 僅工程測試，不提供實證精度。本地預設將直接使用原 v2 資料套件。工作單要求完整一年與 M3、第二模型 GBDT 尚未完成；Ridge vs GAM 是模型家族探索性比較，不替代已確認 P4。未驗證資料發布延遲及假日日曆歷史版本。
