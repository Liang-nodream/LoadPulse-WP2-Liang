# LoadPulse Calendar Models v3-PV（資料套件 v2.2.0）

本目錄是 GitHub 原 v3 的獨立副本；未修改遠端或舊資料夾。原 v3 的 README 保留為 `README_v3_reference.md`（其中 v2.1.0 安裝說明只適用舊版）。Ridge、GAM 基底、alpha=1、lambda=10、M0/M1/M2/M0-H、時間切分及疫情排除規則均保留。沒有新增氣象 M3。

## Windows / VS Code

在新資料夾 `LoadPulse_calendar_models_v3_pv/calendar_models` 開終端機。建議新建獨立 Python 環境，因為舊 v3 僅接受 library 2.1.0：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import loadpulse_data as d; print(d.__version__)"
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe solar_experiment.py
```

若已使用獨立且有 v2.2.0 的環境，可直接 `python main.py` 或 `python solar_experiment.py`。requirements 固定套件 Git commit `6c83fb38f4d70919faa2bcd0d1a4461076aa7036`，實際資料指紋由 `get_dataset_info()` 記錄。底稿的 `version` 欄位仍為 `v2.1.0+...`，並非套件版本。需要 Git、網路安裝套件；套件內含 Parquet，無須手動下載。

## 執行方式

| 指令（已選取正確 Python 環境） | 目的 |
|---|---|
| `python main.py` | 原 v3 八模型、淨負載，不因 PV 缺值排除樣本（用新版套件） |
| `python solar_experiment.py` | 三組比較，每組 8 個模型，共 24 個配置 |
| `python solar_experiment.py --train-start 2023-05-06` | 延長疫情後訓練，評估仍為 2025/01 |
| `python solar_experiment.py --region NSW1` | 改區域；五州均可 |
| `python solar_experiment.py --period post` | 2024 訓練、完整 2025 評估，仍為探索性 |
| `python solar_experiment.py --mock` | 合成資料測試（非實證） |
| `python -m unittest -v test_smoke test_solar` | 原有測試及 PV 測試 |

兩入口共用 `--train-start`、`--test-start`、`--test-end`（右端不含）、`--alpha`、`--gam-lam`、`--release-delay-hours`、`--output-dir`、`--no-plots`。預設 QLD1，2024/01/01–2024/12/31 名義訓練；2025/01/01–2025/01/31 評估。每次輸出新資料夾，不覆寫。前日當地中午 origin；訓練須在第一 origin 前取得標籤（區間結束加假設發布延遲）；QLD1 完整資料訓練上限 8772，評估 744。Gross/PV 實際歷史修訂與發布時間尚未驗證；均為回顧資料，非已驗證部署性。

## 三個實驗模式

- `net_calendar`: 原淨負載 `load_mw`，只用原時間資訊（在 PV 共同樣本上重新估計）。
- `gross_calendar`: 改用 `gross_load_mw` 作目標，仍只用原時間資訊；檢驗還原總消耗量是否更容易描述。不同預測目標，不是同一目標的增量效果。
- `net_observed_pv_oracle`: 預測 `load_mw`，在原各層資訊外額外加線性 `pv_gw = rooftop_pv_mw / 1000`。Ridge/GAM 各自重新估計。使用評估時點實測 PV，預測時點不可得；明確標示 oracle，僅回顧性分析，不是可部署 forecast、不是 M3、也不能宣稱因果效果。係數單位 MW/GW（換算每 MW 效果除以 1000）。未實作 PV 預報或 lag PV。

共同資料使用 net QC OK 且有限、非缺失，PV 有兩個實測區間、有限非負、QC 為 OK 或 DEGRADED_QI（保留完整低 QI 實測）、gross 有限且符合 net + PV。PARTIAL、MISSING、NO_RECORD 排除；保留真實夜間零、合法負淨負載；無補值。完整 UTC 網格保留；train/eval 均使用同樣 QC；評估另需 M2 日曆完整。疫情當地日期 [2020-01-30, 2023-05-06) 不參與。跨 2016-07-31T14:00Z 前的部分會由套件警告，無 PV 的資料不進共同訓練；整段早於 PV 實測則套件拒絕。單純淨負載 `main.py` 仍可使用更早資料（四州自 1999，TAS 自 2006）。PV 缺值可使 matched net 和原 v3 不同，先看 sample_audit/experiment.json。

## 主要輸出（solar_experiment.py）

`outputs/solar/<region>/<run>/`

| 檔案 | 說明 |
|---|---|
| `model_metrics_comparison.csv` | 24 組 MAE/RMSE/Bias、共同筆數 |
| `pv_oracle_summary.csv` | 固定淨負載目標，calendar vs observed PV；正 delta = MAE 改善 |
| `pv_oracle_paired_losses.csv` | 每小時同目標配對損失（保留無效列） |
| `net_vs_gross_summary.csv` | 相同時間樣本、不同目標的描述比較，不是資訊增益 |
| `ridge_vs_gam_summary.csv` | 每模式每層 Ridge/GAM 比較 |
| `hourly_actual_profile.csv/.png` | 同時點逐時平均 net、gross、PV；當地小時 |
| `hourly_metrics.csv` | 分小時誤差 |
| `gam_smooth_effects.csv` | 各模式 GAM 小時、月份中心化效果 |
| `model_coefficients.csv` | 包含 PV 係數、原 trend/holiday 係數 |
| `oos_predictions_pilot.csv` | 全部逐時結果、目標、資訊模式、品質、origin、horizon |
| `sample_audit.csv` | 完整資料排除與共同樣本稽核 |
| `<mode>/<family>/predictions.csv` | A 組介面：獨立目標/模式/家族 wide format，附 metadata 欄位 |
| `<mode>/<family>/predictions_common_valid.csv` | A 組共同有效的 M0–M2 子表（與同目錄完整表及根 metadata 一起交付） |
| `experiment.json` | 日期、版本、資料 hash、QC、fit cutoff、模型參數與程式 hash |
| `*_solar_comparison.png` | 八個配置的淨負載與 gross 比較，oracle 明確標記 |

原 `main.py` 輸出仍位於 `outputs/<region>/...`，保留原先家族內與跨家族配對格式。

## 驗證與限制

原 v3 5 項測試及新增 3 項 PV 測試通過：共同遮罩、QC、缺值、gross identity、特徵白名單、未來 PV/ gross 變動不影響 calendar-only 預測（oracle 則會改變）。本環境無法連線安裝新版真實資料套件，未實際跑 AEMO v2.2.0；合成結果不能作實證。2025/01 已反覆探索，並非 Confirmation。A 組統計套件未串接；不主張統計顯著。詳見 `solar_protocol.md`。舊 model_spec/evaluation_protocol 保留為原 calendar-only 設計參考。

資料來源：
- https://github.com/Liang-nodream/LoadPulse-WP2-Liang/tree/main/LoadPulse_calendar_models_v3
- https://github.com/HKai0723/Load_Pulse_Library/tree/6c83fb38f4d70919faa2bcd0d1a4461076aa7036
- https://github.com/HKai0723/Load_Pulse/blob/main/reports/data_dictionary.md
