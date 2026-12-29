# LoadPulse Calendar Models v4 — GAM 架構消融與 PV 負載分解

本版以 v3.1 為基礎獨立建立，不覆蓋 v3.1。既有程式、敏感性分析、資料 QC 及診斷保留。
v4 主要新增 GAM 交互作用，並增加太陽能負載分解。**M3 暫緩、GBDT 留待後續**。
這是開發期架構比較，不是正式凍結或獨立測試。

## 1. 安裝（Windows PowerShell）

解壓縮後，開啟最內層含有 requirements.txt 的 calendar_models 資料夾為工作目錄。
若尚未建虛擬環境：

```powershell
cd calendar_models
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import loadpulse_data; print(loadpulse_data.__version__)"
```

最後應印出 2.2.0。若你原本已有 v3.1 的可用 Python 虛擬環境，可以用它的完整 python.exe 路徑
執行新資料夾的腳本，不必重裝。Git 需可用，資料 library 已在 requirements.txt 固定 commit。
下列指令假設你已在 calendar_models 並啟用 .venv；亦可一律以 .\.venv\Scripts\python.exe 替代 python。

## 2. 第一次建議執行

先做工程測試，再執行完整開發期（不要先用 E3/E4 看最佳架構）：

```powershell
python -m unittest test_v4
python architecture_experiment.py --solar
```

預設 QLD1，2024/01/01 開始訓練，2025/01、04、07、10 各月驗證，
每 fold 向前擴張訓練窗，不讀入 2026 年 1 月及其後資料。
固定 Ridge alpha=1 與 GAM alpha=1、lambda=10、Hour12、Month6。
完整 5 架構 × 4 層 × 3 擬合模式 × 4 folds = 240 次模型擬合，
另將 Gross 的預測直接減去實測 PV，額外產生 80 組預測（不再擬合）。
每個模式的每個候選及資訊層級共享完全相同的訓練/驗證時點。

若想先跑一個月快速確認：

```powershell
python architecture_experiment.py --solar --validation-starts 2025-01-01
```

若先不使用太陽能：

```powershell
python architecture_experiment.py
```

上述模式不做 PV QC 遮罩，樣本可能不同，不能直接與 --solar 誤差當成配對比較。
可用 --region NSW1 / VIC1 / SA1 / TAS1 重跑同一方法（每州獨立執行）。

## 3. 模型架構

| 候選 | 說明 |
|---|---|
| ridge_base | Ridge SVD，alpha=1；與 v3.1 敏感性基準一致 |
| gam_A_additive | 原本的 GAM 對照 |
| gam_B_hour_month | GAM A + Hour×Month（日內曲線隨月份改變） |
| gam_C_hour_weekday | GAM A + Hour×Weekday（日內曲線隨星期改變） |
| gam_D_both | GAM A + 兩種交互作用 |

每個候選皆獨立重新擬合 M0、M1、M2、M0-H。交互作用只使用 M0 已有的日曆資訊，
不改變層級白名單，也不新增歷史負載或天氣特徵。中心化交互作用、對應週期平滑懲罰詳見 v4_model_spec.md。
尚未進行非線性 Trend 或新的超參數搜尋；避免同時改多個因素。
M0-H 仍是額外診斷層，不是 M3。

## 4. PV 模式（--solar）

| 代號 | 目標 | 模型輸出 |
|---|---|---|
| net_calendar | 淨負載 | 只用日曆預測淨負載 |
| gross_calendar | 還原總消耗量 | 只用日曆預測 gross |
| net_observed_pv_oracle | 淨負載 | 日曆 + 當期實測 PV |
| net_gross_minus_observed_pv_oracle | 淨負載 | Gross 預測 − 當期實測 PV |

最後兩者**只限回顧性 Oracle 評估**，並非日前能取得的資訊。
Gross 及 Net 的目標不同，不能直接用 MAE 差異當資訊增量；
分解後回到相同 Net 目標才可以做配對比較。

## 5. 如需重跑 v3-PV 的 E1–E4

在完成開發期比較後，可做歷史 Review：

```powershell
python architecture_experiment.py --solar --review E3
python architecture_experiment.py --solar --review E1 E2 E3 E4
```

E1: 2024 → 2025/01；E2: 2023–2024 → 2025/01（疫情前段照舊排除）；
E3: 2025 → 2026/01；E4: 2024–2025 → 2026/01。
不輸出跨輪合併 MAE，因 E1/E2 與 E3/E4 各自有重複評估時點。
已分析過的 2025/01、2026/01 不是獨立測試；不要拿來反覆修改參數再聲稱確認性結果。
如要單純重現舊版或 Ridge alpha10 參考，原本 main.py、solar_experiment.py、
diagnose.py、sensitivity.py 仍可照 v3.1 方式使用，輸出不會覆蓋。參見 README_v3_1_reference.md。

## 6. 提供分析資料

開發：outputs/architecture_development/QLD1/<run_id>/
歷史回顧：outputs/architecture_review/QLD1/<run_id>/

| 檔案 | 分析用途 |
|---|---|
| experiment.json | 日期、版本、程式雜湊、資料雜湊、候選、實驗定位 |
| architecture_grid.csv | 5 個候選 |
| fold_metrics.csv | 各月、層級、架構、模式 MAE/RMSE/Bias 和有效時數 |
| fold_comparisons.csv | 固定層級架構比較、資訊增量、PV 路徑對照 |
| development_summary.csv | 開發期 pooled 指標（僅開發模式） |
| development_comparisons.csv | 開發期 pooled 配對指標（僅開發模式） |
| predictions.csv | 逐時資料、實際及預測、殘差、損失、QC、時區、模型等識別欄位 |
| hourly_metrics.csv | 依當地小時摘要 |
| fold_audit.csv / sample_audit.csv | 訓練截止時間、共用樣本、疫情與 QC 排除 |
| model_coefficients.csv | 係數辨識與 Trend 等診斷 |
| interaction_effects.csv | 純 Hour×Month / Hour×Weekday 交互作用面（MW） |
| wide/ | 依 fold、mode、candidate 分組，A 組可讀的 M0–M2 寬表及有效表；不偽造 M3 |

跑完後將該 run_id 整個資料夾壓縮為 ZIP 傳回即可。
建議先傳開發期結果，再決定是否重跑歷史 E1–E4；未經團隊確認不自動選模。
如只想快速分析，可先傳 metrics、comparisons、audits、experiment.json 和 interaction_effects，
完整 diagnostics / 逐時損失分析仍需要 predictions.csv。

## 7. 無真實資料套件的測試

```powershell
python -m pip install -r requirements_offline.txt
python -m unittest test_smoke test_solar test_v31 test_v4
python architecture_experiment.py --mock --solar --validation-starts 2025-01-01
```

mock 是人工資料，只驗證程式行為，不代表 AEMO 實證結果。
正式規格與切分說明見 v4_model_spec.md、v4_evaluation_protocol.md。
原始 v3/v3-PV 文件中的版本與日期是歷史紀錄，不代表 v4 宣稱四層已完成。
