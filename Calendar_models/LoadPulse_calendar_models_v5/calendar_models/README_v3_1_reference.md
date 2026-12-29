# LoadPulse Calendar Models v3.1 — 診斷與超參數敏感性

此版本由 v3-PV 獨立複製，定位為**研究診斷版本**，不是已選出最佳參數的新預測模型。原本 `main.py`、`solar_experiment.py`、`models.py`、`gam_model.py`、`data_loader.py` 等 v3-PV 檔案保持原樣；既有 E1–E4 結果不覆蓋。資料套件固定為 v2.2.0 Git commit `6c83fb38f4d70919faa2bcd0d1a4461076aa7036`。原版說明見 `README_v3_pv_reference.md`、`model_spec.md`、`evaluation_protocol.md`、`solar_protocol.md`。

## 1. 為什麼做 v3.1？

四輪實驗顯示：E1→E2 MAE 0/24 改善；E3→E4 MAE 6/24 改善（均為 Ridge M1/M2），GAM 0/12 改善。E3 的 Ridge M1/M2 嚴重高估，應先分辨數值求解與模型識別問題；不可直接透過調參讓 M1 勝過 M0。依 C 組工作單 v0.2，資訊權限、時間切分、共同時點必須一致，開發期調參不得利用正式測試期。M3 氣象及 GBDT 留待後續；交互作用、非線性 Trend、PV 負載分解也不在 v3.1 引入。

**已完成的實測輸出重算**：利用 E3 上傳的 `sample_audit.csv`，重建不需要假日標籤的 Ridge M0/M1 Net Calendar 特徵與原共同樣本（8747/744），比較三種求解器。M1 原 LSQR MAE=1869.2740、tight LSQR=1869.2785、SVD=1869.2785 MW；Trend 皆約 +1860.35 MW/年。用 Hour/Weekday/Month one-hot 解釋 Trend 的訓練期 R²=0.993052。這支持高度共線性的診斷，但不能證明它是唯一原因；原始 dummy coding 也使未正則化設計矩陣必然秩虧。詳見 `evidence/E3_offline_replay.csv`。這不是新版 library 完整實跑；只對原審計檔重算 M0/M1。其餘實驗需要在安裝 v2.2.0 的環境執行。

## 2. 安裝（Windows PowerShell）

解壓縮後進入內層 `calendar_models`。不要直接覆蓋 v3-PV。

```powershell
cd calendar_models
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import loadpulse_data; print(loadpulse_data.__version__)"
```

應印出 `2.2.0`。也可使用原本 v3-PV 的 v2.2.0 虛擬環境（以其 Python 執行檔完整路徑執行）。Git 必須可用。以下範例假設已啟用 venv，例如 `.\.venv\Scripts\Activate.ps1`；若 Windows 限制啟用腳本，將 `python` 換成 `.\.venv\Scripts\python.exe` 即可。

## 3. 推薦順序

### Step A：先確認 E3 的求解器診斷

```powershell
python diagnose.py --experiments E3 --solar
```

或不需新資料套件、直接使用先前的 E3 solar 結果 ZIP：

```powershell
python replay_audit.py "C:\path\pilot_2025-01-01_2026-01-01_2026-02-01_v3_solar.zip" --output-dir outputs/E3_offline_replay
```

`replay_audit.py` 只重算 Net Calendar M0/M1；audit 沒有假日標籤，故不重算 M2/M0-H。它不應取代正式 QC 或作為調參資料。`diagnose.py` 可讀取 library 完整資料，對所有四層及三個模式比較 legacy LSQR、tol=1e-12 LSQR、dense SVD（同一 alpha=1、同一設計矩陣、同一樣本）。

### Step B：完成四輪診斷

```powershell
python diagnose.py --experiments E1 E2 E3 E4 --solar
```

每次輸出至 `outputs/diagnosis/QLD1/<run_id>/`：

| 檔案 | 用途 |
|---|---|
| solver_comparison.csv | 各求解器 MAE/RMSE/Bias、Trend、訓練目標函數、梯度殘差、與 SVD 預測差異 |
| design_diagnostics.csv | 中心化設計矩陣秩、非零奇異值條件數、Trend 由日曆／其他特徵解釋的 R² |
| model_coefficients.csv | 係數逐項對照 |
| diagnostic_predictions.csv | 所有診斷目標與有效標記，逐時殘差 |
| sample_summary.csv | 訓練／評估筆數、疫情排除、fit cutoff |
| experiment.json | 窗口、版本、雜湊、候選規格、診斷用途 |

注意：R² 接近 1 意味 Trend 在該窗口可被其他特徵近似解釋，非因果關係、非模型預測 R²。中心化 full dummy 本來存在精確線性依賴，報告 `nonzero_condition` 只描述非零奇異值，不等於正則化後的條件數。相對 objective gap 小、SVD 與 tight LSQR 一致可排除明顯求解誤差，不能證明模型設定合理。Bias=actual−prediction。

### Step C：開發期超參數敏感性（先 Net-only，或直接含 PV）

```powershell
python sensitivity.py --suite full
python sensitivity.py --suite full --solar
```

若想先快速跑，`--suite core` 只執行 13 組，略過 basis 敏感性。`--solar` 使用 v3-PV 共用 QC 樣本，對 Net Calendar、Gross Calendar 與 Net + observed PV Oracle 分別評估；不加 `--solar` 則僅 Net-only（樣本可能不同，不能直接把兩個輸出當同樣本比較）。

預設固定起點 2024/01/01，驗證月份是 2025 年 1、4、7、10 月。每 fold 重新估計所有層級，擴張訓練窗口，只用第一個預測起點之前已可取得的歷史負載。2026/01/01 為排他的開發截止，程式不向 loader 請求 2026 年 1 月或之後的當地資料。2025 年 1 月曾被分析，仍屬探索性開發期，不是獨立確認；2026 年 1 月 E3/E4 也已看過，後續另保留新的未用評估期間。

```powershell
python sensitivity.py --train-start 2024-01-01 --dev-end 2026-01-01 --validation-starts 2025-01-01 2025-04-01 2025-07-01 2025-10-01 --suite full --solar
```

單一因子變動，不進行完整排列組合，不自動選最佳參數。相同 family 的每個候選會套用所有層級，避免為每個 M0/M1/M2 分別挑參數而扭曲資訊增量。固定參考點：Ridge dense SVD alpha=1；GAM alpha=1, lambda=10, Hour 12, Month 6。

| 候選組 | 測試值 |
|---|---|
| Ridge alpha | 0.1、1、10、100 |
| GAM alpha | 0.1、1、10、100 |
| GAM lambda | 1、10、100、1000 |
| GAM Hour basis | 6、12、24 |
| GAM Month basis | 4、6、12 |
| 固定 vs 依樣本數縮放懲罰 | Ridge / GAM 各一組額外候選 |

依樣本數縮放：alpha_eff=alpha×n/8769，GAM lambda_eff=lambda×n/8769。8769 是 E1 PV 共同訓練樣本數，這是本版事先固定的參考尺度，不代表最佳值。SSE 形式下此候選相當於固定平均損失相對懲罰權重；不改變資料分布本身。每組候選只改一項；縮放模式是共同懲罰倍率的一項設計。完整 17 組（Ridge 5、GAM 12），四 fold、四層、三模式共 816 次擬合。原版 legacy Ridge 與 SVD 的差異請看 Step A/B，而不是混入敏感性分析的 alpha 比較。

輸出至 `outputs/sensitivity/QLD1/<run_id>/`：

| 檔案 | 用途 |
|---|---|
| candidate_grid.csv | 預先固定的候選參數 |
| fold_metrics.csv | 每 fold／候選／層級／模式的 MAE、RMSE、Bias、有效樣本、實際正則化強度 |
| development_summary.csv | 按樣本數匯總誤差，與同家族同層基準的增量（正值＝改善） |
| fold_information_increments.csv / development_information_increments.csv | 同一候選下 M0→M1、M1→M2、M0→M0-H、M0→M2 的配對資訊增量 |
| model_coefficients.csv | 每 fold Trend／Holiday／PV 等係數 |
| fold_audit.csv | 時間切分與訓練月份覆蓋 |
| sample_audit.csv | 共同訓練與驗證標記，無缺值補零 |
| experiment.json | 版本、參數、資料及程式碼雜湊、開發期限制 |

### Step D：提供分析資料

將 Step B 的診斷輸出及 Step C 的敏感性輸出各自壓縮成 ZIP。先檢查目標函數／梯度與共線性，接著比較各 fold 的資訊增量、MAE/RMSE/Bias、Trend 係數穩定性以及懲罰縮放。選擇規格需團隊確認並凍結，不以四輪已觀察到的 pilot 誤差選參數，不自動替每層選模。v3.1 尚未將候選套到新的確認性評估期。v4 再評估交互作用、Trend 架構與負載分解，GBDT 為後續 P4 候選。

## 4. 原版入口仍可執行

`python main.py` 與 `python solar_experiment.py` 維持原版 v3-PV 行為。它們不會自動切換成 SVD 或採用開發期候選。原始八模型及 24 模型輸出格式保持相容；不要把診斷 CSV 當作 A 組正式四層輸出。M3、A 組套件串接尚未完成。

## 5. 離線測試

不需要 AEMO 套件即可跑 mock：

```powershell
python -m pip install -r requirements_offline.txt
python -m unittest test_smoke test_solar test_v31
python diagnose.py --mock --experiments E3 --solar
python sensitivity.py --mock --suite full --solar
```

Mock 數值不可視為真實 AEMO 研究證據。PV Oracle 使用同期實測太陽能，並非日前可用特徵；gross 目標不同，誤差不能直接當作同目標資訊增益。資料發布時間仍沿用原版 1 小時區間結束加可設 release delay 的假設，並未核實歷史 PV 修訂版本可用性。仍需跨區域、更多期間、A 組配對統計及新獨立期間確認。
