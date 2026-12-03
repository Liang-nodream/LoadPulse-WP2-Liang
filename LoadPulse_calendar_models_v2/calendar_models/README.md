# LoadPulse WP2 | Calendar-only M0–M2 + M0-H v2

W2 工程 Pilot。獨立於舊 `baseline_2/`，不覆蓋舊 Ridge/GAM。Python 3.10+。

## 1. 安裝與執行（Windows PowerShell / VS Code）

將整個 `calendar_models/` 放在 Repository 根目錄（與 `baseline_2/` 同層），終端機執行：

```powershell
cd calendar_models
python -m pip install -r requirements.txt
python main.py
```

已安裝舊版資料套件時，可先 `python -m pip install --upgrade --force-reinstall --no-deps git+https://github.com/HKai0723/Load_Pulse_Library.git`。若本機有多個 Python 環境，安裝與執行須使用同一個解譯器。

預設呼叫套件的 `load_aemo_data(region=..., start=..., end=..., full_qc=True, exclude_covid=False, drop_missing=False)`，不需要手動下載 CSV / Parquet。內建版本檢查要求套件 2.1.0，資料 `version` 前綴為 v2.1.0。`requirements.txt` 使用套件團隊提供的 GitHub 安裝方式（未固定 Git commit；安裝後的實際資料版本會記錄）。

```powershell
python -c "import loadpulse_data as d; print(d.__version__); print(d.load_aemo_data('QLD1', year=2024).head())"
python main.py --help
```

## 2. 近期與年度實驗

| 指令 | 區域 | 訓練（當地日期） | 評估（當地日期） |
|---|---|---|---|
| `python main.py` | QLD1 | 2024 | 2025/01 |
| `python main.py --region NSW1` | NSW1 | 2024 | 2025/01 |
| `python main.py --period pre` | QLD1 | 2018 | 2019 |
| `python main.py --period post` | QLD1 | 2024 | 2025 |

年度指令是可執行的工程配置，並非正式確認性實驗。日期均為當地民用日曆、右端不含；套件的 `year=` 是 UTC 年份，所以程式使用轉換後的 UTC 起訖時間，避免當地年度邊界漏列。`--region` 支援 QLD1、NSW1、VIC1、SA1、TAS1，每次獨立執行一區。

自訂範例：

```powershell
python main.py --region QLD1 --train-start 2024-01-01 --test-start 2025-07-01 --test-end 2025-08-01
python main.py --alpha 10
python main.py --release-delay-hours 1
```

第一個自訂範例的訓練期間是 2024/01/01 至 2025/06/30（非固定一年）。不要依測試結果挑選 alpha 後把同一測試期稱為正式 Confirmation。

## 3. 模型資訊白名單

- M0：`hour`, `weekday`, `month`，皆以 one-hot 編碼；不使用 `day_type`、假日或 trend。
- M1：M0 + `trend_years`，距共同訓練起始時間的實際經過時間 / 365.25 日。
- M2：M1 + `holiday_weekday`, `holiday_weekend`，以新版 `day_type == PUBLIC_HOLIDAY` 且當地星期是平日／週末產生兩個互斥指標；一般平日、一般週末皆為 0。

四者均採相同 Ridge、alpha=1、相同共同訓練有效樣本、加法模型，不加入歷史負載、氣象、疫情標記或 QC 作為預測特徵。M2 不直接加入一般 WEEKEND 的 one-hot，避免重複 M0 的 weekday 資訊造成正則化權重改變。此為初版的兩層假日控制，**不等於** W1 的全國／州級／補假／假日前後完整分層；新版資料沒有直接提供這些分類旗標，後續需確認假日日曆或額外映射表。已包含的法定補假隨資料套件標為 PUBLIC_HOLIDAY，未單獨估計。假日標籤為回顧整理的法定日曆，尚未驗證歷史發布版本，故輸出 `information_mode=retrospective`，不聲稱已驗證可部署性。

- M0-H：M0 + `holiday_weekday`, `holiday_weekend`，不含趨勢；僅診斷旁支，不取代主階梯。

## 4. 時間與資料品質

- 目標為 `load_mw`（逐時平均淨調度負載 MW），不是總耗電量 kWh；合法負值保留。
- 每個州使用該州 IANA 時區。以 UTC 整點為唯一時間鍵，保留 DST 23/25 小時日與 SA1 當地半點；前日當地中午發布，逐筆計算時距（QLD1 一般日 12–35h）。
- 只擬合一次固定模型；第一個預測 origin 前，訓練標籤必須完整且已可取得。可得時間暫定為區間結束 + `--release-delay-hours`（預設 0，尚未驗證）。因此即使名義訓練期為 2024 全年，最後約 12 小時的標籤也不能用於第一天預測。不是資料丟失。
- 排除 2020/01/30 至 2023/05/05（當地日曆、含首尾），保留獨立 audit；不跨缺口補值。日期切分與年資料來源不同時區已處理。
- `OK` 且 actual 有限、`is_missing=0` 才可評估；`PARTIAL_HOUR`、`MISSING`、整列缺失保留記錄、標無效。M2 或 M0-H 缺少假日標籤時不產生預測，不假設為一般日。共同配對只使用兩模型均有效且 actual 一致的列。
- 此版本未實作獨立 Calibration、正式調參、rolling refit、seasonal-naive、正式失效門檻、統計檢定；`pre` / `post` 仍標記 split=pilot。年度分析需先凍結研究協議，防止重複使用 2025/01 Pilot 選模型再當作獨立 Confirmation。

## 5. 輸出

每次執行以區域、日期及隨機 run_id 建立新的 `outputs/` 子目錄，避免覆蓋舊結果。

| 檔案 | 用途 |
|---|---|
| `predictions_M0.csv`、`predictions_M1.csv`、`predictions_M2.csv` | 各模型逐時實際值、預測值、殘差、損失、品質、共同鍵 |
| `M0_prediction.png`、`M1_prediction.png`、`M2_prediction.png` | 實際/預測線圖及殘差曲線 |
| `all_models_comparison.png` | 四模型同圖 |
| `model_metrics_comparison.csv` | MAE、RMSE、Bias（actual-prediction）、有效/預期筆數 |
| `oos_predictions_pilot.csv` | 四模型 long format，W1 核心欄位與擴充欄位 |
| `paired_losses.csv` | 六組逐筆配對損失（見 v2 說明），正值代表候選改善 |
| `paired_loss_summary.csv` | 各比較的共同有效筆數及共同樣本 MAE、平均損失差 |
| `experiment.json` | 參數、版本、時間切分、資料排除數、fit cutoff、特徵與假設 |
| `data_exclusion_audit.csv` | 疫情排除目標獨立紀錄 |

MAE/RMSE/Bias 單位 MW；平方損失單位 MW²。模型各自指標可能使用不同有效集合，公平比較應看 paired summary。M2 不保證一定優於 M1。

## 6. 程式及測試

- `main.py`: CLI、固定模型訓練/預測、評估、輸出、配對。
- `data_loader.py`: v2.1.0 API、UTC grid、區域民用日曆、品質及疫情規則。
- `models.py`: 四模型特徵白名單與共用 Ridge Pipeline。
- `test_smoke.py`: mock 資料契約測試，不下載或依賴真實資料套件。

```powershell
python -m unittest -v test_smoke
```

離線測試已通過（單月完整流程、有效負值/缺值/partial hour、配對、DST/SA1、疫情邊界）。本次環境無法連線安裝套件，尚未在真實 v2.1.0 資料上執行；不能把 mock 結果視為實驗數值。

資料來源：
- https://github.com/HKai0723/Load_Pulse_Library （README、USAGE_GUIDE、loader.py）
- https://github.com/HKai0723/Load_Pulse/blob/main/reports/data_dictionary.md
- https://github.com/Liang-nodream/LoadPulse-WP2-Liang （baseline_2 與 W1 設計）

## 7. v2 新增功能

保留 v1 M0/M1/M2 模型、訓練遮罩、預測協議與參數；新增 M0-H，四個模型一律重新訓練，使用共同資料及同一 alpha。舊 outputs 不需刪除。已安裝套件者可直接 `python main.py`。

新增 `predictions_M0-H.csv`、`M0-H_prediction.png`、`model_coefficients.csv`；逐時 CSV 增加 `day_type` 供回顧分析（不會將其直接加入 M0/M1）。

配對：M0→M1、M1→M2、M0→M2、M0→M0-H、M0-H→M2、M1→M0-H。最後一組為非巢狀診斷對照，不是單一資訊增量。正 delta_loss 表示候選模型較佳。

`model_coefficients.csv` 包含 Ridge 截距、各 one-hot 係數及額外特徵係數；trend_years 係數單位 MW/年，假日係數是控制其他特徵後的 MW 修正；全類別 one-hot 係數不應單獨解讀為因果效果。

2025/01 已檢視，M0-H 是事後提出的診斷模型；其結果僅作探索，不視為獨立確認。
