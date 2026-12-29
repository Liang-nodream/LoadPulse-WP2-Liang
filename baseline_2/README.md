# LoadPulse WP2｜baseline_2（早期 Pilot）

> 歷史原型：早期 Ridge Regression 與 pyGAM 的日曆預測及失效候選偵測。此目錄保留供追溯，不是目前的 v5 Calendar Models 主線。新實驗請使用 [Calendar_models/](../Calendar_models/)。

## 程式內容

| 檔案 | 用途 |
|---|---|
| [main.py](main.py) | 資料來源、訓練、預測、校準、指標、跨模型對照 |
| [model_a.py](model_a.py) | Ridge 訓練與預測 |
| [gam_model.py](gam_model.py) | pyGAM 週期特徵模型 |
| [feature_engineering.py](feature_engineering.py) | 日曆資訊 |
| [failure_detector.py](failure_detector.py) | 大誤差候選偵測 |
| [aemo_loader.py](aemo_loader.py) | 讀取 AEMO 原始半小時 CSV、聚合逐時負載 |
| [data_generator.py](data_generator.py) | 合成資料測試 |

`Australia_AEMO/` 與 `outputs/` 目前已在 Git 歷史中追蹤部分早期 CSV、圖與 JSON；不是完整新版資料庫。根目錄 .gitignore 已排除未追蹤的新原始資料、輸出及 Python 快取；不會自動移除以前已追蹤的檔案。

## 重跑歷史 Pilot（Windows PowerShell）

在此 `baseline_2/` 目錄執行；建議獨立虛擬環境：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas scikit-learn pygam matplotlib holidays
.\.venv\Scripts\python.exe main.py --source synthetic
.\.venv\Scripts\python.exe main.py --source aemo --region QLD1 --models both
```

可用 `python main.py --help` 查參數。AEMO 模式讀 `Australia_AEMO/` 的原始 CSV（例如 `AEMO_NEM_QLD1_RAW_2021H1.csv`）；若未保留，需自行取得對應版本資料再重跑。輸出預設寫入 `outputs/`；重跑前請備份已保存的舊結果，避免覆寫。不要將此原型與 v5 的 pinned 資料套件混用。

## 既有 QLD1 Pilot 紀錄

2021 年 1–4 月訓練、5 月校準、6 月測試（720 小時），取自 [model_metrics_comparison.csv](outputs/aemo/QLD1/model_metrics_comparison.csv)。

| 模型 | MAE (MW) | RMSE (MW) | 超出各自門檻的候選時數 |
|---|---:|---:|---:|
| Ridge | 1263.82 | 1371.91 | 191 |
| GAM | 466.61 | 566.35 | 46 |

門檻為校準 RMSE 的 2.5 倍。這是早期工程 Pilot，名稱、特徵、時間窗與後續 M0–M2 不同；不能視為正式 Robust Temporal Failure 或跨版本公平效能比較。

[返回首頁](../README.md) · [目前主線 v5](../Calendar_models/LoadPulse_calendar_models_v5/)
