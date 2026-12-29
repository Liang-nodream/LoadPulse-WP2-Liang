# LoadPulse WP2｜Calendar Models 版本導覽

此為 WP2 目前建模主線。每一版保留自己的 `calendar_models/` 程式、requirements、測試與規格，支援追溯先前實驗；**新實驗預設從 v5 開始**，不直接覆寫舊版。

## 版本索引

| 版本 | 變更重點 | 資料套件版本 | 主要執行入口（最內層） |
|---|---|---|---|
| [v1](LoadPulse_calendar_models_v1/) | Ridge M0–M2 | 2.1.0 | `main.py` |
| [v2](LoadPulse_calendar_models_v2/) | 加入 M0-H 假日診斷 | 2.1.0 | `main.py` |
| [v3](LoadPulse_calendar_models_v3/) | Ridge / 週期 P-spline GAM | 2.1.0 | `main.py` |
| [v3-PV](LoadPulse_calendar_models_v3_pv/) | Net/Gross/PV Oracle | 2.2.0 | `main.py`、`solar_experiment.py` |
| v3.1 | 求解器及超參數敏感性診斷 | 2.2.0 | `diagnose.py`、`sensitivity.py`（原版在 ZIP，v4/v5 保留入口） |
| [v4](LoadPulse_calendar_models_v4/) | GAM 交互作用架構消融、PV 分解 | 2.2.0 | `architecture_experiment.py` |
| **[v5](LoadPulse_calendar_models_v5/)** | 固定 GBDT 第二模型及跨家族穩健性診斷 | 2.2.0 | `run_experiment_v5.py` |

各現存版本外層的 README 負責版本定位；內層的 `calendar_models/README.md` 提供完整指令與輸出規格。v3.1 在現行 Git 目錄沒有獨立版本資料夾，原始快照收於 [12/29 階段性交付](../deliverables/261229.zip) 的 `history/models/`；實驗摘要及歷史輸出也在 ZIP。

## 現在如何開始

```powershell
# 從 Calendar_models/ 目錄
cd LoadPulse_calendar_models_v5/calendar_models
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_experiment_v5.py --help
```

完整實驗、工程測試及資料要求見 [v5 README](LoadPulse_calendar_models_v5/README.md)。不同版本建議使用獨立虛擬環境；早期版本與新版的依賴、資料版本、QC、求解器未必相同，不能僅用 MAE 差異直接當作純版本改進。開發期與歷史 Review 不等於獨立 Confirmation。

## 維護原則

- 版本目錄保留目前名稱及原始碼；新增版本時同時更新此表與首頁。
- 生成的 `outputs/`、`__pycache__/`、虛擬環境與未整理的大型資料留在本機；精選或完整成果壓縮到 [deliverables/](../deliverables/)。
- 保留模型技術文件、測試紀錄以及代表性簡報的歷史語境。新的交付狀態以最新 ZIP 內 `DELIVERY_CHECKLIST.md` 為準。

[返回首頁](../README.md)
