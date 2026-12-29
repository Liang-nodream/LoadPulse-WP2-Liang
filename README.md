# LoadPulse · WP2｜電力負載預測與時間模型失效分析

> **更新日期：2026-12-29｜目前階段：Calendar Models v5 階段性交付（Development / Review）**
>
> 本儲存庫為 LoadPulse C 組／WP2 的建模與實驗紀錄。已完成 QLD1 的 M0–M2 日曆資訊階梯、M0-H 診斷旁支、Ridge／GAM／固定 GBDT 比較及 PV 回顧性分析；尚未完成正式獨立確認性實驗，也未證明 Robust Temporal Failure。

## 快速入口

| 你想做什麼 | 從這裡開始 |
|---|---|
| 快速了解目前成果、下載完整簡報及資料 | **[2026-12-29 階段性交付（ZIP）](deliverables/261229.zip)**；下載解壓後先打開 `LoadPulse_Stage_Handoff.pptx` |
| 查看最新版程式、模型、參數與重跑方式 | [Calendar Models v5](Calendar_models/LoadPulse_calendar_models_v5/) |
| 理解 v1–v5 如何演進 | [模型版本導覽](Calendar_models/) |
| 查看 W1 規格、交付日期及 A 組取用方式 | [交付成果](deliverables/) |
| 查看研究參考文獻 | [文獻索引](paper/) |

## 研究目標

建立可解釋的逐時電力負載預測模型，在控制資訊集合、預測時點、資料版本、樣本與切分相同的條件下，比較資訊增加與模型架構改變對預測誤差的影響。後續將以配對損失與跨模型結果研究可能的共同失效時段，而非單純追求最低 MAE。

主要研究資料為澳洲 AEMO National Electricity Market（NEM）。現階段的實證結果集中於 QLD1；程式支援 NSW1、VIC1、SA1、TAS1，但不代表已完成五州實驗或可直接推論台灣。

## 模型演進

| 版本 | 主要改動 |
|---|---|
| [baseline_2](baseline_2/) | 早期 Ridge／pyGAM Pilot 與失效候選偵測；歷史封存，不是目前主線 |
| [v1](Calendar_models/LoadPulse_calendar_models_v1/) | Ridge；建立 M0、M1、M2 與固定模型評估 |
| [v2](Calendar_models/LoadPulse_calendar_models_v2/) | 新增不含 Trend 的 M0-H，分辨假日與趨勢 |
| [v3](Calendar_models/LoadPulse_calendar_models_v3/) | 同資訊集合比較 Ridge 和週期 P-spline GAM |
| [v3-PV](Calendar_models/LoadPulse_calendar_models_v3_pv/) | 資料套件 2.2.0；區分 Net／Gross 負載與同期實測 PV Oracle |
| v3.1 | 求解器、Trend、GAM 平滑參數敏感性診斷；快照在 12/29 ZIP，入口亦保留於 v4/v5 |
| [v4](Calendar_models/LoadPulse_calendar_models_v4/) | GAM 小時×月份／小時×星期交互作用消融，開發期與 E1–E4 Review |
| **[v5](Calendar_models/LoadPulse_calendar_models_v5/)** | 保留 Ridge、GAM-A/B/C/D，加入固定 HistGradientBoostingRegressor（GBDT）；目前主線 |

### 資訊階梯（M0–M2）

| 層級 | 允許資訊 |
|---|---|
| M0 | 小時、星期、月份 |
| M1 | M0 + 時間趨勢（Trend） |
| M2 | M1 + 平日／週末法定假日指標 |
| M0-H | M0 + 假日（不含 Trend；診斷旁支） |
| M3 | 氣溫等氣象資訊：暫緩；不是 PV |

Calendar-only 不使用同期 PV、歷史負載、天氣、疫情或 QC 旗標作為預測特徵。PV 模式另作診斷；使用同期實測 PV 的 Oracle 並非日前可部署的預測。

## 目前實驗成果（v5）

QLD1、Net Calendar；開發期為 2025 年 1、4、7、10 月擴張窗逐月驗證。先按有效小時彙總各層，再將 M0、M1、M2、M0-H 四層 MAE 等權平均（MW）；數字越低越好。

| 候選 | 開發期 | E1 | E2 | E3 | E4 |
|---|---:|---:|---:|---:|---:|
| Ridge | 495.35 | 614.89 | 646.16 | 1163.17 | 479.08 |
| GAM-A | 468.58 | 554.57 | 606.08 | 421.50 | 461.39 |
| GAM-B | 421.25 | 533.78 | 572.74 | 384.97 | 427.94 |
| GAM-C | 460.42 | 553.38 | 604.33 | 407.69 | 451.08 |
| GAM-D | **410.17** | **529.42** | **565.75** | **373.83** | **413.49** |
| GBDT（固定候選） | 429.09 | 578.19 | 590.71 | 638.02 | 595.08 |

GAM-D 暫列主要候選，GBDT 保留作第二模型，Ridge 為線性參照。GBDT 尚未調參，與已做多輪交互作用設計之 GAM-D 成熟度不同，不能斷言整個 GBDT 家族較差。E1/E2 評估月相同、E3/E4 評估月相同，且 E1 與開發期 1 月重合；不得合併為獨立測試。

來源：[12/29 階段性交付 ZIP](deliverables/261229.zip) 內 `docs/results_review.md`、`summary/v5_family_summary.csv`。完整逐時預測、指標、audit、設定與簡報皆在同一交付包。

## 目錄與維護方式

```text
LoadPulse-WP2-Liang/
├── README.md
├── Calendar_models/       # v1–v5 各版獨立可執行程式；目前 v5
│   ├── LoadPulse_calendar_models_v1/
│   ├── LoadPulse_calendar_models_v2/
│   ├── LoadPulse_calendar_models_v3/
│   ├── LoadPulse_calendar_models_v3_pv/
│   ├── LoadPulse_calendar_models_v4/
│   └── LoadPulse_calendar_models_v5/
├── baseline_2/            # 早期 Pilot 歷史程式與既有輸出
├── deliverables/
│   ├── 261124/            # W1 設計規格與簡報
│   └── 261229.zip         # v1–v5 完整階段性交付
└── paper/                 # 研究文獻
```

各模型版本的 `calendar_models/` 內含程式、依賴、測試與詳細 README。程式維護以 Git 可追蹤的原始碼為主；階段性交付則以 ZIP 保存完整證據，不在 repo 裡展開 ZIP。

## 執行目前 v5（Windows PowerShell）

從儲存庫根目錄執行（Python 3.10+、已安裝 Git；真實 data library 安裝須能連線）：

```powershell
cd Calendar_models/LoadPulse_calendar_models_v5/calendar_models
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest test_v5
.\.venv\Scripts\python.exe run_experiment_v5.py --solar --validation-starts 2025-01-01
```

完整開發期及歷史回顧的執行方式見 [v5 技術文件](Calendar_models/LoadPulse_calendar_models_v5/calendar_models/README.md)。目前 v5 使用固定 commit 的 `loadpulse-data` 2.2.0；較早 v1–v3 使用 2.1.0，重跑時請分開 Python 環境、核對資料指紋和 `experiment.json`。

## 交付界線與後續工作

- 已有真實 QLD1 開發期及 E1–E4 Review、統一逐時資料、16 份 A 組配對寬表，以及工程和離線結果稽核。
- 尚待：控制性 GBDT Trend 消融及超參數敏感性比較、A 組統計套件共同驗收、預先凍結協議後的完整未見年度 Confirmation。
- M3 氣溫暫緩；目前無正式統計顯著性或跨模型共同失效的確認性結論。

詳細工作單完成度以 [12/29 交付包](deliverables/261229.zip) 中 `DELIVERY_CHECKLIST.md` 為準。歷代版本內的規格及測試文件保留原發行狀態，不應混同最新研究結果。
