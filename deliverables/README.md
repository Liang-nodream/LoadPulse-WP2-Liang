# LoadPulse WP2｜交付成果

本目錄是團隊查找正式設計紀錄及階段性成果的入口。依文件整理日（YYMMDD）排列；不是日常程式開發目錄。

## 交付紀錄

| 日期 | 內容 | 入口 |
|---|---|---|
| 2026-12-29 | v1–v5 階段性交付；QLD1 真實實驗、程式、統整簡報、A 組資料及稽核 | **[261229.zip](261229.zip)** |
| 2026-11-24 | W1（原工作單 v0.25）資訊階梯、預測協議、輸出 schema | [261124/](261124/) |

## 2026-12-29：最新階段性交付

ZIP 大小：83,678,558 bytes（約 79.8 MiB），內含 904 個檔案條目，解壓後根資料夾為 `LoadPulse_C_stage_v5/`。

在 GitHub 點開 ZIP 的檔案頁，再使用下載功能取得。Windows 建議解壓到較短且不在 Git 工作樹內的路徑（例如 `C:\LP\`），避免歷史實驗的深層路徑超長，也不將解壓內容重新 Commit。

| 閱讀目的 | ZIP 內部路徑 |
|---|---|
| 快速報告給組員 | `LoadPulse_Stage_Handoff.pptx` |
| 全包導覽 | `README.md` |
| 工作單達成狀態 | `DELIVERY_CHECKLIST.md` |
| v1–v5 分析結論 | `docs/results_review.md` |
| 模型、協議、格式 | `docs/model_spec.md`、`docs/evaluation_protocol.md`、`docs/prediction_schema.md` |
| A 組可直接取用的表 | `A_group/README.md`、`A_group/index.csv`、16 份配對寬表 |
| v5 真實實驗 | `results/v5/f_run1_1228/`（開發）、`results/v5/fR_run1_1228/`（歷史 E1–E4） |
| 歷史原始證據 | `history/models/`、`history/results/`、`history/specifications_W1/` |
| 重跑及驗證 | `run_experiment.py`、`verify_delivery.py`、`config/`、`requirements.txt`、`summary/verification.md` |

上表為 ZIP 內路徑，不是 GitHub 可直接瀏覽的目錄。A 組取得共同有效的 GAM-D／GBDT Net Calendar M0–M2 資料，統計套件整合仍待驗收。M3 與完整未見年度 Confirmation 未完成。

**封包完整性（SHA-256）**

```text
51bdd438221bd7cce1b93b208703267fe3292ea1f2ac464c1678bcbc3631d50c
```

Windows 可用 `Get-FileHash .\deliverables\261229.zip -Algorithm SHA256` 核對。

## 後續交付規約

- 小型設計文件可維持 YYMMDD 資料夾；完整程式／實驗交付則使用 YYMMDD.zip，避免重複放置解壓副本。
- ZIP 內至少提供閱讀入口、工作狀態、執行設定、依賴、結果來源與必要稽核。既有交付包保留不覆寫。
- README 只維護交付索引與閱讀順序；詳細數據以各交付版本為準。
- 逐步採用 GitHub Releases 或研究資料儲存位置來保存大型 ZIP，避免 Git 歷史不斷累積大型二進位檔案；若採用外部位置，仍於本頁保留日期與連結。

[返回首頁](../README.md)
