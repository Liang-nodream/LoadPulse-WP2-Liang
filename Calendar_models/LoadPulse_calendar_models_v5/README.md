# LoadPulse Calendar Models v5 — GBDT 候選

以 v4 為基礎，保留所有 v4 原始入口及模型；新增固定 GBDT 模型比較。M3 先不做。

**請開啟 calendar_models 資料夾**（requirements.txt 所在處），詳細執行方式見其中 README.md。若已安裝 v4 環境，可以使用原 Python 執行新腳本。

```powershell
cd calendar_models
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_experiment_v5.py --solar
.\.venv\Scripts\python.exe run_experiment_v5.py --solar --review E1 E2 E3 E4
```

第一個真實實驗沿用 2025 年 1/4/7/10 月開發期，第二個重跑 E1–E4。兩個新輸出資料夾為 outputs/family_development 和 outputs/family_review。可拿掉 --solar 做較快的 Calendar-only 比較；QC 可能不同於舊 v4 --solar。
