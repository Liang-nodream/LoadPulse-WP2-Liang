# LoadPulse Calendar Models v4

進入 calendar_models 資料夾，參考內部 README.md。v4 為獨立版本；
保留 v3.1 所有原始入口。M3 暫緩，GBDT 留待後續。

Windows PowerShell 範例：

```powershell
cd calendar_models
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe architecture_experiment.py --solar
```

上述指令執行 2025 年 1、4、7、10 月的開發期 GAM 架構及 PV 分解比較。
詳細說明、歷史 Review、輸出與資訊限制見 calendar_models/README.md。
