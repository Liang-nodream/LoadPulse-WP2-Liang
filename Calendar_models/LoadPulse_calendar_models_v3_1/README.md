# LoadPulse v3.1

完整程式與繁體中文執行說明位於 `calendar_models/README.md`。

PowerShell：

```powershell
cd calendar_models
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe diagnose.py --experiments E3 --solar
```

原 v3-PV 主程式保留；新版入口 `diagnose.py` 與 `sensitivity.py` 為診斷與開發期敏感性分析，不自動調整正式模型。
