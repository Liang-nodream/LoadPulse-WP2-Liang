# v5 工程驗證（2026-12-28）

- 驗證環境 Python 3.12.16、NumPy 2.3.5、pandas 2.2.3、scikit-learn 1.8.0。
- 新增 test_v5：4 項通過；舊 test_smoke、test_solar、test_v31、test_v4：19 項重新執行通過，合計 23 項。
- 原版 17 個 Python 檔案逐 byte 比對不變；mock E3 PV run 的全部舊候選預測與原 v4 以 1e-8 MW 容差逐時一致。
- 新增測試覆蓋各層白名單與 PV 權限、固定配置與種子重現、開發日期鎖、評估期實際標籤變更不影響 Net/Gross 預測、實測 PV 分解、共同 QC、歷史 Review 不 pooled、開發 pooled、A 組寬表、GBDT 相對 GAM-D 的配對與資訊增量。
- mock CLI smoke（2025/01 Net-only）正常產生 24 個擬合、所有稽核與結果；4 個 GBDT 均為 200 iterations；metadata 含 Python 版本及 0 tuning trials。
- mock 結果僅供工程驗證，非真實 AEMO 預測效能。真實套件 v2.2.0 未在此交付環境重跑；請使用原 v4 可用環境執行本版。
- M3 暫緩；A 組統計套件實際調用未驗證；新獨立完整年度評估待團隊確認。P4 真實結果須實驗執行後才能判定。
