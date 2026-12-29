# Evaluation protocol | v3 candidate

- 預設 QLD1，名義訓練 [2024-01-01,2025-01-01)，評估 [2025-01-01,2025-02-01)，均以區域民用時區界定。延續 v2 固定 fit，不滾動重新訓練。每天的 24 小時（DST 可能不同）以前日當地 12:00 發布；horizon 為 target UTC - origin UTC（QLD1 12–35 h）。固定模型可每天產生預測，並非一年預測時距。
- 區間起點 UTC 為唯一鍵；逐時平均淨調度負載 MW。資料套件 2.1.0 / v2.1.0，沿用原 QC API。區間結束 + release_delay 為暫定可得時間，預設 0 尚未驗證。所有模型只用在第一個 origin 前已可得的訓練標籤；QLD1 完整資料名義 8784 小時、有效上限 8772。疫情排除當地 2020-01-30 至 2023-05-05 含首尾，不補跨期缺口。
- 共同訓練遮罩：非疫情、目標在訓練期、QC OK、is_missing=0、actual finite、M2 白名單完整、available_at <= first origin。保留合法負值。預測只使用各層白名單；測試負載僅用於評估。所有目標保留，即使預測或觀測無效；以 is_valid/quality_flag 標示。缺列不填零；失效/高誤差不能因數值大而刪除。
- 比較鍵：run_id/data_source/region_id/data_version/information_mode/split/timestamp/origin_time/horizon；模型以 family+level 唯一區分，actual 必須相同，兩模型 valid 才計 paired loss。另輸出兩家族主三層共同遮罩及八模型共同指標。殘差 actual-prediction，絕對損失 |residual|，平方損失 residual²；差值 reference-candidate，正為候選改善。MAE/RMSE/Bias 均 MW。正式損失、統計檢定及門檻由 A 組確認。
- 2025/01 已用於 v2 探索；本次明確為期間性 Review，無獨立 Development/Calibration/Confirmation、無正式調參或檢定。參數固定候選 alpha=1, gam_lam=10，不能根據同月結果反覆選擇後聲稱獨立確認。完整一年、多年訓練窗、rolling-origin 更新規則待事前共同凍結。年度 preset 仍為 pilot。
- metadata 保存時區、版本、資料表與程式 hash、期間、cutoff、模型設定與筆數。演算法 deterministic，不需要隨機種子；run_id 僅避免覆蓋。依賴安裝未固定 commit，實際版本記錄，正式研究需凍結依賴/資料快照。A 組 API 未確認，先輸出每家族 wide tables + metadata + exclusions；M3 未完成，勿視為完整四層驗收。M3 實際氣溫只能回顧描述；預報溫度需歷史發布資料才能聲稱可部署。
