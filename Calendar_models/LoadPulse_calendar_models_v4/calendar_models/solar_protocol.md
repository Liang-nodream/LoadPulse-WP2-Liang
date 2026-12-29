# v3-PV 候選實驗規格

本版是 LoadPulse C 組的探索性擴充，不修改 M0–M2 資訊定義或 M3 氣象規格。M0-H 是假日診斷旁支。

## 固定控制

- 同一區域、當地日期、UTC 目標、同一資料套件、固定模型家族與超參數、共同訓練與評估樣本。
- 年度趨勢依實際 elapsed years，疫情缺口不壓縮。
- M0: hour/weekday/month；M1: + trend；M2: + holiday；M0-H: 無 trend、有 holiday。
- 三種模式各自重估所有參數。GAM 保留 hour/month cyclic P-spline、weekday one-hot、trend/holiday 線性；PV 只在線性診斷模型中啟用，使用 GW 尺度，預先固定 alpha/lambda；不調參。
- 評估前日中午 origin，固定 fit cutoff；評估結果不回饋估計。

## 研究問題與限制

1. 淨負載及還原總消耗量，各自以 calendar-only 擬合。比較同時點的日內曲線、偏差、MAE、RMSE，注意目標不同，幅度及變異不同，不能宣稱預測誤差減少就是同目標的資訊價值。
2. 固定淨負載目標，calendar-only 與 calendar + observed PV。配對差 `abs(net - calendar_pred) - abs(net - oracle_pred)`；正值代表 oracle 在該時點絕對誤差較小。不保證改善，也非可部署效能；模型以回顧已知的 PV 條件描述負載。PV 與 net/gross 有定義上的關係，非獨立因果證據。
3. 日內曲線比較只能反映資料定義下的還原結果；屋頂 PV 不是所有形式的表後供電，因此 gross 不宜無條件等同全系統實際總消費。要做可部署評估，需要 forecast origin 可得的 PV 預報或具真實發布時間的歷史 PV，另訂協議。

## QC / 版本

PV QC 接受兩區間的 OK/DEGRADED_QI、排除其他；合法零保留。淨負載須 OK；gross = net + PV 必須符合。共用有效樣本及所有排除記錄明列。版本區分 library 2.2.0、底稿 row version v2.1.0、混合 Parquet SHA-256。使用 retrospective labels 與靜態法定日曆，實際歷史版本未驗證。固定 2024/2025-01 預設；改訓練期間需記錄有效樣本，不作正式確認性推論。A 組統計套件/API 與 M3 留待後續。
