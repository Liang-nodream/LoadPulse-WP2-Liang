# Model specification | v3 candidate

依據 C 組工作單 v0.2 §模型資訊規格、§必要工作，以及 GitHub calendar_models_v2。狀態：候選、探索性 Review；尚待團隊凍結。M0/M1/M2 為主資訊階梯；M0-H 為 v2 診斷旁支，M3 溫度待取得。

## 共同資訊與公式

- M0：hour 0–23、weekday 1–7、month 1–12（區域民用時間）。皆為預測目標時點已知的時間資訊。
- M1：加 trend_years = (target UTC − 訓練起始 UTC) / 365.25 日。固定線性形式，兩家族一致；不外推平滑趨勢。
- M2：加兩個互斥假日指標，PUBLIC_HOLIDAY ∧ weekday≤5 或 weekday≥6。未知標記為 NaN，不能當一般日。屬回顧法定日曆，尚未驗證當時發布版本。不含國家/州級、補假名稱等更細分層。
- M0-H：M0 + 上述兩個假日指標；無 trend。非主階梯。
- M3：預留概念 M2 + Temperature；目前未實作，其他天氣待定，若使用同期實際氣溫須標回顧性。

Ridge：完全沿用 v2，hour、weekday、month 完整 one-hot，額外欄位 passthrough，Ridge(alpha=1, solver=lsqr)，自由截距。各層獨立估計。

GAM：Gaussian identity-link，ŷ = β0 + f_hour(hour) + g_weekday(weekday) + f_month(month) + β_trend·trend + β_hw·holiday_weekday + β_he·holiday_weekend。各層只啟用白名單內的項。hour/月使用固定週期 cubic B-spline，hour knots 0,2,…,24（12 週期基底），month knots 1,3,…,13（6 週期基底）；weekday 七類 one-hot，trend/holiday 線性。固定 knot 不從測試資料推估。以 NumPy 增廣最小平方法最小化 SSE + alpha·Σ非截距係數² + lam·Σ兩個週期 smooth 的二階環狀差分平方。alpha=1、lam=10（候選，非調參結果）。同一 smooth basis、penalty 在所有層維持一致。自由截距不懲罰。模型不需要 pyGAM；數學上是 penalized Gaussian additive regression，不是完整論文兩階段 ETS/AR GAM。

兩模型皆為加法，不加入 hour×weekday 交互作用，亦不含 lag、氣象、QC 或疫情標記作為預測特徵。兩家族使用同一訓練及配對遮罩；不同 basis/penalty 仍屬整體模型規格差異，不能將誤差差歸因於單一平滑技術。固定 lam 與 alpha 不是同等自由度保證。各層重估所有係數。沒有預設 M0 最差或 GAM 必勝。資訊增益只對指定加入順序成立，不等於因果效應。GBDT 和完整資訊組合後續處理。
