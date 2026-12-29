# LoadPulse v4｜模型規格（開發候選，非正式凍結）

## 研究問題與範圍
依 C 組工作單 v0.2，維持 M0→M1→M2 的資訊族群消融；不預設新增資訊使誤差下降。
M3（Temperature）依本次決定暫緩，不以 PV 替代。M0-H 仍為假日診斷旁支。
GBDT（P4）後續再做。v4 不宣稱已完成四層驗收。
所有 v3.1 入口原樣保留；新增 architecture_experiment.py 為 v4 入口。

## 模型候選（事先固定）
- ridge_base：v3.1 敏感性分析的 dense SVD Ridge alpha=1（與 v3 legacy LSQR 的求解器不同）。
- gam_A_additive：原始週期 P-spline GAM；alpha=1、lambda=10、Hour 12、Month 6、degree=3。
- gam_B_hour_month：A + Hour×Month。
- gam_C_hour_weekday：A + Hour×Weekday。
- gam_D_both：A + Hour×Month + Hour×Weekday。

各層重新估計全部係數；並非先擬合 M0 再固定係數。相同候選配置套用每個層級。
不加入歷史負載、溫度、QC、疫情旗標為預測因子。
非線性 Trend、Ridge alpha10、GAM Hour24 / alpha10 不混入 v4 架構比較；保留 v3.1 的 sensitivity.py 供獨立分析。

## 特徵與主方程
沿用 models.py 的 FEATURES：
M0 = hour、weekday、month；M1 = M0 + 線性 trend_years；
M2 = M1 + 平日/週末法定假日指標；M0-H = M0 + Holiday（無 Trend）。
A 的形式：yhat = b0 + f_hour(h) + f_month(m) + g_weekday(w) + 授權的 Trend / Holiday。
B、C、D 各添加指定交互作用。交互作用僅使用 M0 既有的預測時點日曆資訊。
其中 Hour / Month 使用固定週期 cubic B-spline（24 小時、12 月），weekday 使用七類 one-hot。

交互作用以兩個中心化基底相乘：T_hm(h,m) = [B_h(h)-mean_h B_h] C_hm [B_m(m)-mean_m B_m]^T。
T_hw 類似，但 weekday 使用 one-hot 減去均勻類別平均。
中心化的均值來自完整離散日曆域（24 小時、12 月、7 星期），不取自訓練或評估分布。
交互作用在均勻日曆域每個方向的邊際平均皆為 0，避免將純主效應重複解釋為交互作用。
係數空間可能仍有冗餘，alpha=1 的 L2 正則化保障擬合；不可把單個基底係數當因果效果。
同時包含兩個交互作用時，不含三重交互作用。

最小化 SSE + alpha × 非截距係數平方和 + lambda × 平滑懲罰。
主效應懲罰與 v3.1 相同：週期二階差分。
T_hm 的係數矩陣兩方向都加週期二階差分懲罰；T_hw 僅 Hour 方向加週期懲罰，
不假設 weekday 類別的順序平滑。所有懲罰事前固定，未選擇等有效自由度或最佳 lambda。
新增交互作用同時改變模型自由度與懲罰結構，結果是整體候選的描述性比較，不是單一係數因果估計。

## PV 分解（選用 --solar）
- Net Calendar：僅日曆，目標為 load_mw。
- Gross Calendar：僅日曆，目標為 gross_load_mw = load_mw + rooftop_pv_mw。
- Net Observed PV Oracle：沿用 v3-PV，以同期實測 PV（GW）為額外線性特徵預測 load_mw。
- Net Gross-minus-Observed-PV Oracle：同一 Gross Calendar 預測減去同期實測 PV MW，目標回到 load_mw。不增加擬合次數。

Gross Calendar 的誤差是不同目標，不能直接與 Net Calendar 說成資訊增益。
兩個 Oracle 皆使用預測起點尚不可取得的同期 PV，只屬事後診斷。即便效果好也不是可部署日前預測。
若要做日前版本，須用預測起點已知之 PV 預測（例如另建 PV 模型並獨立驗證），本版不加入。
同一 --solar run 的所有候選、資訊層級及模式使用完全相同的有效訓練樣本與評估時點。
不使用 --solar 的結果可能具有不同 QC 樣本，不直接與 --solar run 比較。
