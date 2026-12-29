# v5 模型規格 — P4 第二模型（預先固定候選，部分驗證）

基礎：v4_model_spec.md；既有 Ridge 和 GAM-A／B／C／D 的程式、參數、編碼、資料與切分保持不變。v5 新入口 run_experiment_v5.py、family_experiment.py，新增 gbdt_model.py。主候選 GAM-D 依此前 v4 開發分析暫列，不宣稱正式獨立驗證。

GBDT 使用 scikit-learn HistGradientBoostingRegressor，平方誤差損失，learning_rate=0.06、max_iter=200、max_leaf_nodes=31、max_depth=6、min_samples_leaf=40、l2_regularization=1、max_bins=255、random_state=42、early_stopping=False、categorical_features=None。單一配置、零調參試驗；允許樹從相同資訊學習非線性與交互作用，未強制與 GAM 相同函數形式。不同模型容量與趨勢外推特性需納入結論。特別是樹分割式 Trend 無法線性外推；加入 Trend 可能不改善。未調參不表示公平性等同最佳化預算，只能比較事前選定的候選。

hour/month 映射為原數值、固定完整週期 sine/cosine，weekday 為固定七類 one-hot。M0 僅三類資訊；M1 加 trend_years；M2 加兩類法定假日指標；M0-H 加假日但無 Trend。每層重新估計全部模型。除 PV oracle 模式，pv_gw 不進入設計。沒有 load_lag、溫度、實際評估目標、QC 或疫情標記作特徵。

M3 明確暫緩；M0-H 不等於 M3。PV oracle 模式沿用 v4 的共同樣本及目標口徑，GBDT 的直接 PV 特徵可非線性，不能解讀為與 GAM 的線性 PV係數同義。Gross−PV 使用同一次 gross 擬合及實測 PV；不得當成當時可得資訊。
