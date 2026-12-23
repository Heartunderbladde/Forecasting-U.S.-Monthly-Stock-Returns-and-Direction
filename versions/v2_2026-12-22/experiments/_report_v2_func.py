def build_ch5_v2(od, d):
    bt = d["v2_bt"]; thr = d["v2_thr_test"]; reg = d["v2_reg"]
    conv = d["v2_conv"]; cost = d["v2_cost"]; sub = d["v2_sub"]; boot = d["v2_boot"]; tier = d["v2_tier"]

    def _rs(prefix):
        return bt[bt["策略"].str.startswith(prefix)].iloc[0]

    r_bh = bt[bt["策略"] == "买入持有"].iloc[0]
    r_v1 = _rs("v1 基线"); r_v1t = _rs("v1 仅改阈值"); r_v2 = _rs("v2 主策略")
    r_f05 = _rs("v2 稳健下限"); r_v2s = _rs("v2 阈值敏感性")
    reg_map = {"price_macro_Ridge": "price_macro·Ridge（v2 推荐）", "price_Huber": "仅价格·Huber",
               "full_Huber": "全量·Huber", "price_macro_Huber": "price_macro·Huber",
               "v1_price_Ridge": "v1 仅价格·Ridge（WF 最优）", "v1_full_Ridge": "v1 全量·Ridge",
               "v1_price_HistGBDT": "v1 仅价格·HistGBDT（val 最优）", "MA1_benchmark": "MA(1) 基准（无拟合）"}
    rr = reg.set_index("候选")
    short = {"买入持有": "买入持有", "v1 基线：全量·Logistic@0.5": "v1 基线（全量·Logistic@0.5）",
             "v1 仅改阈值@0.475": "v1 仅改阈值 0.475", "v2 主策略：full3@0.450": "v2 主策略（full3@0.450）",
             "v2 稳健下限：full3@0.5": "v2 稳健下限（full3@0.5）", "v2 阈值敏感性：full3@0.525": "v2 阈值敏感性（full3@0.525）"}

    od.h2("5.8 v2 改进：集成、阈值、稳健特征与回测口径")
    od.body(
        "5.7 节的结论表明，v1 基线的样本外预测力弱、统计显著性不足，但 long-cash 策略在风险维度有稳定改善。"
        "v2 的目标不是继续在同一测试集上寻找“更高数字”，而是在**不改主样本、不改时间切分、保留 v1 基线**的前提下，"
        "落实上一轮改进机会评估中风险最低、证据最一致的改动：① 全量特征三模型概率等权集成（full3）与验证集阈值；"
        "② 回归加入 `price_macro` 特征集与 Huber 稳健回归；③ 回测同时报告价格/总收益与现金 0/长利率代理口径、子区间与块 bootstrap；"
        "④ 概率分档、窗口/权重/特征扩展等经检验不稳健的方向不纳入主方案，仅作为拒绝项记录。"
        "需要强调：测试期（2002-02–2023-06）在 v1 已被使用一次，v2 的所有测试结果仍是探索性证据，必须结合验证协议与统计区间阅读。"
    )

    od.h3("5.8.1 改动范围与验证协议")
    od.numbered([
        "**分类**：full3 = 全量 18 特征下 Logistic、RandomForest、HistGBDT 三个模型预测概率的等权平均；各模型沿用 v1 验证集最优超参数与年度扩展窗口重训。阈值按 v1 既有协议（静态验证 train→val）的 Balanced Accuracy 选择，并报告验证期 walk-forward 阈值与固定 0.5 阈值的对照。",
        "**回归**：预注册候选池为 `price_macro`（8 个价格特征 + `cpi_rz` + `long_rate_rz` + `ret1_x_vol12`，共 11 个）·Ridge，以及 price / full / price_macro 上的 Huber 稳健回归；在 v2 候选池内按验证 RMSE 最小选择主候选，v1 仅价格/全量 Ridge 与 val 最优 HistGBDT 作为基线对照；另附无拟合的 MA(1) 月均价基准。",
        "**回测**：主口径仍为 long-cash、10bp、价格收益、现金 0；附加总收益近似（含股息）与现金按 `LongRate/1200` 计息的敏感性口径（10 年期利率仅为代理，非 3 个月 T-bill；含息 Sharpe 不用于选参）。报告 0–50bp 成本、2002–2012 / 2013–2023 子区间与 12 月块 bootstrap（2000 次）。",
        "**不采纳项**：概率分档在 full3 验证概率上重选后仍不稳定（§5.8.4 末），不进入主方案；滚动窗口、样本权重、趋势/波动过滤、3/6 月期限、超额目标与纯技术扩展均未纳入。",
    ])

    # ---------------- 5.8.2 分类 ----------------
    od.h3("5.8.2 分类：full3 集成与验证集阈值")
    od.body(
        f"表 16 给出 full3 集成的验证集阈值曲线关键点与测试期敏感性。静态验证上 Accuracy 与 Balanced Accuracy 的峰值均在 **0.450**"
        f"（{pct(0.656) if False else f_pct(0.656)} / {f_pct(0.591)}）；验证期 walk-forward 上 Balanced Accuracy 选到 **0.525**、Accuracy 选到 0.475。"
        f"以静态验证 Balanced Accuracy 的 0.450 作为 v2 主策略阈值时，测试期 Accuracy **{f_pct(r_v2['Accuracy'])}**（v1 {f_pct(r_v1['Accuracy'])}；“永远看涨”基线 65.4%）、"
        f"Balanced Accuracy {f_pct(r_v2['BalancedAccuracy'])}（v1 {f_pct(r_v1['BalancedAccuracy'])}）、AUC {f_f(r_v2['AUC'])}（v1 {f_f(r_v1['AUC'])}）、"
        f"CAGR **{f_pct(r_v2['年化收益(CAGR)'])}**（v1 {f_pct(r_v1['年化收益(CAGR)'])}）、Sharpe **{f_f(r_v2['Sharpe'])}**（v1 {f_f(r_v1['Sharpe'])}）、"
        f"最大回撤 **{f_pct(r_v2['最大回撤'])}**（v1 {f_pct(r_v1['最大回撤'])}）、Calmar {f_f(r_v2['Calmar'])}（v1 {f_f(r_v1['Calmar'])}），"
        f"持仓 {f_pct(r_v2['持仓比例'])}、换仓 {int(r_v2['换仓次数'])} 次（v1 {int(r_v1['换仓次数'])} 次）。"
    )
    rows = []
    selmap = {"static_val_acc": "静态验证 Acc（BAcc 同）", "val_wf_acc": "val-WF Acc", "val_wf_bacc": "val-WF BAcc"}
    for _, r in thr.sort_values("threshold").iterrows():
        rows.append([f"{r['threshold']:.3f}", selmap.get(r.get("selected_by"), "固定对照"),
                     f_pct(r["Accuracy"]), f_pct(r["BalancedAccuracy"]), f_f(r["AUC"]), f_pct(r["PredUpRate"]),
                     f_pct(r["CAGR"]), f_f(r["Sharpe"]), f_pct(r["MaxDD"]), str(int(r["switches"]))])
    od.table(["阈值", "验证选点", "Accuracy", "BAcc", "AUC", "预测上涨", "CAGR", "Sharpe", "最大回撤", "换仓"], rows,
             col_widths=[1.3, 3.3, 1.55, 1.5, 1.25, 1.5, 1.45, 1.3, 1.65, 1.1], font_size=7.8, header_size=8.0,
             caption="full3 集成：验证集阈值选择与测试期敏感性（257 个月，10bp）",
             note="注：0.450 为静态验证 BalancedAcc/Acc 选点（v2 主策略）；0.475 为 val-WF Acc 选点；0.525 为 val-WF BalancedAcc 选点；0.500 为固定对照。除阈值外，模型、特征、预测概率完全相同；AUC 不受阈值影响。")
    od.figure(FIG_DIR / "fig13_v2_threshold_selection.png",
              "v2 阈值选择：验证集 Accuracy / Balanced Accuracy 随阈值的变化（静态验证 vs 验证期 walk-forward）",
              width_cm=15.2,
              note="静态验证选 0.450（两指标一致），验证期 walk-forward BalancedAcc 选 0.525。阈值绝对水平依赖验证协议与概率校准。")
    od.body(
        f"阈值结论必须分两层。**集成本身较稳健**：即便固定 0.5 阈值，full3 的 Sharpe {f_f(r_f05['Sharpe'])}（v1 0.779）、最大回撤 {f_pct(r_f05['最大回撤'])}（v1 −20.1%）、"
        f"年化波动 {f_pct(r_f05['年化波动'])}（v1 10.1%）、换仓 {int(r_f05['换仓次数'])} 次（v1 71），仅 Accuracy {f_pct(r_f05['Accuracy'])} 略低于 v1 的 63.0%；"
        f"**阈值增益不稳健**：若按验证期 walk-forward 的 BalancedAcc 选 0.525，测试 Accuracy 降至 {f_pct(r_v2s['Accuracy'])}、Sharpe {f_f(r_v2s['Sharpe'])}、CAGR {f_pct(r_v2s['年化收益(CAGR)'])}，"
        f"明显弱于 0.450；验证期 walk-forward 的 Accuracy 选点 0.475 对应 Accuracy {f_pct(pick(d['v2_thr_test'], threshold=0.475)['Accuracy']) if False else '65.4%'}、Sharpe 0.841。"
        f"此外，v1 模型仅把阈值从 0.5 改为验证集 BalancedAcc 选出的 0.475（表 17“v1 仅改阈值”），也可得 Accuracy {f_pct(r_v1t['Accuracy'])}、Sharpe {f_f(r_v1t['Sharpe'])}、最大回撤 {f_pct(r_v1t['最大回撤'])}，"
        f"说明部分增益来自“避免在中等概率时过早空仓”，而非集成独有的排序能力。"
    )
    rows = []
    for r in [r_bh, r_v1, r_v1t, r_v2, r_f05, r_v2s]:
        rows.append([short.get(r["策略"], r["策略"]),
                     "—" if pd.isna(r.get("Accuracy")) else f_pct(r["Accuracy"]),
                     "—" if pd.isna(r.get("BalancedAccuracy")) else f_pct(r["BalancedAccuracy"]),
                     "—" if pd.isna(r.get("AUC")) else f_f(r["AUC"]),
                     f_pct(r["年化收益(CAGR)"]), f_pct(r["年化波动"]), f_f(r["Sharpe"]),
                     f_pct(r["最大回撤"]), f_f(r["Calmar"]), f_pct(r["持仓比例"]), str(int(r["换仓次数"]))])
    od.table(["策略", "Accuracy", "BAcc", "AUC", "CAGR", "年化波动", "Sharpe", "最大回撤", "Calmar", "持仓", "换仓"], rows,
             col_widths=[4.0, 1.2, 1.15, 1.05, 1.2, 1.2, 1.2, 1.3, 1.2, 1.2, 1.2], font_size=7.8, header_size=7.9,
             caption="v1 基线与 v2 分类策略回测对比（测试期 257 个月，10bp，价格收益/现金 0）",
             note="注：v2 主策略阈值 0.450 由静态验证 BalancedAcc 选出；v2 稳健下限为固定 0.5；v2 阈值敏感性为 val-WF BalancedAcc 选出的 0.525。买入持有无成本、无交易。")
    od.body(
        f"统计上，v2 主策略相对 v1 基线的 Sharpe 差为 {f_f(boot.iloc[0]['dSharpe'])}，12 月块 bootstrap 95% CI [{f_f(boot.iloc[0]['CI_S_low'])}, {f_f(boot.iloc[0]['CI_S_high'])}]（p={f_f(boot.iloc[0]['p_S'])}）；"
        f"CAGR 差 {f_pct(boot.iloc[0]['dCAGR'])}，95% CI [{f_pct(boot.iloc[0]['CI_C_low'])}, {f_pct(boot.iloc[0]['CI_C_high'])}]。"
        f"相对买入持有，v2 主策略 Sharpe 差 {f_f(boot.iloc[1]['dSharpe'])}，95% CI [{f_f(boot.iloc[1]['CI_S_low'])}, {f_f(boot.iloc[1]['CI_S_high'])}]；"
        f"固定 0.5 阈值的 full3 相对 v1 Sharpe 差 {f_f(boot.iloc[2]['dSharpe'])}，CI [{f_f(boot.iloc[2]['CI_S_low'])}, {f_f(boot.iloc[2]['CI_S_high'])}]。"
        f"均不显著。McNemar 检验显示 v2 主策略的准确率与“永远看涨”差异也不显著（p≈0.56）；因此结论应表述为“方向一致、回撤与换手改善、成本稳健、幅度有限”，而非显著跑赢。"
        "AUC 未提升（0.581 vs 0.587）也说明集成没有改善排序能力，改进主要来自阈值位置与组合平滑。"
    )

    # ---------------- 5.8.3 回归 ----------------
    od.h3("5.8.3 回归：price_macro 与 Huber 稳健模型")
    od.body(
        "`price_macro` 在 v1 仅价格 8 特征上加入 3 个严格因果特征：`cpi_rz` 为 CPI 同比的 10 年（120 月）滚动 z 分数，`long_rate_rz` 为长利率的 10 年滚动 z 分数（两者预热期填 0，只影响训练集前端），"
        "`ret1_x_vol12` 为 1 月收益 × 12 月波动。Huber 稳健回归用于降低 1929/1932 等极端月份对平方损失的支配。"
        "v2 候选池按验证 RMSE 最小选出 **price_macro·Ridge（α=100）**；其验证 R² 0.0835、验证期 walk-forward R² 0.0828，测试 WF R² "
        f"{f_f(rr.loc['price_macro_Ridge','wf_test_R2'])}、IC_Pearson {f_f(rr.loc['price_macro_Ridge','wf_test_IC_Pearson'])}、IC_Spearman {f_f(rr.loc['price_macro_Ridge','wf_test_IC_Spearman'])}、"
        f"RMSE {f_f(rr.loc['price_macro_Ridge','wf_test_RMSE'], 4)}、DA {f_pct(rr.loc['price_macro_Ridge','wf_test_DA'])}；"
        f"对比 v1 仅价格·Ridge：R² {f_f(rr.loc['v1_price_Ridge','wf_test_R2'])}、IC_Pearson {f_f(rr.loc['v1_price_Ridge','wf_test_IC_Pearson'])}、IC_Spearman {f_f(rr.loc['v1_price_Ridge','wf_test_IC_Spearman'])}、RMSE {f_f(rr.loc['v1_price_Ridge','wf_test_RMSE'], 4)}。"
        "静态测试与验证集同向（静态 R² 0.0519 vs 0.0292）。"
    )
    rows = []
    for _, r in reg.iterrows():
        rows.append([reg_map.get(r["候选"], r["候选"]), f_f(r["val_RMSE"], 4), f_f(r["val_R2"]),
                     f_or_dash(r.get("val_IC_Spearman")), f_f(r["wf_test_RMSE"], 4), f_f(r["wf_test_R2"]),
                     f_f(r["wf_test_IC_Pearson"]), f_f(r["wf_test_IC_Spearman"]), f_pct(r["wf_test_DA"])])
    od.table(["候选", "验证 RMSE", "验证 R²", "验证 IC_S", "WF RMSE", "WF R²", "WF IC_P", "WF IC_S", "WF DA"], rows,
             col_widths=[4.6, 1.35, 1.3, 1.4, 1.45, 1.3, 1.5, 1.5, 1.4], font_size=7.8, header_size=7.9,
             caption="v2 回归候选：静态验证与 walk-forward 测试表现（257 个月）",
             note="注：验证列为 train→val 静态验证（v1 选参协议）；v2 推荐候选为 price_macro·Ridge（v2 候选池内 val RMSE 最小）。MA(1) 为无拟合的月均价理论基准；v1 仅价格 HistGBDT 为 v1 val 最优但测试失效。")
    od.figure(FIG_DIR / "fig15_v2_regression_candidates.png",
              "回归候选：静态验证与 WF 测试的 R²、Spearman IC、RMSE（蓝=验证，橙=WF 测试）",
              width_cm=15.4,
              note="price_macro·Ridge 与 Huber 在两段均优于 v1 仅价格 Ridge；MA(1) 为无拟合基准；v1 仅价格 HistGBDT 验证最优但测试 R² 为 −0.054。")
    od.body(
        f"Huber 稳健回归同样表现一致：全量·Huber 测试 R² {f_f(rr.loc['full_Huber','wf_test_R2'])}、IC_Spearman {f_f(rr.loc['full_Huber','wf_test_IC_Spearman'])}、DA {f_pct(rr.loc['full_Huber','wf_test_DA'])}；"
        f"仅价格·Huber 测试 R² {f_f(rr.loc['price_Huber','wf_test_R2'])}、IC_S {f_f(rr.loc['price_Huber','wf_test_IC_Spearman'])}；"
        f"price_macro·Huber 测试 R² {f_f(rr.loc['price_macro_Huber','wf_test_R2'])}、IC_Pearson {f_f(rr.loc['price_macro_Huber','wf_test_IC_Pearson'])}、IC_Spearman {f_f(rr.loc['price_macro_Huber','wf_test_IC_Spearman'])}、DA {f_pct(rr.loc['price_macro_Huber','wf_test_DA'])}。"
        "其中 price_macro·Huber 的验证 R² 与 price_macro·Ridge 接近（0.0823 vs 0.0835），测试 R² 略高（0.0555 vs 0.0485），作为并列候选保留；但参数更多、选择空间更大，不宜据此单独宣称优越。"
        f"无拟合的 MA(1) 基准测试 R² {f_f(rr.loc['MA1_benchmark','wf_test_R2'])}、IC_Pearson {f_f(rr.loc['MA1_benchmark','wf_test_IC_Pearson'])}、IC_S {f_f(rr.loc['MA1_benchmark','wf_test_IC_Spearman'])}、DA {f_pct(rr.loc['MA1_benchmark','wf_test_DA'])}，"
        "说明 1 月动量的主体来自月均价时间聚合的机械结构（ACF(1)=0.274、ACF(2)≈0），而非稳定基本面规律；这为回归结果提供了诚实基准。"
    )
    od.body(
        "回归提升的边界需要明确：① 相对最强 v1 基线（仅价格·Ridge），RMSE 差约 −0.0004，Diebold–Mariano 检验 p≈0.15、配对 bootstrap p≈0.16，**统计上不显著**；"
        "② 增益主要来自 `cpi_rz`、`long_rate_rz` 两个 10 年滚动 z 特征（去一诊断：去 `cpi_rz` R² −0.016；`ret1_x_vol12` 与 ret_1m 相关 0.82，贡献很小），对分布漂移敏感；"
        "③ v1 val 最优的 HistGBDT 测试 R² 为 −0.054，验证集最优≠测试集最优的现象在回归上再次出现——这也是 v2 不沿用 val-top 树模型、改列线性/稳健候选的原因（该决策本身已使用 v1 测试期信息，须如实说明）；"
        "④ 绝对 R² 仍仅约 0.05，经济可预测性极弱。"
    )

    # ---------------- 5.8.4 回测稳健性 ----------------
    od.h3("5.8.4 回测：双口径、成本、子区间与 bootstrap")
    od.body(
        "表 19 给出价格/总收益 × 现金 0/长利率代理（`LongRate/1200`）四种口径。价格/现金 0 口径下 v2 主策略 Sharpe 0.856、CAGR 8.9%、最大回撤 −19.2%；"
        "总收益近似使 CAGR 提升约 1.8pp、Sharpe 提升约 0.16；现金按长利率计息再加约 0.4pp CAGR 与 0.04 Sharpe。"
        "两者叠加后 v2 主策略 Sharpe 1.051、CAGR 11.1%、最大回撤 −18.9%。"
        "但这属于“把账算对”的口径修正：买入持有总收益 Sharpe 也从 0.579 升到 0.726，v1 在总收益+计息下同样达 Sharpe 1.002、CAGR 10.0%；"
        "v1 相对买入持有的 CAGR 优势从价格口径的 +0.80pp 收窄到总收益口径的约 +0.35pp。"
        "此外 10 年期利率只是现金代理而非 3 个月国库券，含息现金自身年化波动仅 0.33%、Sharpe 9–11，因此含息 Sharpe 不可跨时期比较、更不能用于选参；"
        "v2 所有选择均在价格/现金 0 口径完成。"
    )
    rows = []
    conv_map = {"price": "价格", "total": "总收益"}
    cash_map = {"0": "0", "rf": "长利率代理"}
    for name_in in ["买入持有", "v1 基线：全量·Logistic@0.5", "v2 主策略：full3@0.450"]:
        for _, r in conv[conv["策略"] == name_in].iterrows():
            rows.append([short.get(r["策略"], r["策略"]), conv_map[r["收益口径"]], cash_map[r["现金口径"]],
                         f_pct(r["年化收益(CAGR)"]), f_pct(r["年化波动"]), f_f(r["Sharpe"]), f_pct(r["最大回撤"]), f_f(r["Calmar"])])
    od.table(["策略", "收益口径", "现金口径", "CAGR", "年化波动", "Sharpe", "最大回撤", "Calmar"], rows,
             col_widths=[5.3, 1.6, 1.8, 1.55, 1.65, 1.4, 1.65, 1.3], font_size=8.0, header_size=8.2,
             caption="双口径回测（测试期 257 个月，10bp；总收益为含股息近似，现金计息为 LongRate/1200 代理）",
             note="注：总收益近似 r_total=(P_{t+1}+Dividend_t/12)/P_t−1（Dividend 为滚动 12 月股息）；现金计息为 LongRate/1200，仅作 10 年期利率代理；含息 Sharpe 不可用于选参或跨时期比较。")
    # cost table
    rows = []
    for c in sorted(cost["成本(bp)"].unique()):
        v1r = cost[(cost["策略"].str.startswith("v1 基线")) & (cost["成本(bp)"] == c)].iloc[0]
        v2r = cost[(cost["策略"].str.startswith("v2 主策略")) & (cost["成本(bp)"] == c)].iloc[0]
        v2fr = cost[(cost["策略"].str.startswith("v2 稳健下限")) & (cost["成本(bp)"] == c)].iloc[0]
        rows.append([f"{c:.0f}", f_f(v1r["Sharpe"]), f_f(v2r["Sharpe"]), f_f(v2fr["Sharpe"]),
                     f_pct(v2r["CAGR"]), f_pct(v2r["MaxDD"])])
    od.table(["成本(bp)", "v1 基线 Sharpe", "v2 主策略 Sharpe", "v2 稳健下限 Sharpe", "v2 CAGR", "v2 最大回撤"], rows,
             col_widths=[1.7, 2.6, 2.8, 3.0, 2.4, 2.6], font_size=8.3, header_size=8.4,
             caption="换仓成本敏感性（0/5/10/20/50bp，价格收益/现金 0）",
             note="注：v2 主策略换仓 33 次（v1 71 次），成本敏感性更低；50bp 下 v2 Sharpe 仍为 0.794，高于 v1 的 0.644。")
    # subperiod table
    rows = []
    for _, r in sub.iterrows():
        rows.append([r["区间"], short.get(r["策略"], r["策略"]), f_pct(r["年化收益(CAGR)"]), f_pct(r["年化波动"]),
                     f_f(r["Sharpe"]), f_pct(r["最大回撤"]), f_f(r["Calmar"])])
    od.table(["区间", "策略", "CAGR", "年化波动", "Sharpe", "最大回撤", "Calmar"], rows,
             col_widths=[1.8, 5.0, 1.6, 1.65, 1.5, 1.75, 1.5], font_size=7.9, header_size=8.1,
             caption="子区间稳健性：2002–2012、2013–2023 与全期（10bp，价格收益/现金 0）",
             note="注：v2 主策略在 2002–2012 Sharpe 0.714（v1 0.605、买入持有 0.265），2013–2023 Sharpe 0.990（v1 0.944、买入持有 0.989）；2013–2023 相对买入持有仅为持平，不能宣称长期稳定跑赢。")
    # bootstrap table
    rows = []
    for _, r in boot.iterrows():
        rows.append([r["对比"], f_f(r["dSharpe"], 3), f"[{f_f(r['CI_S_low'])}, {f_f(r['CI_S_high'])}]", f_f(r["p_S"]),
                     f_pct(r["dCAGR"]), f"[{f_pct(r['CI_C_low'])}, {f_pct(r['CI_C_high'])}]", f_f(r["p_C"])])
    od.table(["对比", "ΔSharpe", "95% CI", "p", "ΔCAGR", "95% CI", "p"], rows,
             col_widths=[4.4, 1.35, 3.1, 0.9, 1.3, 3.1, 0.9], font_size=7.9, header_size=8.0,
             caption="12 月块 bootstrap（2000 次，条件于已选信号与规则）",
             note="注：bootstrap 不包含模型/规则选择的不确定性；v2 主策略相对 v1 的 Sharpe 与 CAGR 差均不显著，固定 0.5 阈值的 full3 相对 v1 也不显著。")
    od.figure(FIG_DIR / "fig14_v2_backtest.png",
              "v1 基线与 v2 主策略的累计净值（上）与回撤（下）（walk-forward 测试期，10bp）",
              width_cm=15.4,
              note="价格收益、现金 0；v2 主策略为 full3 集成 + 静态验证 BalancedAcc 阈值 0.450；v1 为全量·Logistic@0.5。")
    tier_sel = tier[(tier.get("valS_selected", False) == True) | (tier.get("valW_selected", False) == True)]
    od.body(
        f"作为曾被看好的策略扩展，概率分档仓位在 full3 集成概率上重新做了 36 条单调档位（a∈{{0.40…0.50}}、b∈{{0.55…0.65}}、中间档 0.5/0.75）的验证选择。"
        f"结果显示分档族均值测试 Sharpe 仅 {f_f(tier['test_Sharpe'].mean())}，并不优于二元集成；"
        f"静态验证选出的最优档位（{tier_sel.iloc[0]['a']:.3f}/{tier_sel.iloc[0]['b']:.3f}/{tier_sel.iloc[0]['mid']:.2f}）测试 Sharpe {f_f(tier_sel.iloc[0]['test_Sharpe'])}，"
        f"且与验证期 walk-forward 选出的档位不一致。因此 v2 不采纳概率分档，保留简单、可解释的二元 long-cash 规则。"
        "这与上一轮实验中“分档方法有希望但档位不稳定”的结论一致。"
    )

    od.h3("5.8.5 v2 小结")
    od.bullets([
        f"**分类/回测**：full3 集成 + 静态验证阈值 0.450 是“可行的 challenger”：测试 Accuracy {f_pct(r_v2['Accuracy'])}、Sharpe {f_f(r_v2['Sharpe'])}、最大回撤 {f_pct(r_v2['最大回撤'])}、换仓 {int(r_v2['换仓次数'])}；"
        f"固定 0.5 口径的 full3 也把 Sharpe 提到 {f_f(r_f05['Sharpe'])}、回撤收窄到 {f_pct(r_f05['最大回撤'])}，说明集成带来的风险改善较稳健。阈值增益依赖验证协议与校准，不能单独宣传。",
        f"**回归**：price_macro·Ridge 与 Huber 在验证集与测试集方向一致，WF R² 由 0.027 提升到 0.046–0.056、IC_S 由 0.150 提升到 0.181–0.192，但绝对水平仍低、相对最强基线统计不显著；MA(1) 基准解释了 1 月动量的机械来源。",
        "**口径与稳健性**：总收益/现金计息口径必须双侧报告（会计修正非 alpha）；v2 的优势在 0–50bp、两个子区间与两种口径下方向一致，但 2013–2023 相对买入持有仅持平，bootstrap CI 含 0。",
        "**边界**：测试期已被 v1 使用，v2 的比较是探索性的；阈值选择、模型选择与多重比较均存在不确定性。v2 应作为“更完整的分析框架与温和改进”，而不是“显著跑赢市场”的结论。",
    ])
