# v2 改进版与快照说明

- 快照时间：2026-12-22
- 版本标签：v2_2026-12-22（v1 基线快照 `versions/v1_2026-12-22_baseline/` 保持只读不动）
- 文件数：267（含原始数据、v1+v2 源码、Notebook、报告/PPT/需求/说明、16 图、全部 v1+v2 结果、实验沙盒、本说明与校验清单）
- 校验清单：`SHA256SUMS.txt`
- 完整流程：`python run_pipeline.py`（v1 + v2，约 3–4 分钟，固定种子 42）

## v1 基线（已被 v2 引用为基线）

- 验证集最优：回归 仅价格·HistGBDT（RMSE 0.0330）；分类 全量·逻辑回归（AUC 0.610）
- 选中分类 WF：Accuracy 63.0% / AUC 0.587 / BalancedAcc 0.546；永远看涨 Accuracy 65.4% / AUC 0.508
- long-cash（10bp，价格/现金0）：CAGR 7.6%、Sharpe 0.779、MDD −20.1%、换仓 71 次
- 买入持有：CAGR 6.8%、Sharpe 0.579、MDD −50.8%

## v2 改进（最小可信改动包；测试期 2002-02–2023-06，257 月）

- 分类 full3（全量 Logistic/RF/HistGBDT 概率等权）+ 静态验证 BalancedAcc 阈值 0.450：Accuracy 66.9%、BAcc 55.2%、AUC 0.581、CAGR 8.9%、Sharpe 0.856、MDD −19.2%、换仓 33 次
- 稳健下限 full3@0.5：Accuracy 62.6%、Sharpe 0.807、MDD −19.2%；验证期 walk-forward 阈值 0.525：Accuracy 61.1%、Sharpe 0.767
- 回归：price_macro·Ridge WF R² 0.0485、IC_S 0.1856、IC_P 0.2322；全量 Huber R² 0.0462、IC_S 0.1814；price_macro Huber R² 0.0555、IC_S 0.1915；MA(1) 基准 R² 0.0359、IC_S 0.1766（v1 price Ridge R² 0.0274、IC_S 0.1500）
- 双口径（10bp）：价格/现金0 8.9%/0.856/−19.2%；总收益+现金代理 11.1%/1.051/−18.9%（v1 同口径 10.0%/1.002；属会计口径修正）
- 稳健性：50bp Sharpe 0.794（v1 0.644）；2002–2012 Sharpe 0.714（v1 0.605）；2013–2023 0.990（先 v1 0.944、B&H 0.989）；12 月块 bootstrap ΔSharpe +0.062 [−0.090, 0.201]（不显著）；分档仓位拒绝（均值 0.804）
- 价格扩展段（n=34）保持不变：Accuracy 79.4%、AUC 0.683；策略 +89.0% vs +80.6%

## 边界与披露

- 测试期已被 v1 使用过一次；v2 的测试比较属探索性证据，所有选择仍只在验证集完成。
- 阈值绝对水平依赖验证协议与概率校准；集成风险改善较稳健，阈值增益不稳健。
- v2 主结论：更完整的分析框架与温和改进（风险调整收益、回撤、换手、回归排序），不是可交易策略，不构成投资建议。
- 证据与拒绝项见 `experiments/改进机会评估报告.md`、`experiments/improvement_matrix.csv` 与 `docs/adr/0002-v2-features-integration-protocol.md`。
