# 美股月度行情预测项目（v2）

基于 Shiller 美股百年月度数据集（1871-01 至 2026-08，10 字段、1868 个月），对 S&P 500 未来一月的对数价格收益（回归）与涨跌方向（分类）进行建模与滚动回测。**v1 基线**（1881-01 至 2023-06 主样本、18 特征、3 类模型家族、年度扩展窗口 + long-cash 回测）保存在 `versions/v1_2026-12-22_baseline/`；**v2** 在不改样本、不改时间切分、不覆盖 v1 结果的前提下，加入 full3 概率等权集成 + 验证集阈值、price_macro 特征集 + Huber 稳健回归、双口径回测与块 bootstrap。仅供课程教学与研究，不构成投资建议。

## 核心口径

- **主样本**：1881-01 至 2023-06，共 1710 个月（PE10 需十年盈利历史；2023-07 后股息/盈利、2023-10 后宏观字段为 0 占位）。
- **目标**：`r(t+1) = ln[P(t+1)/P(t)]`（不含股息）；方向标签 `r(t+1) > 0` 为 1。
- **特征**：v1 为 4 组 18 个（价格动量/波动 8、估值 4、利率通胀 3、盈利股息 3），三档消融集 8 / 12 / 18；v2 增加 `price_macro`（11 个 = 8 价格 + `cpi_rz` + `long_rate_rz` + `ret1_x_vol12`）。
- **切分**：70/15/15 时间切分（训练 1881-01–1980-09，验证 1980-10–2002-01，测试 2002-02–2023-06）+ 年度扩展窗口 walk-forward（22 次重训）；v2 沿用同一划分。
- **模型**：回归 Ridge / 随机森林 / HistGBDT；分类 Logistic / 随机森林 / HistGBDT；基线为历史均值、零收益、永远看涨；v2 增加 HuberRegressor（price / full / price_macro）与 full3 集成（全量三模型概率等权）。验证集调参，随机种子 42。
- **回测**：long-cash（预测涨满仓 SP500，预测跌空仓），10bp 换仓成本，0–50bp 敏感性；v2 另报总收益近似与现金按 LongRate/1200 代理双口径、2002–2012 / 2013–2023 子区间与 12 月块 bootstrap；另做 2023-10–2026-07 价格扩展段观察。

## 关键结果（walk-forward 测试集，257 个月，10bp）

| 指标 | v1 基线 | v2 改进 |
|---|---|---|
| 验证集最优配置 | 回归仅价格·HistGBDT；分类全量·逻辑回归（AUC 0.610） | 回归 price_macro·Ridge（验证 RMSE 最小）；分类 full3 + 静态验证阈值 0.450 |
| 分类模型 | Accuracy 63.0%、AUC 0.587、BAcc 0.546 | full3@0.450：Accuracy 66.9%、AUC 0.581、BAcc 0.552；固定 0.5 下限 Sharpe 0.807；val-WF 阈值 0.525 → Sharpe 0.767 |
| 永远看涨基线 | Accuracy 65.4%、AUC 0.508 | 同左 |
| 回归测试 | Spearman IC 0.11–0.16；R² 最高 0.027（验证选中配置 -0.054） | price_macro·Ridge WF R² 0.049、IC_S 0.186；full Huber R² 0.046、IC_S 0.181；price_macro Huber R² 0.056、IC_S 0.192；MA(1) 基准 R² 0.036 |
| long-cash 策略（价格/现金0） | CAGR 7.6%、Sharpe 0.779、MDD −20.1% | full3@0.450：CAGR 8.9%、Sharpe 0.856、MDD −19.2%、换仓 33 次 |
| 买入持有（同区间） | CAGR 6.8%、Sharpe 0.579、MDD −50.8% | 同左；v2 总收益+现金代理口径：Sharpe 1.051、CAGR 11.1%（v1 同口径 1.002、10.0%，属会计口径修正） |
| 价格扩展段（n=34） | Accuracy 79.4%、AUC 0.683；策略 89.0% vs 买入持有 80.6% | 同左 |

**一句话结论**：v2 以 full3 集成 + 验证集阈值把 Accuracy 提到 66.9%、Sharpe 0.856、最大回撤 −19.2%，回归 WF R² 提升到 0.046–0.056；但 AUC 未提升、阈值依赖验证协议（val-WF 0.525 → Sharpe 0.767）、bootstrap 的 Sharpe 差 CI 含 0、测试期已被 v1 使用过，因此结论是“更完整的分析框架与温和改进”，不是可交易策略。详见 `experiments/改进机会评估报告.md` 与项目报告 §5.8、§6.6。

## 快速开始

```bash
cd 数据
python -m pip install -r requirements.txt
python run_pipeline.py                       # 约 3–4 分钟，生成 v1 + v2 全部结果与 16 张图
jupyter nbconvert --to notebook --execute --inplace 美股月度行情预测_分析建模.ipynb
```

环境：Python 3.13.3、pandas 2.2.3、NumPy 2.5.0、SciPy 1.15.3、scikit-learn 1.9.0、matplotlib 3.10.3、python-docx 1.2.0、python-pptx 1.0.2。

## 目录

```
数据/
├─ 美股百年每月行情数据集.csv          # 原始数据（只读）
├─ 美股月度行情预测_分析建模.ipynb      # 已执行 Notebook（v2：55 单元、16 图）
├─ 美股月度行情预测_项目报告.docx        # Oxford 体例报告（v2：50 页、16 图、27 编号表、16 脚注）
├─ 美股月度行情预测_项目汇报.pptx        # 汇报 PPT（v2：20 页，含讲稿备注）
├─ 美股月度行情预测_需求文档.docx        # 需求文档（v2）
├─ 美股月度行情预测_项目说明.docx        # 参数 / 使用 / 环境 / 复现（v2）
├─ README.md / requirements.txt / CONTEXT.md
├─ docs/adr/0001-modeling-sample-window.md
├─ docs/adr/0002-v2-features-integration-protocol.md
├─ versions/v1_2026-12-22_baseline/    # v1 只读快照（73 文件 + SHA256 + zip）
├─ experiments/                        # 改进机会评估、实验矩阵与 5 条 track 沙盒
├─ run_pipeline.py                     # 一键运行（v1 + v2）
├─ src/                                # config, data, modeling, backtest, plotting, pipeline, v2_* …
└─ outputs/
   ├─ figures/                         # 16 张图（v1 13 + v2 3）
   ├─ results/                         # v1 结果 + v2_*.csv + run_metadata.json / run_metadata_v2.json
   └─ *.pdf                            # 报告/文档/PPT 的 PDF 渲染件（质检用）
```

## 文档

- **项目报告**：Oxford 学术报告体例——封面、摘要、目录、表格/插图清单、术语缩写、7 章正文（含 §5.8 v2 改进与 §6.6 启示）、References（脚注引用 + 字母序）、附录 A–D；真实 Word 脚注、SEQ 图表编号、TOC 域、罗马/阿拉伯分节页码、三线表。
- **分析建模 Notebook**：自包含全部模块源码，按“数据 → EDA → 特征 → 切分 → 验证 → 静态/ walk-forward → 回测 → 扩展段 → v2 改进 → 结论”分节（55 单元、16 图）。
- **汇报 PPT**：封面、目录、背景、目标、现状、技术方案、v1 结果、v2 三页改进、扩展段、难点应对、结论与 Q&A；共 20 页，每页含讲稿备注。
- **需求文档 / 项目说明**：目标、数据、解决思路、落地计划、验收与风险；参数、环境、使用、输出与复现校验基线（v1 + v2）。
- **改进机会评估**：`experiments/改进机会评估报告.md` 与 `improvement_matrix.csv` 记录 v2 入选/拒绝项与证据。

## 免责声明

所有预测、回测与图表仅用于课程教学、金融数据科学方法演示与研究复现，不构成任何投资建议、收益承诺或证券推荐。所有结果基于历史数据与简化假设（SP500 月均价、不含股息、现金收益为 0 或 10 年期利率代理、固定 bp 成本等），历史规律未必延续，实盘决策风险自担。数据来源于公开的 Shiller 美股百年月度数据集，引用请保留来源标注。
