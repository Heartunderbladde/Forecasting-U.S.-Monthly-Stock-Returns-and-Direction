# Track e_models：扩展模型池、稳健损失、目标缩尾与概率校准

> 结论先行：本 track 找到 **1 个值得进入 v2 的回归改进方向（Huber 稳健回归）**、**1 个值得作为概率输出层但不应直接用于交易决策的改进（Platt 校准）**，以及 **2 个弱信号（Ridge·full ±2.5σ 目标缩尾、Ridge·price ±2.5σ 的符号策略）**。扩展树模型/神经网络/SVC 均未优于 v1 线性基线；验证集最优的 GradientBoosting 在 walk-forward 测试中显著恶化，再次验证“验证集最优 ≠ 测试最优”。所有选择只用训练集/验证集；测试集仅用于最终报告。

## 1. 问题

v1 的模型池只有 Ridge/Logistic、RandomForest、HistGBDT。本 track 回答四个问题：

1. 扩展回归/分类模型池（ElasticNet/Lasso、Huber、ExtraTrees、GradientBoosting、AdaBoost、MLP、SVR、SVC、KNN、L1/ElasticNet Logistic）能否提升样本外指标？
2. 训练时对 `target_log` 做 1%/99% 或 ±2.5σ 缩尾、或使用 Huber 稳健损失，能否改善回归 WF 指标？
3. 对 v1 最优分类器（full·Logistic，C=0.1）做 Platt / isotonic 概率校准（只用验证集标签拟合），能否改善 Brier、Accuracy、BalancedAcc 与回测 Sharpe/MDD？
4. 哪些发现值得进入 v2，哪些应放弃？

## 2. 方法

### 2.1 数据与切分

沿用 v1 主样本：1881-01–2023-06（1710 月）；训练 1881-01–1980-09（1197 月）；验证 1980-10–2002-01（256 月）；测试 2002-02–2023-06（257 月）。上涨月占比：训练 55.1%、验证 62.1%、测试 65.4%。特征集只使用与 v1 相同的 `price`（8）与 `full`（18）；评估按 v1 口径：回归为月度对数价格收益 `target_log`，分类为 `target_dir`（纯价格，不含股息），long-cash 回测成本 10bp。

v1 参考（由本脚本重算并与 `outputs/results/` 精确核对）：
- 回归验证集最优：price·HistGBDT（val RMSE 0.03300）；v1 WF **RMSE 最优**：price·Ridge（WF RMSE 0.03772，R² 0.0274，IC_Spearman 0.150，DA 0.623，符号策略 Sharpe 0.750，MDD −21.0%）。注：v1 回归符号策略回测中 Sharpe 最高的是 price_val·HistGBDT（0.8835），其次 price·RF（0.837）、full·Ridge（0.813）；本 track 回归主选择指标为 RMSE，回测指标仅作辅助。
- 分类验证集最优：full·Logistic（val AUC 0.61045）；WF 测试：Acc 63.04%，BAcc 54.55%，AUC 0.5871，Brier 0.2283，Sharpe 0.7794，MDD −20.1%。

### 2.2 防泄露与选择规则

- 所有候选模型：在训练集（1881-01–1980-09）拟合，在验证集做小网格选参（回归取 RMSE 最小、分类取 AUC 最大）。标准化器、目标标准化器（MLP/SVR 对 y 标准化）均在 `Pipeline`/`TransformedTargetRegressor` 内只用训练折拟合。
- **WF 测试对象**：回归按验证集 RMSE 取 top3；分类按验证集 AUC 取 top3。另：`price·KNN` 验证集 AUC 排名第 4，未进入 top3，其 WF 结果仅作为**探索性**补充并明确标注“存在测试集窥视风险，不可直接采纳”（第 4.5 节）。
- **稳健损失/缩尾**：按任务要求在 Ridge/HistGBDT（price 与 full）上预先指定测试 `none / 1%–99% / ±2.5σ` 三个变体（固定 v1 超参数）；HuberRegressor 测 ε=1.35/1.5，alpha 仅在验证集小网格上选。缩尾阈值每折只由该折训练标签计算（审计见 `winsor_fold_audit.csv`：验证折裁剪 24/1197 月，WF 各年裁剪 24–41 月，约 2.0–2.4%）。
- **校准器**：只用 2002-02 之前的数据拟合。主口径为 train→val 静态验证预测；另测验证期（1980-10–2002-01）扩展窗口 WF 预测（同样只用测试前标签）。阈值只在验证集选择；测试集只报告。
- 随机种子 42；总运行时间 **298.1 秒**（约 5.0 分钟）；v1 参考指标与 `outputs/results/` 完全一致（最大误差 <1e-8；Logistic 测试概率最大差 6.9e-17）。

### 2.3 候选模型与小网格

| 任务 | 模型 | 网格（均在验证集选择） |
|---|---|---|
| 回归 | ElasticNet / Lasso | alpha 6 档 × l1_ratio 3 档 / alpha 6 档 |
| 回归 | Huber | alpha {1e-4,0.1,1,10,100,300,1000,3000,10000,30000} × ε {1.35,1.5} |
| 回归 | ExtraTrees(300) | depth {4,8,None} × leaf {5,15,30} |
| 回归 | GradientBoosting | lr {0.03,0.05,0.1} × depth {2,3} × leaf {10,20,30} × n_est {100,200} |
| 回归 | AdaBoost(200, DT depth2) | lr {0.05,0.1,0.5} × loss {linear,square} |
| 回归 | MLP（y 标准化） | hidden {(16,),(32,16)} × alpha {0.1,1,10}，early stopping |
| 回归 | SVR(RBF，y 标准化) | C {0.5,1,2,5} × ε {0.1,0.2,0.3} × gamma {scale,0.003,0.005,0.01} |
| 回归 | KNN | k {50,100,200} × weights {uniform,distance} |
| 分类 | Logistic L1 / ENet | C {0.01,0.1,1,10}；L1=liblinear，ENet(l1_ratio=0.5)=saga |
| 分类 | ExtraTrees(300) | depth {4,8,None} × leaf {5,15,30} |
| 分类 | GradientBoosting | lr {0.03,0.05,0.1} × depth {2,3} × leaf {10,20,30}，n_est=200 |
| 分类 | AdaBoost(200) | lr {0.05,0.1,0.5} × base depth {1,2} |
| 分类 | MLP | hidden {(16,),(32,16)} × alpha {0.1,1,10}，early stopping |
| 分类 | KNN | k {25,50,75,100,150,200,300} × weights {uniform,distance} |
| 分类 | SVC(RBF, probability=True) | C {0.01,0.1,1} × gamma {scale,0.005,0.01,0.02} |

共 456 个验证集网格组合（回归 310、分类 146），验证筛选总耗时约 165 秒；完整逐组合结果见 `val_grid_results.csv`。

### 2.4 目标缩尾与稳健损失

- 缩尾：`WinsorizedTargetRegressor` 在每折 `fit` 时计算训练标签的 1%/99% 分位或 mean±2.5σ，只裁剪训练标签；预测仍输出原始尺度，评估对原始 `target_log`。
- Huber：`HuberRegressor(alpha, epsilon)`；ε=1.35/1.5；alpha 在 10 档网格内由验证集 RMSE 选；对照为同特征集 v1 Ridge（alpha=100）。alpha 最优在内部：price 1000、full 10000（网格上限 30000，非边界）。

### 2.5 概率校准

对 v1 最优分类器 full·Logistic（C=0.1）：
- `raw`：原始 WF 概率；
- `platt_val`：在 train→val 静态预测 `logit(p)` 上拟合 LogisticRegression（C=1e6，仅 2 个参数），应用到 WF 测试概率；
- `iso_val`：在静态验证概率上拟合 IsotonicRegression（y_min=0, y_max=1, clip），应用；
- `platt_wfval / iso_wfval`：在验证期（1980–2001）扩展窗口 WF 预测上拟合（仅用测试前数据），作为“校准器拟合口径”的稳健性对照。

## 3. 验证集结果（仅训练集拟合，1980-10–2002-01）

### 3.1 回归候选（每个模型取验证集最优特征集）

| 模型 | 特征集 | val RMSE | val R² | val ICs | val DA | 选中 WF |
|---|---|---|---|---|---|---|
| **GradientBoosting** | price | **0.03257** | 0.1136 | 0.2941 | 0.6328 | ✅ top1 |
| SVR | price | 0.03338 | 0.0688 | 0.2391 | 0.6133 | ✅ top2 |
| Huber | price | 0.03340 | 0.0681 | 0.2464 | 0.6289 | ✅ top3 |
| ElasticNet | price | 0.03348 | 0.0635 | 0.2295 | 0.5977 | — |
| Lasso | price | 0.03350 | 0.0624 | 0.2386 | 0.6094 | — |
| MLP | price | 0.03369 | 0.0519 | 0.2479 | 0.6016 | — |
| ExtraTrees | price | 0.03369 | 0.0517 | 0.2251 | 0.6133 | — |
| KNN | price | 0.03396 | 0.0364 | 0.2017 | 0.5547 | — |
| AdaBoost | full | 0.03499 | −0.0228 | 0.2038 | 0.5391 | — |
| *v1 参考：HistGBDT* | *price* | *0.03300* | *0.0902* | *0.2899* | *0.6250* | *val 最优基线* |
| *v1 参考：Ridge* | *price* | *0.03353* | *0.0607* | *0.2385* | *0.6226* | *v1 WF 最优* |

要点：GradientBoosting 在验证集上确实超过 v1 最优（RMSE 0.03257 vs 0.03300，R² 0.114 vs 0.090），但优势很小且来自更深/更慢的树。full 特征集内最好的是 GradientBoosting·full（0.03363）、其次 SVR·full（0.03372）；Huber·full（0.03378，R² 0.0464，ICs 0.2048，DA 0.6250）列 full 内第 3、全部 18 个回归候选中第 10，但仍优于 v1 full 的 RF（0.03386）、HistGBDT（0.03408）与 Ridge（0.03453）。ElasticNet/Lasso 与 SVR/Huber 的验证集表现几乎重合（RMSE 相差 <0.00015），说明在 price 特征上信号主要由线性/近线性成分驱动。

### 3.2 分类候选（每个模型取验证集最优特征集）

| 模型 | 特征集 | val AUC | val Acc | val BAcc | val Brier | 选中 WF |
|---|---|---|---|---|---|---|
| **GradientBoosting** | price | **0.60640** | 0.5977 | 0.5615 | 0.2337 | ✅ top1 |
| LogisticENet | full | 0.60585 | 0.5977 | 0.5595 | 0.2336 | ✅ top2 |
| LogisticL1 | full | 0.60455 | 0.5859 | 0.5682 | 0.2409 | ✅ top3 |
| KNN | price | 0.59748 | 0.5938 | 0.5564 | 0.2339 | 探索性（rank #4） |
| AdaBoost | price | 0.59590 | 0.6172 | 0.5632 | 0.2340 | — |
| SVC | full | 0.59288 | 0.6055 | 0.5357 | 0.2346 | — |
| MLP | price | 0.58815 | 0.5977 | 0.5455 | 0.2342 | — |
| ExtraTrees | price | 0.58322 | 0.6172 | 0.5411 | 0.2331 | — |
| *v1 参考：Logistic* | *full* | *0.61045* | *0.5898* | *0.5673* | *0.2374* | *v1 最优基线* |

要点：没有任何新分类模型在验证集 AUC 上超过 v1 full·Logistic（0.61045）；最接近的 GBC·price、ENet·full、L1·full 均在 0.6045–0.6064。price 特征上的 L1/ENet（C=10）与 v1 Logistic 完全持平（0.5968–0.5970），验证集上无增益。ExtraTrees/AdaBoost/MLP/SVC 的 AUC 均明显更低。

## 4. Walk-forward 测试结果（测试集仅用于最终报告）

### 4.1 统一模型池表（val 指标 + WF 测试指标 + 耗时 + verdict）

下表为验证集入选/参考/探索性配置；val 指标为验证集最优值，WF 指标为 2002-02–2023-06（257 月）。未入选 WF 的 27 个验证集配置（val 指标与网格耗时）见 `model_pool_summary.csv` 与 `val_best_by_model.csv`。

| 任务 | 特征集 | 模型 | 验证集依据 | val 指标 | WF 测试指标（@0.5；回归为符号策略） | 耗时(s) | verdict |
|---|---|---|---|---|---|---|---|
| 回归 | price | **HistGBDT (v1)** | v1 val 最优 | RMSE 0.03300 / R² 0.090 / ICs 0.290 | RMSE 0.03927 / R² −0.054 / ICs 0.108 / DA 0.599 / Sharpe 0.566 / MDD −28.5% | 0.1+2.5 | v1_baseline |
| 回归 | price | **Ridge (v1)** | v1 WF 最优 | RMSE 0.03353 / R² 0.061 / ICs 0.239 | RMSE 0.03772 / R² 0.027 / ICs 0.150 / DA 0.623 / Sharpe 0.750 / MDD −21.0% | 0.02+0.2 | v1_baseline |
| 回归 | price | GradientBoosting | val RMSE #1 | RMSE 0.03257 / R² 0.114 / ICs 0.294 | RMSE 0.04010 / R² −0.099 / ICs 0.085 / DA 0.588 / Sharpe 0.564 / MDD −26.6% | 17.5+19.7 | **negative** |
| 回归 | price | Huber (α=1000, ε=1.35) | val RMSE #3 | RMSE 0.03340 / R² 0.068 / ICs 0.246 | RMSE 0.03752 / R² 0.038 / ICs 0.157 / DA 0.646 / Sharpe 0.842 / MDD −20.1% | 0.4+0.4 | **promising** |
| 回归 | price | SVR | val RMSE #2 | RMSE 0.03338 / R² 0.069 / ICs 0.239 | RMSE 0.03742 / R² 0.043 / ICs 0.157 / DA 0.646 / Sharpe 0.821 / MDD −23.4% | 4.8+1.9 | **promising** |
| 分类 | full | **Logistic (v1)** | v1 val 最优 | AUC 0.61045 / Acc 0.5898 / BAcc 0.5673 | Acc 0.6304 / BAcc 0.5455 / AUC 0.5871 / Brier 0.2283 / Sharpe 0.779 / MDD −20.1% | 0.02+0.4 | v1_baseline |
| 分类 | price | GradientBoosting | val AUC #1 | AUC 0.60640 / Acc 0.5977 / BAcc 0.5615 | Acc 0.5759 / BAcc 0.4986 / AUC 0.5485 / Brier 0.2364 / Sharpe 0.478 / MDD −31.0% | 12.9+16.6 | **negative** |
| 分类 | full | LogisticENet | val AUC #2 | AUC 0.60585 / Acc 0.5977 / BAcc 0.5595 | Acc 0.6459 / BAcc 0.5601 / AUC 0.5886 / Brier 0.2285 / Sharpe 0.820 / MDD −23.4% | 0.2+0.7 | weak |
| 分类 | full | LogisticL1 | val AUC #3 | AUC 0.60455 / Acc 0.5859 / BAcc 0.5682 | Acc 0.6304 / BAcc 0.5508 / AUC 0.5874 / Brier 0.2288 / Sharpe 0.785 / MDD −20.1% | 0.2+0.6 | weak |
| 分类 | price | KNN（探索性，rank #4） | val AUC 0.59748 | Acc 0.5938 / BAcc 0.5564 / Brier 0.2339 | Acc 0.6420 / BAcc 0.5730 / AUC 0.5696 / Brier 0.2324 / Sharpe 0.877 / MDD −19.2% | 0.5+0.3 | needs_more_data |

注：耗时列为“验证集网格筛选总耗时 + WF（22 个年度重训）耗时”。回归的 Sharpe/MDD 为以预测收益符号（>0 做多）的 long-cash 10bp 回测；分类为概率 ≥0.5 的 long-cash 回测。

### 4.2 回归：统计检验与解读

**GradientBoosting（验证集 #1）在 WF 明显恶化。** 相对 v1 WF 最优 Ridge·price，ΔRMSE=+0.00237、ΔR²=−0.126、ΔIC_Spearman=−0.065；DM 检验 stat=+1.80，p=0.072（Ridge 更优）；年区块 bootstrap（重采样 22 个测试年，2000 次）ΔRMSE 的 90% CI 为 [+0.00041,+0.00433]，候选更优概率仅 1.8%。对 v1 val 最优 HistGBDT 也无改善（ΔRMSE=+0.00082，DM p=0.227）。这说明**树模型在验证集上多出来的拟合能力没有转化为样本外排序能力**；其 IC 从验证集的 0.294 跌到 0.085。

**Huber 与 SVR（验证集 #2/#3）是唯一在 WF 上稳定优于 v1 回归基线的方向。** 相对 v1 WF 最优 Ridge·price：
- SVR·price：ΔRMSE=−0.00031、ΔR²=+0.0157、ΔICs=+0.007、ΔDA=+1.4pp、ΔSharpe=+0.070；DM p=0.304，bootstrap ΔRMSE 90% CI [−0.00082,+0.00022]，候选更优概率 82.9%；相对 v1 val 最优 HistGBDT 则显著更优（CI [−0.00335,−0.00053]，p=99.65%）。MDD 从 −21.0% 扩大到 −23.4%。
- Huber·price（α=1000, ε=1.35）：ΔRMSE=−0.00020、ΔR²=+0.0105、ΔICs=+0.007、ΔDA=+2.3pp、ΔSharpe=+0.091、MDD 持平 −20.1%；DM p=0.273，bootstrap ΔRMSE 90% CI [−0.00055,+0.00013]（包含 0），Sharpe Δ 90% CI [−0.023,+0.197]，p=90.8%。相对 v1 HistGBDT：ΔRMSE=−0.00175，CI 不含 0（p=99.35%）。
- 结论：相对 v1 验证集最优，Huber/SVR 的改善在 WF 上高度一致（p>99%）；但相对 v1 实际 WF 最优的 Ridge·price，改写幅度仅约 0.5% RMSE、1pp R²，DM 不显著。属于“小幅、方向一致”的 promising，而非确定提升。

### 4.3 分类：统计检验与解读

- **GradientBoosting·price（验证集 #1）WF 崩塌**：Acc 57.59%（−5.45pp vs v1）、BAcc 49.86%（−4.70pp）、AUC 0.5485（−0.0386）、Sharpe 0.478（−0.301）、MDD −31.0%（恶化 10.9pp）。McNemar p=0.0595；bootstrap Sharpe Δ 90% CI [−0.584,−0.014]，候选更优概率仅 3.9%。判定 negative。
- **LogisticENet·full（验证集 #2）**：Acc 64.59%（+1.56pp）、BAcc 56.01%（+1.45pp）、AUC 0.5886（+0.0015）、Brier 0.2285（略差 0.0002）、Sharpe 0.820（+0.041），但 MDD −23.4%（比 v1 −20.1% 差 3.3pp）。McNemar p=0.388；bootstrap Acc Δ 90% CI [−0.004,+0.035]，Sharpe Δ CI [−0.065,+0.139]，AUC Δ CI [−0.012,+0.014]，均包含 0。判定 weak：方向偏正但幅度在噪声内，且回撤变大。
- **LogisticL1·full（验证集 #3）**：Acc 与 v1 完全相同（63.04%），BAcc +0.53pp，AUC +0.0003，Sharpe +0.005，MDD 持平；McNemar p=1.000；bootstrap 全部 CI 包含 0。判定 weak（基本等价于 v1）。
- 其他模型验证集 AUC 均低于 v1：ExtraTrees 0.573、AdaBoost 0.589、MLP 0.548、KNN(full) 0.568、SVC 0.593；未入选 WF。
- **阈值口径（辅助，非本 track 主攻）**：分类候选在 0.5 以外的验证集阈值上不稳定（`wf_classifier_thresholds.csv`）。例如 ENet·full 在 val_bacc 阈值 0.475 下测试 Acc 65.37%、BAcc 55.55%、Sharpe 0.862、MDD −20.1%，与 v1 raw+val_bacc（Acc 66.15%、BAcc 56.41%、Sharpe 0.862、MDD −20.1%）几乎相同；L1·full 的 val_bacc 阈值 0.35 使其 exposure 升到 95.3%、MDD −39.9%。这再次说明阈值迁移由基率/暴露主导，不是新模型能单独解决的。

### 4.4 探索性发现：price·KNN（非验证集 top3，不可直接采纳）

price·KNN（k=50, distance）验证集 AUC 0.59748，排第 4，未进入按验证集 AUC 选出的 top3。为探索非参数模型，额外运行其 WF 并**明确标注为探索性、存在测试集窥视与多重比较风险**：
- @0.5：Acc 64.20%（+1.17pp）、BAcc 57.30%（+2.74pp）、Sharpe 0.877（+0.097）、MDD −19.2%（+0.9pp）优于 v1；但 AUC 0.5696（−0.0175）、Brier 0.2324（差 0.0041）更差。McNemar p=0.743；bootstrap BAcc Δ CI [−0.007,+0.065]（p=0.899）、Sharpe Δ CI [−0.082,+0.274]（p=0.842）、AUC Δ CI [−0.064,+0.025]（候选更优概率仅 24%）。
- **阈值敏感**：在验证集 bacc 阈值 0.675 下，测试 Acc 仅 41.63%、BAcc 51.13%、Sharpe 0.301、exposure 19.5%，完全失效。
- 结论：KNN 在 0.5 阈值下回测指标较好，但排序能力（AUC）更差、阈值极不稳定、且不是验证集 top3；只能作为 v2 的预注册候选，不能直接采纳。verdict = needs_more_data。

## 5. 目标缩尾与稳健损失

### 5.1 HuberRegressor（ε=1.35/1.5；alpha 由验证集选择）

| 特征集 | ε | alpha | val RMSE | val R² | val ICs | WF RMSE | WF R² | WF ICp / ICs | WF DA | sign CAGR / Sharpe / MDD | DM vs v1 Ridge (p) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| price | 1.35 | 1000 | 0.03340 | 0.0681 | 0.246 | **0.03752** | 0.0379 | 0.205 / 0.157 | 0.646 | 8.24% / 0.842 / −20.1% | 0.273 | promising |
| price | 1.50 | 1000 | 0.03340 | 0.0679 | 0.245 | 0.03753 | 0.0372 | 0.204 / 0.156 | 0.646 | 8.24% / 0.842 / −20.1% | 0.240 | promising |
| full | 1.35 | 10000 | 0.03378 | 0.0464 | 0.205 | **0.03736** | **0.0462** | 0.216 / **0.181** | **0.658** | **8.62% / 0.885** / −21.0% | 0.051 | promising |
| full | 1.50 | 10000 | 0.03380 | 0.0455 | 0.205 | 0.03741 | 0.0434 | 0.211 / 0.175 | 0.650 | 8.49% / 0.873 / −21.0% | 0.047 | promising |

对照：v1 Ridge·price WF RMSE 0.03772、R² 0.0274、ICs 0.150、DA 0.623、Sharpe 0.750；v1 Ridge·full WF RMSE 0.03852、R² −0.0139、ICs 0.157、DA 0.611、Sharpe 0.813、MDD −19.2%。ε=1.35 与 1.5 几乎无差异（WF RMSE 差 ≤0.00005，Sharpe 差 ≤0.012），说明结果对 ε 不敏感；alpha 最优在网格内部（price 1000、full 10000，上限 30000），不是边界假象。

full·Huber（α=10000, ε=1.35）是本次 WF 回归指标最好的配置：RMSE 0.03736、R² 0.0462、ICp 0.216、ICs 0.181、DA 0.658，均高于所有 v1 回归配置与所有扩展回归候选；符号策略 CAGR 8.62%、Sharpe 0.885、MDD −21.0%。作为背景，v1 的 9 个回归配置符号策略 Sharpe 最高为 price_val·HistGBDT 0.8835、price·RF 0.837、full·Ridge 0.813、price·Ridge 0.750，因此 full·Huber 的 0.885 与 v1 最佳基本持平，其边际收益主要体现在 RMSE/R²/IC/DA，而非回测 Sharpe 的跃升；MDD −21.0% 也深于 v1 full·Ridge 与 price_val·HistGBDT 的 −19.2%。对 v1 Ridge·full DM p=0.051（临界显著）；bootstrap ΔRMSE 90% CI [−0.00236,+0.00001]，候选更优概率 95.0%；对 v1 WF RMSE 最优 Ridge·price，ΔRMSE=−0.00037（90% CI [−0.00089,+0.00013]，p=88.4%），但符号 Sharpe Δ=+0.135（90% CI [+0.043,+0.235]，p=98.7%）。

**重要限定**：full·Huber 在全部 18 个回归候选中按验证集 RMSE 排第 10（0.03378；full 内第 3，落后于 GB·full 0.03363 与 SVR·full 0.03372），未进入整体 top3；它之所以仍被 WF 测试，是因为任务预先指定的稳健损失对照包含 full × ε（不是按验证集 top3 选出）。若严格按“整体验证集 top3”规则，应选 price·Huber（同样 promising，但幅度更小）。full·Huber 的测试优势未在整体验证集排名中体现，进入 v2 前应在更长的历史滚动窗口（如 1980–2002 walk-forward）上重新确认 alpha/ε 与特征集。

### 5.2 训练目标缩尾（Ridge / HistGBDT × price / full）

| 模型 | 特征集 | 变体 | val RMSE | val ICs | WF RMSE | WF R² | WF ICs | WF DA | sign Sharpe | MDD | DM vs none (p) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Ridge | price | none | 0.03353 | 0.2385 | 0.03772 | 0.0274 | 0.1500 | 0.6226 | 0.750 | −21.0% | — | reference |
| Ridge | price | 1%/99% | 0.03359 | 0.2230 | 0.03774 | 0.0267 | 0.1298 | 0.6381 | 0.787 | −21.0% | 0.935 | negative |
| Ridge | price | ±2.5σ | 0.03354 | 0.2342 | **0.03757** | 0.0353 | 0.1456 | 0.6537 | **0.882** | −21.0% | 0.343 | weak |
| Ridge | full | none | 0.03453 | 0.2074 | 0.03852 | −0.0139 | 0.1569 | 0.6109 | 0.813 | −19.2% | — | reference |
| Ridge | full | 1%/99% | 0.03436 | 0.2097 | 0.03801 | 0.0129 | 0.1409 | 0.6265 | 0.761 | −19.2% | 0.071 | weak |
| Ridge | full | ±2.5σ | **0.03420** | 0.2160 | **0.03782** | **0.0227** | 0.1515 | 0.6265 | 0.783 | −19.2% | **0.029** | weak |
| HistGBDT | price | none | 0.03300 | 0.2899 | 0.03927 | −0.0542 | 0.1084 | 0.5992 | 0.566 | −28.5% | — | reference |
| HistGBDT | price | 1%/99% | 0.03349 | 0.2758 | 0.03884 | −0.0310 | 0.0763 | 0.6109 | 0.570 | −28.0% | 0.427 | weak |
| HistGBDT | price | ±2.5σ | 0.03342 | 0.2867 | 0.03885 | −0.0315 | **0.0671** | 0.5953 | 0.602 | −29.1% | 0.524 | weak |
| HistGBDT | full | none | 0.03408 | 0.2099 | 0.03784 | 0.0217 | 0.1259 | 0.6187 | 0.721 | −19.2% | — | reference |
| HistGBDT | full | 1%/99% | 0.03423 | 0.1799 | 0.03773 | 0.0272 | 0.1212 | 0.6187 | 0.746 | −19.2% | 0.687 | weak |
| HistGBDT | full | ±2.5σ | 0.03412 | 0.1931 | 0.03755 | 0.0362 | 0.1343 | 0.6187 | 0.732 | −19.2% | 0.541 | weak |

解读（详见 `robust_loss_results.csv`、`dm_tests.csv`、`bootstrap_ci.csv`、`winsor_fold_audit.csv`）：
- **Ridge·full + ±2.5σ 是最一致的缩尾收益**：验证集 RMSE 0.03453→0.03420、WF RMSE 0.03852→0.03782、R² −0.0139→+0.0227、DA 0.611→0.626；DM p=0.0285，bootstrap RMSE 90% CI [−0.00144,−0.00007]（候选更优概率 97.1%）。但 ICs 略降（0.157→0.151），符号 Sharpe 反而由 0.813 降到 0.783（CI 含 0），说明改善主要来自降低极端月对平方损失的支配，而非排序能力提升；且仍弱于 price 系模型与 Huber。
- **Ridge·price + ±2.5σ 的 RMSE 改善不显著**（ΔRMSE=−0.00015，DM p=0.343），但符号策略 CAGR 6.97%→8.54%、Sharpe 0.750→0.882、暴露 72.8%→77.4%、换仓 89→73；bootstrap Sharpe Δ 90% CI [+0.050,+0.219]（候选更优概率 99.6%），MDD 不变 −21.0%。IC/排序略降（ICs 0.150→0.146），RMSE 改善 CI 含 0，回测提升可能由少数月份驱动，且未做多重比较校正，只能算弱信号。1%/99% 变体在该配置上无效（RMSE 略差、ICs −0.020）。
- **HistGBDT 上缩尾不推荐**：price 上验证集 RMSE 变差（0.03300→0.03342/0.03349），ICs 由 0.108 跌至 0.067/0.076（DM p>0.4）；虽然 WF RMSE 略降（−0.0004），但排序能力明显受损。full 上 ±2.5σ 使 WF RMSE 略降 0.00028、R² +0.014、ICs +0.008，但验证集略变差、DM p=0.54，证据弱。
- 缩尾规则对分位/σ 定义敏感（1%/99% 与 ±2.5σ 在 Ridge·price 上结论相反），阈值为逐折训练标签计算（验证折裁剪 24/1197；WF 各年 24–41/1453–1704，约 2.0–2.4%）。**总 verdict：weak/mixed**；仅 Ridge·full ±2.5σ 与 Ridge·price ±2.5σ 符号策略值得作为 v2 预注册对照，不应作为主卖点。

## 6. 概率校准（v1 full·Logistic，C=0.1；校准器只用验证集标签）

### 6.1 测试集结果（257 月；阈值 0.5 与验证集选阈值）

| 版本 | 校准拟合数据 | val Brier / AUC | 测试 Brier | 测试 AUC | @0.5 Acc / BAcc / PredUp | @0.5 Sharpe / MDD | 验证集 bacc 阈值 → 测试 Acc / BAcc / Sharpe / MDD |
|---|---|---|---|---|---|---|---|
| raw | 无 | 0.2374 / 0.6105 | 0.2283 | 0.5871 | 0.6304 / 0.5455 / 0.7899 | 0.779 / −20.1% | 0.475 → 0.6615 / 0.5641 / 0.862 / −20.1% |
| **platt_val** | val 静态 | 0.2262 / 0.6105 | **0.2204** | 0.5871 | 0.6654 / 0.5274 / **0.9572** | 0.661 / −39.9% | 0.500 → 0.6654 / 0.5274 / 0.661 / −39.9% |
| iso_val | val 静态 | 0.2159 / 0.6458* | 0.2225 | 0.5861 | 0.6654 / 0.5301 / 0.9494 | 0.712 / −39.9% | 0.625 → 0.5759 / 0.5567 / 0.665 / −19.2% |
| platt_wfval | 验证期 WF | 0.2285 / 0.6012 | 0.2210 | 0.5871 | 0.6654 / 0.5353 / 0.9339 | 0.707 / −40.1% | 0.575 → 0.6420 / 0.5492 / 0.792 / −20.1% |
| iso_wfval | 验证期 WF | 0.2195 / 0.6312 | 0.2228 | 0.5748 | 0.6654 / 0.5301 / 0.9494 | 0.712 / −39.9% | 0.525 → 0.6420 / 0.5492 / 0.792 / −20.1% |

\* iso_val 的验证集 AUC 0.6458 是 **isotonic 阶梯函数造成并列（ties）的伪提升**：单调变换不可能超过原 AUC；测试集 AUC 0.5861 ≤ raw 0.5871，验证集上的“提升”未迁移。测试集 `val_acc` 阈值口径同理更差（例如 raw 阈值 0.35 → Sharpe 0.717、MDD −39.9%；platt_val 阈值 0.50 → Sharpe 0.661、MDD −39.9%），详见 `calibration_by_rule.csv`。

### 6.2 校准诊断与可靠性

- **Platt 校准的 Brier 改善可迁移**：测试 Brier 0.2283→0.2204（−0.0079，−3.5%）；bootstrap 90% CI [−0.0177,+0.0023]，p_better=0.897。验证期 WF 拟合的 Platt 略稳：Brier 0.2210，Δ=−0.0073，90% CI [−0.0141,−0.0003]，p_better=0.959（显著）。
- **校准参数几乎与测试集事后诊断一致**：原始测试概率的 logistic 校准斜率为 0.699、截距 0.448；在验证集上拟合的 Platt 斜率为 0.728、截距 0.452。经 Platt 校准后，测试斜率 0.961、截距 0.014，平均预测概率 0.6562 vs 实际上涨率 0.6537（原始为 0.5699）。这说明**概率层校准是真实、可迁移的**；Brier 可靠性分箱也显示 platt_val 在 0.6–0.8 区间预测与观测高度吻合（`calibration_reliability.csv`）。
- **Isotonic 在 256 个验证点上过拟合**：val Brier 0.2159 最低，但测试斜率仅 0.056、截距 0.580，输出几乎压成阶梯常数；测试 Brier 0.2225 仍略好于 raw，但 Brier 之外的排序/决策无益，且验证集 AUC 出现 ties 伪提升。不建议在 256 月验证集上使用 isotonic。
- **校准不改变排序**：Platt 是严格单调变换，测试 AUC 恒为 0.5871；它只改变概率水平与 0.5 阈值对应的决策边界。

### 6.3 决策与回测含义

- 在 0.5 阈值下，platt_val 把几乎所有月份判为上涨（PredUp 95.72%），Acc 升至 66.54%（接近“永远看涨”65.37%），但 BAcc 降至 52.74%（raw 54.55%），Sharpe 0.661（raw 0.779），MDD −39.9%（raw −20.1%）；McNemar 相对 raw p=0.222；bootstrap Sharpe Δ 90% CI [−0.393,+0.136]，p_better=0.243。
- 验证集选 bacc 阈值后，platt_val 选到 0.50（等价于把决策边界下移），测试 PredUp 95.72%、Sharpe 0.661；iso_val 选 0.625 → Acc 57.59%、Sharpe 0.665，McNemar 相对 raw+val_bacc p=0.0092（显著更差）；platt_wfval 选 0.575 → Acc 64.20%、BAcc 54.92%、Sharpe 0.792，优于 raw@0.5 但弱于 raw+val_bacc（Sharpe 0.862）。
- 原因：验证集上涨率 62.1%、测试 65.4%，且 raw WF 概率本身偏高（均值 0.57）；Platt 把概率压向基率后，0.5 阈值对应的是“几乎总做多”。**校准修正了概率水平，但没有提供更好的阈值/暴露规则**；这部分属于主线程阈值/集成工作，本 track 不重复。结论：**Platt 可作为概率输出层用于 Brier/可靠性改进；若用于交易决策，需要配合基于暴露/分位的阈值规则（且应只在验证期滚动选择），不能直接用 0.5 或当前 val_bacc。**

## 7. 结论：哪些值得进入 v2，哪些不值得

### 值得进入 v2（按优先级）
1. **Huber 稳健回归（回归模型池）——promising，优先验证**：price·Huber（alpha=1000, ε=1.35）与 full·Huber（alpha=10000, ε=1.35）在验证集与 WF 上均优于同特征集 v1 Ridge；full·Huber 是本次 WF 回归指标最佳（RMSE 0.03736、R² 0.046、ICs 0.181、DA 0.658、sign Sharpe 0.885，与 v1 price_val·HistGBDT 的 0.8835 基本持平，高于 v1 price·Ridge 的 0.750）。但相对 v1 WF RMSE 最优 Ridge·price 的 RMSE 增益仅 0.5%、DM 不显著；full·Huber 在整体验证集排名第 10/18（full 内第 3），并非按 top3 选出，而是预注册稳健损失对照。进入 v2 前需：在 1980–2002 滚动验证上重新选择 alpha/ε/特征集，报告成本敏感性，并明确它用于回归预测还是符号策略。
2. **Platt 校准作为概率层——promising（仅 Brier/可靠性）**：Brier 0.2283→0.2204，验证集拟合斜率/截距（0.728/0.452）与测试集事后诊断（0.699/0.448）接近；但 AUC 不变、0.5/val_bacc 决策与回测恶化。进入 v2 仅建议作为概率输出与可靠性展示，不进入交易信号主链，除非与暴露控制阈值联合验证。
3. **Ridge·full + ±2.5σ 目标缩尾——weak/promising（仅线性 full 模型稳健性）**：验证集与 WF RMSE/R² 均改善（DM p=0.029），但 IC 略降、符号 Sharpe 未升；作为低风险对照可进入 v2 消融，不作为主改进。
4. **Ridge·price + ±2.5σ 的符号策略——weak**：Sharpe 0.750→0.882（bootstrap 90% CI 不含 0），但 RMSE/IC 未显著改善，回测收益可能由少数月份驱动；建议只在 v2 预注册复现，不作为已验证结论。
5. **price·KNN——needs_more_data**：0.5 阈值下 BAcc/Sharpe 较好，但 AUC 更低、val_bacc 阈值下崩塌、且非验证集 top3（探索性、有测试集窥视风险）；只能作为 v2 预注册候选。

### 不建议进入 v2
- **GradientBoosting（回归/分类）、ExtraTrees、AdaBoost、MLP、SVC、full·KNN**：验证集未超过线性基线，或（GBC/GBR）验证集最优但 WF 明显恶化；树模型在弱信号+强共线性数据上不稳定。
- **Logistic L1 / ElasticNet 作为主分类器替代**：ENet·full 仅小幅提升 Acc/BAcc/Sharpe，AUC +0.0015，MDD 变差 3.3pp，统计不显著；L1 与 v1 基本等价。
- **Isotonic 校准（256 验证点）**：过拟合、斜率 0.056；验证集 AUC 的 0.6458 是 ties 伪提升。
- **HistGBDT 目标缩尾**：验证集变差、price 上 IC 从 0.108 跌至 0.067–0.076；1%/99% 在 Ridge·price 上无效甚至略差。

## 8. 风险与局限

1. **单一测试路径与统计功效**：257 个月、22 个年度重训块；年区块 bootstrap 90% CI 通常较宽，除 GBC 恶化、Ridge·full 缩尾 RMSE、部分符号 Sharpe 外，多数差异 CI 包含 0。小幅度提升（RMSE <1%、Acc 1–2pp）很容易是噪声。
2. **多重比较**：本 track 评估了 456 个验证集网格配置、16 个稳健损失配置和 5 个校准版本；验证集选择本身有选择偏差，测试集仅一次报告降低了但不能消除假阳性风险。KNN 的探索性结果尤其需要视为假设而非证据。
3. **验证集与测试集基率/制度差异**：train 55.1% / val 62.1% / test 65.4% 上涨；验证集最优≠测试最优（GBR/GBC）；校准与阈值对基率敏感。
4. **Huber full 的验证集排名与测试表现不一致**：full·Huber 在 full 内 val 第 3、整体 val 第 10/18；测试最佳可能部分是 luck；其 α=10000 是强收缩，需在更长历史窗口检验稳定性。
5. **剪尾阈值随扩张窗口变化**：1%/99% 与 ±2.5σ 在验证折/WF 各年裁剪 2.0–2.4%，但两规则对左右尾不对称；结果对规则定义敏感。
6. **校准器与决策阈值耦合**：Platt 在 0.5 下暴露 95.7%，本质是基率/阈值迁移问题；本 track 未重复主线程阈值扫描与集成，故不声称“校准+最优阈值”无潜力，只报告单独校准的结论。
7. **未覆盖**：换仓成本敏感性（仅 10bp）、概率集成、MA(1) 特征、价格扩展段（2023-10 后）—均由主线程/其他 track 负责。

## 9. 复现与文件

- 运行：项目根目录 `python experiments/e_models/run.py`（种子 42；Python 3.13.3 / scikit-learn 1.9.0 / numpy 2.5.0 / pandas 2.2.3；总耗时 **298.1 秒**，验证筛选约 165 秒）。
- 主结果文件（均在 `experiments/e_models/results/`）：
  - `model_pool_summary.csv`：统一模型池表（34 个验证候选 + 参考/探索性，含 val、WF、耗时、verdict）；`val_best_by_model.csv`、`val_grid_results.csv`（456 个网格组合）。
  - `wf_predictions_selected.csv`：参考/top3/探索性 WF 预测；`wf_classifier_thresholds.csv`：0.5 / val_bacc / val_acc 阈值口径。
  - `robust_loss_results.csv`、`robust_wf_predictions.csv`、`winsor_fold_audit.csv`、`huber_alpha_val_curve.csv`。
  - `calibration_results.csv`、`calibration_by_rule.csv`、`calibration_predictions.csv`、`calibration_diagnostics.csv`、`calibration_reliability.csv`。
  - `dm_tests.csv`、`mcnemar_tests.csv`、`bootstrap_ci.csv`、`run_summary.json`。
- 本文件：`experiments/e_models/RESULTS.md`；脚本：`experiments/e_models/run.py`。
- 严格未修改 `src/`、`outputs/`、`versions/`、根目录交付物或原始 CSV；所有写入均在 `experiments/e_models/` 下。
