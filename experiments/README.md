# experiments/ — v1 → v2 改进机会实验沙盒

> 基线快照：`../versions/v1_2026-12-22_baseline/`（只读；含 SHA256 清单与 zip）。
> 所有实验只写本目录；主交付物、`src/`、`outputs/`、原始 CSV 未改动。

## 先看这两个文件

1. [`改进机会评估报告.md`](./改进机会评估报告.md) — 结论先行、P0/P1/P2 机会、负面清单、v2 建议与验证协议。
2. [`improvement_matrix.csv`](./improvement_matrix.csv) — 23 条机会的机器可读矩阵（指标、验证/测试证据、风险、工作量、优先级、证据文件）。

## 五个 track

| 目录 / 文件 | 内容 | 详细报告 |
|---|---|---|
| `run_core.py`、`run_full3_check.py`、`run_selection_rules.py`、`run_hyper.py` | 阈值迁移、概率集成、基率调整、选择准则、C/α 网格 | 本目录 `改进机会评估报告.md` |
| `run_ma.py`、`common.ma1_walkforward_forecast` | 月均价 MA(1) 时间聚合结构（因果预测/创新特征） | 同上 |
| `c_windows/` | 滚动窗口/起始年/样本权重/重训频率（68 方案，3338 次拟合） | [`c_windows/RESULTS.md`](./c_windows/RESULTS.md) |
| `d_features/` | 32 个新特征、10 个特征集（精简/扩展/宏观/技术） | [`d_features/RESULTS.md`](./d_features/RESULTS.md) |
| `e_models/` | 扩展模型池、Huber/目标缩尾、Platt/isotonic 校准 | [`e_models/RESULTS.md`](./e_models/RESULTS.md) |
| `f_backtest/` | 分档/ramp 仓位、趋势/波动叠加、子区间、口径变体、bootstrap | [`f_backtest/RESULTS.md`](./f_backtest/RESULTS.md) |
| `run_horizon.py`、`run_combo.py` | 3/6 月期限；price_macro+Huber、full3+分档组合 | 本目录报告 |

## 复现

```bash
cd "d:/Assignment/2026.9/test01/数据"
python experiments/run_core.py
python experiments/run_full3_check.py
python experiments/run_selection_rules.py
python experiments/run_hyper.py
python experiments/run_ma.py
python experiments/run_horizon.py
python experiments/run_combo.py
python experiments/c_windows/run.py      # ~5.3 min
python experiments/d_features/run.py     # ~3.5 min
python experiments/e_models/run.py       # ~5.0 min
python experiments/f_backtest/run.py     # ~34 s
```

环境与 v1 相同（Python 3.13.3、scikit-learn 1.9.0 等，见 `../requirements.txt`）；随机种子 42。部分实验依赖 `experiments/common.py` 与 `src/` 只读接口；`d_features` 还需其本地 `features.py`（脚本内已加 sys.path）。

## 三条纪律

- **只用验证集/历史滚动窗选规则**；测试集只报告。
- **测试期已被 v1 看过一次**，所有测试结果均为探索性证据；v2 必须嵌套/滚动验证重新确认。
- **不采纳“测试期最优”**：如 `full_macro·RF`、full3+MA@0.45、37 月 static 扩展段，均只作探索项。
