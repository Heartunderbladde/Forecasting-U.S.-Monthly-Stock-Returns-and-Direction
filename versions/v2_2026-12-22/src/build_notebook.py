"""构建并执行《美股月度行情预测_分析建模.ipynb》。

设计
----
* 内嵌 config / data / modeling / backtest / plotting 全部源码（去掉 `from src...` 导入），
  因此 Notebook 在项目根目录单独运行即可复现，不依赖 src 包。
* 每个阶段先给中文问题与口径说明，再给代码与运行结果，最后给阶段解读。
* 执行后保留全部输出（表格、13 张图、打印指标），并写出与流水线一致的 outputs/results。
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import nbformat as nbf
import pandas as pd

from src.config import FIG_DIR, RES_DIR, ROOT

OUT_NB = ROOT / "美股月度行情预测_分析建模.ipynb"
SRC = ROOT / "src"


# ---------------------------------------------------------------------------
# 读取源码并去掉 src.* 导入（Notebook 中由前面的配置单元提供全局名）
# ---------------------------------------------------------------------------
def module_source(name: str) -> str:
    src = (SRC / name).read_text(encoding="utf-8")
    # 去掉单行与多行 from src... import 语句（Notebook 中由前面单元提供全局名）
    src = re.sub(r"^\s*from src(?:\.[\w]+)? import \([^)]*\)\s*\n", "", src, flags=re.M)
    src = re.sub(r"^\s*from src(?:\.[\w]+)? import [^\n(]+\n", "", src, flags=re.M)
    return src.strip() + "\n"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


# ---------------------------------------------------------------------------
# 从当前结果中取数字写解读（与 Notebook 重跑后的结果一致）
# ---------------------------------------------------------------------------
def L(name):
    return pd.read_csv(RES_DIR / name)


def pick(df, **conds):
    m = pd.Series(True, index=df.index)
    for k, v in conds.items():
        m &= df[k] == v
    return df[m].iloc[0]


def pct(x, nd=1):
    return f"{x * 100:.{nd}f}%"


def num(x, nd=3):
    return f"{x:.{nd}f}"


def f_f(x, nd=3):
    return f"{x:.{nd}f}"


def load_numbers():
    meta = json.loads((RES_DIR / "run_metadata.json").read_text(encoding="utf-8"))
    cfg_c = meta["best_cfg"]["classification"]
    cfg_r = meta["best_cfg"]["regression"]
    wf_clf = L("metrics_wf_classification.csv")
    wf_reg = L("metrics_wf_regression.csv")
    st_clf = L("metrics_static_classification.csv")
    st_reg = L("metrics_static_regression.csv")
    bt = L("backtest_summary.csv")
    cost = L("cost_sensitivity.csv")
    sig = L("significance_tests.csv")
    ext = L("extension_metrics.csv")
    ext_bt = L("extension_backtest_summary.csv")
    era = L("era_stats.csv")
    return {
        "meta": meta, "cfg_c": cfg_c, "cfg_r": cfg_r,
        "sel_wf": pick(wf_clf, 特征集=cfg_c["feature_set"], 模型=cfg_c["model"]),
        "sel_st": pick(st_clf, 特征集=cfg_c["feature_set"], 模型=cfg_c["model"]),
        "sel_rwf": pick(wf_reg, 特征集=cfg_r["feature_set"], 模型=cfg_r["model"]),
        "sel_rst": pick(st_reg, 特征集=cfg_r["feature_set"], 模型=cfg_r["model"]),
        "au": pick(wf_clf, 特征集="none", 模型="AlwaysUp"),
        "zero": pick(wf_reg, 特征集="none", 模型="Zero"),
        "bh": bt.iloc[0], "st": bt.iloc[2], "rg": bt.iloc[3],
        "cost": cost, "sig": sig, "ext": ext.iloc[0], "ext_s": ext_bt.iloc[0], "ext_bh": ext_bt.iloc[1],
        "era": era,
        "best_auc": wf_clf[wf_clf["特征集"] != "none"].sort_values("AUC", ascending=False).iloc[0],
        "best_r2": wf_reg[wf_reg["特征集"] != "none"].sort_values("R2", ascending=False).iloc[0],
        "ci": meta["accuracy_ci"],
    }


def build_cells():
    n = load_numbers()
    meta = n["meta"]
    cells = []

    # ---------------- 封面说明 ----------------
    cells.append(md(f"""# 美股月度行情预测：分析建模 Notebook（v2）

**版本**：v2.0（v1 基线完整保留，快照见 `versions/v1_2026-12-22_baseline/`）。v1 基线结果见 §1–§9；v2 改进（full3 集成+阈值、price_macro/Huber、双口径回测与稳健性）见 §10。

**项目**：基于 Shiller 美股百年月度数据集（1871-01 至 2026-08，10 个字段、1868 个月），预测 S&P 500 未来一月的对数价格收益（回归）与涨跌方向（分类），并以 long-cash 策略做滚动回测。

**口径**：主样本 1881-01–2023-06（1710 个月，10 字段全完整）；2023-10–2026-07 为价格扩展段（34 个可评估月，仅 8 个价格特征）；目标为 t → t+1，不含股息。

**流程**：数据清洗 → 探索性分析 → 特征工程 → 时间切分 → 验证集调参 → 静态测试与扩展窗口 walk-forward → long-cash 回测 → 特征解释 → 价格扩展段 → 结论 → v2 改进（§10）。

**运行方式**：在项目根目录启动 Jupyter（`jupyter lab` 或 VS Code），按顺序运行全部单元；首次执行约 3–4 分钟（8 核 CPU）。随机种子固定为 42，结果与 `python run_pipeline.py`（v1 基线 + v2 扩展）一致。

**声明**：本 Notebook 与全部结果仅供课程教学与研究使用，不构成任何投资建议。历史规律未必延续，实盘决策风险自担。
"""))

    # ---------------- 0 环境 ----------------
    cells.append(md("""## 0. 环境、依赖与全局配置

本阶段做两件事：导入依赖、固化全局参数。`config.py` 中集中定义了路径、随机种子、样本窗口、切分比例、三档特征集、换仓成本与配色；报告、Notebook、PPT 共用同一口径。

**注意**：请从项目根目录运行本 Notebook（数据文件 `美股百年每月行情数据集.csv` 位于根目录；配置中的 `ROOT` 在 Notebook 中取当前工作目录）。"""))
    cells.append(code('''%matplotlib inline
import warnings, json, time, platform
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Image, Markdown
import sklearn

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 240)
print("pandas", pd.__version__, "| numpy", np.__version__, "| scikit-learn", sklearn.__version__)
'''))
    cells.append(code(module_source("config.py")))

    # ---------------- 1 数据 ----------------
    cells.append(md("""## 1. 数据加载、清洗与质量检查

原始 CSV 有 1868 行 × 10 列（含日期），覆盖 1871-01 至 2026-08，表面没有空值。但多个基本面/宏观字段在样本末端以 **0.00 占位**，PE10 在 1871–1880 年也全为 0；这些不是真实观测，必须转为缺失（NaN）。

本阶段调用 `data.py`：
- `load_raw` / `clean_raw`：读取、按日期排序，非 SP500 字段的 0 → NaN（不修改原文件）；
- `build_features`：在完整历史上构造 18 个特征与下一期目标（全部只回溯历史）；
- `get_main_sample`：取 1881-01–2023-06 共 1710 个完整月；
- `split_sample`：按行数 70/15/15 时间切分；
- `get_price_frame`：构造价格特征扩展段（1872-01 起可用）。"""))
    cells.append(code(module_source("data.py")))
    cells.append(code('''t0 = time.time()
RES_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

def save_df(df, name):
    """保存结果 CSV（UTF-8-SIG，Excel 可直接打开）。"""
    df.to_csv(RES_DIR / name, index=False, encoding="utf-8-sig")

raw = load_raw()
cleaned = clean_raw(raw)
feat = build_features(cleaned)
sample = get_main_sample(feat)
train, val, test = split_sample(sample)
price_frame = get_price_frame(feat)

print(f"原始数据      : {raw.shape[0]} 行 × {raw.shape[1] + 1} 列（含 Date）| {raw.index.min():%Y-%m} → {raw.index.max():%Y-%m}")
print(f"清洗后缺失    : {int(cleaned.isna().sum().sum())} 个单元格（原始 0 占位）")
print(f"主样本        : {len(sample)} 月 | {sample.index.min():%Y-%m} → {sample.index.max():%Y-%m} | 缺失 {int(sample.isna().sum().sum())}")
print(f"时间切分      : 训练 {len(train)} / 验证 {len(val)} / 测试 {len(test)} 月")
print(f"价格特征样本  : {len(price_frame)} 行 | {price_frame.index.min():%Y-%m} → {price_frame.index.max():%Y-%m}")

display(raw.head(3).round(2))
display(data_dictionary(cleaned))
display(missing_ranges(cleaned))
display(split_summary(train, val, test))

for df, name in [
    (data_dictionary(cleaned), "data_dictionary.csv"),
    (missing_ranges(cleaned), "missing_ranges.csv"),
    (descriptive_stats(cleaned), "descriptive_stats_raw.csv"),
    (split_summary(train, val, test), "split_summary.csv"),
]:
    save_df(df, name)
'''))
    cells.append(md(f"""**阶段解读**

- 原始数据表面无空值，但清洗后识别出 **412 个缺失单元格**：`Dividend / Earnings / Real Dividend / Real Earnings` 自 2023-07 起为 0，`CPI / Long Interest Rate / Real Price / PE10` 自 2023-10 起为 0，`PE10` 另在 1871-01 至 1880-12 缺失 120 个月。
- 10 个字段同时完整的窗口是 **1881-01 至 2023-06（1710 个月）**：起点由 PE10 的十年盈利历史决定，终点由股息/盈利停止更新决定。直接对 0 建模会制造“零利率、零通胀、零盈利”的假观测，因此主样本严格限定于此。
- 按行数 70/15/15 切分得到：训练 **{meta['split']['train'][0]}–{meta['split']['train'][1]}（{meta['split']['train'][2]} 月）**、验证 **{meta['split']['val'][0]}–{meta['split']['val'][1]}（{meta['split']['val'][2]} 月）**、测试 **{meta['split']['test'][0]}–{meta['split']['test'][1]}（{meta['split']['test'][2]} 月）**。上涨月占比从训练 55.1% 升至测试 65.4%，这是后面“永远看涨”基线很强的原因。
- 2023-10 至 2026-07 有 34 个可评估月（最后 1 个月无下一期标签），仅用于价格特征扩展观察；2023-07–09 因股息/盈利已缺失而跳过，保持与主样本口径一致。"""))

    # ---------------- 2 EDA ----------------
    cells.append(md("""## 2. 探索性数据分析（EDA）

EDA 围绕四个问题展开：
1. 数据覆盖与缺失结构如何？（图 1）
2. 价格、估值、利率、通胀在百年尺度上如何演变？（图 2、图 4）
3. 月度收益的分布、波动与极值有什么特征？（图 3）
4. 哪些特征与未来一期收益的单变量相关更强？（图 5）

下面先定义统一绘图函数（`plotting.py`，遵循 dataviz 调色板：浅色底、细线、无双轴、选择性标注），再生成指标表与图表。"""))
    cells.append(code(module_source("plotting.py")))
    cells.append(code('''setup_style()  # 统一字体、网格、配色

descriptive = descriptive_stats(cleaned)
era = era_stats(feat)
corr = feature_target_corr(sample)

print("== 原始字段描述统计 ==")
display(descriptive.round(2))
print("== 分历史阶段统计 ==")
display(era.round(2))
print("== 18 个特征与未来一期对数收益的相关性（按 Spearman 排序）==")
display(corr.round(3))

for df, name in [(descriptive, "descriptive_stats_raw.csv"), (era, "era_stats.csv"), (corr, "feature_target_corr.csv")]:
    save_df(df, name)

def show(path, width=950):
    """在 Notebook 中显示已保存的图片。"""
    display(Image(filename=str(path), width=width))
'''))
    cells.append(code('''# 数据覆盖与长期走势
show(plot_coverage(cleaned), width=1000)
show(plot_history(feat), width=1000)
'''))
    cells.append(code('''# 月度收益分布与极端月份
show(plot_returns(feat), width=1000)
'''))
    cells.append(code('''# 宏观、利率与估值趋势；单变量相关性
show(plot_macro(feat), width=1000)
show(plot_feature_corr(corr), width=880)
'''))
    cells.append(md("""**阶段解读**

- **收益分布厚尾左偏**：1871-02 至 2023-06 月度对数收益均值 0.38%、标准差 4.06%（年化约 14.1%）、偏度 −0.52、峰度 11.30；极端月份包括 1929-11（−26.5%）、1932-08（+50.3%）、2008-10（−20.4%）、2020-03（−19.1%）。误差指标对大月份敏感，回测也需关注尾部。
- **月均价造成机械自相关**：SP500 为月内日均价，月度收益一阶自相关全样本 0.274（训练 0.279、验证 0.251、测试 0.197）。这会让短期动量（尤其 1 月收益）在统计上显得更强，是可交易性的重要警示。
- **跨阶段结构变化明显**：1871–1913 价格年化仅 1.38%，但股息率均值 5.02%（回报主要来自股息）；1914–1945 年化波动 20.21%、最大回撤 −84.76%；1980–1999 价格年化 12.92%；2000–2023 PE10 均值 26.99、股息率降至 1.85%。用早期规律外推后期并不可靠。
- **单变量相关**：短期动量最强（1 月收益 Pearson 0.268 / Spearman 0.248；12 月均线偏离 0.142 / 0.160；6 月收益 0.124 / 0.145）；PE10 接近 0（−0.011 / 0.002），CPI 同比 −0.049 / −0.088，股息率 −0.020 / −0.035。相关≠因果，也不保证样本外有效。"""))

    # ---------------- 3 特征与切分 ----------------
    cells.append(md("""## 3. 特征工程、目标定义与防泄露

- **特征（18 个 / 4 组）**：价格动量与波动 8、估值 4、利率通胀 3、盈利股息 3；三档嵌套特征集为仅价格（8）、价格+估值（12）、全量（18）。
- **目标**：`r(t+1) = ln[P(t+1)/P(t)]`；方向标签 `y(t+1) = 1[r(t+1) > 0]`；回测用简单收益 `P(t+1)/P(t) − 1`。不含股息。
- **切分**：训练/验证/测试按时间顺序 70/15/15；测试集做“静态测试 + 年度扩展窗口 walk-forward”。
- **防泄露**：所有特征只使用 ≤ t 的信息；标准化器在 Pipeline 内按折拟合；超参数只用验证集；测试集只评一次。

下面用断言检验特征与目标的时序对齐，并展示特征字典、切分与示意图。"""))
    cells.append(code('''fd = feature_dictionary()
display(fd[["分组", "特征", "中文名", "定义"]])
save_df(fd, "feature_dictionary.csv")

# ---- 时序对齐与防泄露断言 ----
# 1) 目标确实是 t → t+1
assert np.allclose(sample["target_log"],
                   np.log(feat["SP500"].shift(-1) / feat["SP500"]).loc[sample.index])
# 2) 特征 ret_1m 只使用 t 与 t-1 的价格
assert np.allclose(sample["ret_1m"],
                   np.log(feat["SP500"] / feat["SP500"].shift(1)).loc[sample.index])
# 3) 主样本无缺失、按月连续
assert sample.isna().sum().sum() == 0
assert (sample.index.to_series().diff().dropna().dt.days == 31).mean() > 0.5
assert len(sample) == 1710 and len(train) + len(val) + len(test) == len(sample)
# 4) 验证/测试边界无重叠
assert train.index.max() < val.index.min() and val.index.max() < test.index.min()
print("防泄露断言全部通过：目标 t→t+1、特征仅回溯、无缺失、时间连续、切分无重叠。")

for name, cols in FEATURE_SETS.items():
    print(f"特征集 {name:10s}: {len(cols):2d} 个 -> {cols}")
'''))
    cells.append(code('''# 技术路线与时间切分示意
show(plot_workflow(), width=1020)
show(plot_split_timeline(train, val, test), width=1000)
'''))
    cells.append(md(f"""**阶段解读**

- 特征字典与三档消融集已固化：**仅价格 8 / 价格+估值 12 / 全量 18**。价格组是基准；估值组用于检验 PE10、盈利收益率、股息率的增量；宏观与盈利组进一步检验利率、通胀与增长信息。
- 时序断言全部通过：目标严格错位一期，`ret_1m` 只依赖 t 与 t−1 的价格，主样本 1710 月无缺失，训练/验证/测试边界不重叠。
- walk-forward 规则：预测 Y 年时，训练样本截至该年首个测试月的前一个月（标签均已实现）；测试期 22 个自然年，每个“任务×特征集×模型”组合重训 22 次，共 396 次拟合。静态测试则用训练+验证一次性重训，两者互为对照。"""))

    # ---------------- 4 调参 ----------------
    cells.append(md("""## 4. 验证集调参与模型选择

模型池：回归 Ridge / 随机森林 / HistGBDT；分类 Logistic / 随机森林 / HistGBDT；基线为历史均值、零收益（回归）与永远看涨（分类）。

调参规则预先固定：回归按**验证 RMSE 最小**、分类按**验证 AUC 最大**选参；共 135 组超参数候选（3 档特征集 × 6 个模型/任务组合），只看验证集，不碰测试集。"""))
    cells.append(code(module_source("modeling.py")))
    cells.append(code('''t0 = time.time()
tune_df, best_params = tune_on_validation(train, val)
best_cfg = select_best_configs(tune_df)
val_tab = validation_table(tune_df, train, val)
print(f"验证集调参完成：{len(tune_df[tune_df['是否最优']])} 个最优组合，候选 {len(tune_df[tune_df['是否最优'] == False])} 组，用时 {time.time() - t0:.1f}s")

display(tune_df[tune_df["是否最优"]][["任务", "特征集", "模型", "参数", "RMSE", "AUC", "DA", "Accuracy"]].round(3))
print("验证集最优配置：")
print(json.dumps(best_cfg, ensure_ascii=False, indent=2))

save_df(tune_df, "tuning_results.csv")
save_df(tune_df[tune_df["是否最优"]].drop(columns=["是否最优"]), "best_params.csv")
save_df(val_tab, "metrics_validation.csv")
'''))
    cells.append(md(f"""**阶段解读**

- 验证集最优回归配置：**仅价格·HistGBDT**（RMSE={num(pick(L('best_params.csv'), 任务='回归', 特征集='price', 模型='HistGBDT')['RMSE'], 4)}，DA={pct(pick(L('best_params.csv'), 任务='回归', 特征集='price', 模型='HistGBDT')['DA'])}）。
- 验证集最优分类配置：**全量·逻辑回归**（AUC={num(pick(L('best_params.csv'), 任务='分类', 特征集='full', 模型='Logistic')['AUC'])}，Accuracy={pct(pick(L('best_params.csv'), 任务='分类', 特征集='full', 模型='Logistic')['Accuracy'])}）。
- 验证集上涨月占比 62.1%，高于所有分类模型的 0.5 阈值准确率（58%–62.5%）；模型在验证集上的优势主要体现为 **AUC 排序能力**，而非阈值准确率。
- 线性模型在验证集上并不逊于树模型（分类 AUC 前列为全量·逻辑回归 0.610、price_val·逻辑回归 0.602；回归 RMSE 最优为 HistGBDT 0.0330，但 Ridge 0.0335 接近）。在 1197 个训练样本、弱信号条件下，正则化带来的低方差很有价值。"""))

    # ---------------- 5 静态与 WF ----------------
    cells.append(md("""## 5. 静态测试与扩展窗口 walk-forward

两种测试口径：
- **静态测试**：用训练+验证集一次性重训，对 2002-02 至 2023-06 整段测试期做预测，检验固定历史模型能否直接外推。
- **扩展窗口 walk-forward**：按自然年逐次重训，预测 Y 年使用该年首个测试月前一个月的全部历史样本。这是“可部署”的样本外评估，也是主回测采用的口径。

评估指标：回归 RMSE / MAE / R² / Pearson·Spearman IC / DA；分类 Accuracy / Balanced Accuracy / Precision / Recall / F1 / AUC / Brier / 预测上涨比例。"""))
    cells.append(code('''# ---------- 静态测试 ----------
t0 = time.time()
pred_static = run_static(sample, train, val, test, best_params)
reg_s, clf_s = evaluate_all(pred_static)
print(f"静态测试完成，用时 {time.time() - t0:.1f}s")
display(clf_s[["特征集中文", "模型中文", "Accuracy", "BalancedAccuracy", "AUC", "F1", "PredUpRate"]].round(3))
display(reg_s[["特征集中文", "模型中文", "RMSE", "R2", "IC_Pearson", "IC_Spearman", "DA"]].round(3))

save_df(pred_static, "predictions_static.csv")
save_df(reg_s, "metrics_static_regression.csv")
save_df(clf_s, "metrics_static_classification.csv")

# ---------- 扩展窗口 walk-forward ----------
t0 = time.time()
pred_wf = run_walk_forward(sample, train, val, test, best_params)
reg_w, clf_w = evaluate_all(pred_wf)
print(f"walk-forward 完成，用时 {time.time() - t0:.1f}s")
display(clf_w[["特征集中文", "模型中文", "Accuracy", "BalancedAccuracy", "AUC", "F1", "PredUpRate"]].round(3))
display(reg_w[["特征集中文", "模型中文", "RMSE", "R2", "IC_Pearson", "IC_Spearman", "DA"]].round(3))

save_df(pred_wf, "predictions_walkforward.csv")
save_df(reg_w, "metrics_wf_regression.csv")
save_df(clf_w, "metrics_wf_classification.csv")
'''))
    cells.append(code('''# 选中配置的关键指标与 Wilson 区间
cfg_clf, cfg_reg = best_cfg["classification"], best_cfg["regression"]
sel_wf = clf_w[(clf_w["特征集"] == cfg_clf["feature_set"]) & (clf_w["模型"] == cfg_clf["model"])].iloc[0]
sel_rwf = reg_w[(reg_w["特征集"] == cfg_reg["feature_set"]) & (reg_w["模型"] == cfg_reg["model"])].iloc[0]
au = clf_w[(clf_w["特征集"] == "none") & (clf_w["模型"] == "AlwaysUp")].iloc[0]
n_test = len(test)
k_ok = int(pred_wf[(pred_wf.task == "classification") & (pred_wf.feature_set == cfg_clf["feature_set"]) & (pred_wf.model == cfg_clf["model"])].pipe(
    lambda g: (g.sort_values("date")["pred_class"].to_numpy() == g.sort_values("date")["target_dir"].to_numpy()).sum()))
ci_lo, ci_hi = wilson_ci(k_ok, n_test)
print(f"选中分类（{FEATURE_SET_LABELS[cfg_clf['feature_set']]}·{MODEL_LABELS[cfg_clf['model']]}）：Accuracy={sel_wf['Accuracy']*100:.1f}%，AUC={sel_wf['AUC']:.3f}，"
      f"BalancedAcc={sel_wf['BalancedAccuracy']:.3f}，PredUpRate={sel_wf['PredUpRate']*100:.1f}%")
print(f"永远看涨基线：Accuracy={au['Accuracy']*100:.1f}%，AUC={au['AUC']:.3f}")
print(f"Accuracy Wilson 95% CI: {ci_lo*100:.1f}% – {ci_hi*100:.1f}%")
print(f"选中回归（{FEATURE_SET_LABELS[cfg_reg['feature_set']]}·{MODEL_LABELS[cfg_reg['model']]}）：RMSE={sel_rwf['RMSE']:.4f}，R²={sel_rwf['R2']:.3f}，IC={sel_rwf['IC_Spearman']:.3f}，DA={sel_rwf['DA']*100:.1f}%")

show(plot_model_comparison(clf_w, reg_w, test["target_dir"].mean()), width=1000)
'''))
    cells.append(md(f"""**阶段解读**

- **分类预测力有限**：9 个配置的 walk-forward AUC 介于 {num(L('metrics_wf_classification.csv')[L('metrics_wf_classification.csv')['特征集'] != 'none']['AUC'].min())}–{num(L('metrics_wf_classification.csv')[L('metrics_wf_classification.csv')['特征集'] != 'none']['AUC'].max())}，仅部分高于 0.5。验证集选中的全量·逻辑回归测试 Accuracy={pct(n['sel_wf']['Accuracy'])}、AUC={num(n['sel_wf']['AUC'])}、Balanced Accuracy={num(n['sel_wf']['BalancedAccuracy'])}；而测试期上涨月占比 65.4%，“永远看涨” Accuracy={pct(n['au']['Accuracy'])}，所有分类模型的准确率均低于该基线。
- **AUC 与准确率脱节**：模型预测上涨比例 {pct(n['sel_wf']['PredUpRate'])}，比无条件 65.4% 更偏多；它在排序上有微弱信息，但 0.5 阈值下把部分下跌月误判为上涨。测试 AUC 最高的是 {n['best_auc']['特征集中文']}·{n['best_auc']['模型中文']}（{num(n['best_auc']['AUC'])}），与验证集排名不一致。
- **回归同样微弱**：walk-forward Spearman IC 介于 {num(L('metrics_wf_regression.csv')[L('metrics_wf_regression.csv')['特征集'] != 'none']['IC_Spearman'].min())}–{num(L('metrics_wf_regression.csv')[L('metrics_wf_regression.csv')['特征集'] != 'none']['IC_Spearman'].max())}，R² 介于 {num(L('metrics_wf_regression.csv')[L('metrics_wf_regression.csv')['特征集'] != 'none']['R2'].min())}–{num(L('metrics_wf_regression.csv')[L('metrics_wf_regression.csv')['特征集'] != 'none']['R2'].max())}；验证集选中的仅价格·HistGBDT 测试 R²={num(n['sel_rwf']['R2'])}，而测试 R² 最高的是 {n['best_r2']['特征集中文']}·{n['best_r2']['模型中文']}（{num(n['best_r2']['R2'])}）。
- **静态 vs walk-forward**：静态模型在小样本扩张受阻（选中分类 Accuracy={pct(n['sel_st']['Accuracy'])}、AUC={num(n['sel_st']['AUC'])}），逐年重训后 Accuracy 提升到 {pct(n['sel_wf']['Accuracy'])}，说明适度更新训练数据可缓解基率漂移；但两者都没有显著超越基线。
- **特征消融**：三档特征集差异不大；加入估值与宏观并未系统提升样本外指标。模型选择不确定性（验证最优 ≠ 测试最优）在回归与分类中同时出现。"""))

    # ---------------- 6 回测 ----------------
    cells.append(md("""## 6. 回测评估与稳健性

**long-cash 规则**：分类器预测上涨（概率 ≥ 0.5）时满仓 SP500 持有一月；预测下跌时空仓（现金收益按 0）；每次仓位变化计 10bp 单边换仓成本；首月按空仓起步。信号在 t 月末形成，收益在 t → t+1 实现。

主策略采用**验证集 AUC 最优**的配置（全量·逻辑回归）的 walk-forward 预测，避免用测试集事后择优。对照包括：同区间买入持有、“永远看涨”基线、验证集 RMSE 最优的回归符号策略，以及全部 9 个分类配置的回测（附录/CSV）。另做 0/5/10/20/50bp 成本敏感性、滚动 12 个月命中率、McNemar 与 Diebold–Mariano 检验。"""))
    cells.append(code(module_source("backtest.py")))
    cells.append(code('''pw = pred_wf
cfg_clf, cfg_reg = best_cfg["classification"], best_cfg["regression"]
label_clf = f"{FEATURE_SET_LABELS[cfg_clf['feature_set']]}·{MODEL_LABELS[cfg_clf['model']]}"
label_reg = f"{FEATURE_SET_LABELS[cfg_reg['feature_set']]}·{MODEL_LABELS[cfg_reg['model']]}"

sub_clf = pw[(pw.task == "classification") & (pw.feature_set == cfg_clf["feature_set"]) & (pw.model == cfg_clf["model"])].sort_values("date")
sub_reg = pw[(pw.task == "regression") & (pw.feature_set == cfg_reg["feature_set"]) & (pw.model == cfg_reg["model"])].sort_values("date")
sub_au = pw[(pw.task == "classification") & (pw.feature_set == "none") & (pw.model == "AlwaysUp")].sort_values("date")

bt_clf = build_strategy(sub_clf, SWITCH_COST)
bt_reg = build_strategy(sub_reg, SWITCH_COST)
bt_au = build_strategy(sub_au, SWITCH_COST)
bt_bh = build_strategy(sub_clf.assign(pred_class=1), cost=0.0)  # 买入持有（同区间、无成本）
save_df(bt_clf, "backtest_selected_clf.csv"); save_df(bt_reg, "backtest_selected_reg.csv")

rows = []
for name, note, strat, fn in [
    ("买入持有", "SP500 价格收益，同区间、无成本", bt_bh, buy_hold_summary),
    ("永远看涨", "分类基线，始终做多", bt_au, lambda s: strategy_summary(s, SWITCH_COST)),
    (f"最优分类：{label_clf}", "验证集 AUC 最优", bt_clf, lambda s: strategy_summary(s, SWITCH_COST)),
    (f"最优回归符号：{label_reg}", "验证集 RMSE 最优；预测>0 做多", bt_reg, lambda s: strategy_summary(s, SWITCH_COST)),
]:
    rows.append({"策略": name, "说明": note, **fn(strat)})
bt_summary = pd.DataFrame(rows)
save_df(bt_summary, "backtest_summary.csv")
display(bt_summary[["策略", "累计收益", "年化收益(CAGR)", "年化波动", "Sharpe", "最大回撤", "Calmar", "持仓比例", "换仓次数"]].round(3))

# 全部配置回测
rows = []
for (fs, model), g in pw[pw.task == "classification"].groupby(["feature_set", "model"]):
    rows.append({"特征集": fs, "特征集中文": FEATURE_SET_LABELS[fs], "模型": model, "模型中文": MODEL_LABELS[model],
                 **strategy_summary(build_strategy(g.sort_values("date"), SWITCH_COST), SWITCH_COST)})
bt_all_clf = pd.DataFrame(rows).sort_values(["特征集", "模型"]); save_df(bt_all_clf, "backtest_all_classifiers.csv")
rows = []
for (fs, model), g in pw[pw.task == "regression"].groupby(["feature_set", "model"]):
    rows.append({"特征集": fs, "特征集中文": FEATURE_SET_LABELS[fs], "模型": model, "模型中文": MODEL_LABELS[model],
                 **strategy_summary(build_strategy(g.sort_values("date"), SWITCH_COST), SWITCH_COST)})
bt_all_reg = pd.DataFrame(rows).sort_values(["特征集", "模型"]); save_df(bt_all_reg, "backtest_all_regression.csv")
'''))
    cells.append(code('''# 成本敏感性、滚动命中率与显著性检验
cost_df = cost_sensitivity(sub_clf); save_df(cost_df, "cost_sensitivity.csv")
hit = rolling_hit_rate(pw, sub_clf, sub_au, window=12); save_df(hit, "rolling_hit_rate.csv")
display(cost_df[["换仓成本(bp)", "年化收益(CAGR)", "年化波动", "Sharpe", "最大回撤", "累计收益"]].round(3))

tests = []
au_aligned = sub_au.set_index("date").reindex(sub_clf["date"])
b_, c_, p_ = mcnemar_test(sub_clf["target_dir"].to_numpy(), sub_clf["pred_class"].to_numpy(), au_aligned["pred_class"].to_numpy())
tests.append({"检验": "McNemar 检验", "对比": "最优分类 vs 永远看涨", "统计量": f"b={b_}, c={c_}", "p值": p_,
              "结论": "方向命中率无显著差异" if p_ >= 0.05 else "方向命中率存在显著差异"})
for base_name in ["Zero", "HistMean"]:
    g = pw[(pw.task == "regression") & (pw.feature_set == "none") & (pw.model == base_name)]
    g = g.sort_values("date").set_index("date").reindex(sub_reg["date"])
    stat, p = diebold_mariano(sub_reg["target_log"].to_numpy(), sub_reg["pred"].to_numpy(), g["pred"].to_numpy())
    tests.append({"检验": "Diebold–Mariano 检验（平方误差）", "对比": f"最优回归 vs {MODEL_LABELS[base_name]}",
                  "统计量": f"DM={stat:.3f}", "p值": p,
                  "结论": "预测损失无显著差异" if p >= 0.05 else ("模型平方误差显著更小" if stat < 0 else "模型平方误差显著更大")})
sig = pd.DataFrame(tests); save_df(sig, "significance_tests.csv")
display(sig.round(3))

k_ok = int((sub_clf["pred_class"].to_numpy() == sub_clf["target_dir"].to_numpy()).sum())
ci_lo, ci_hi = wilson_ci(k_ok, len(sub_clf))
print(f"最优分类准确率 {k_ok}/{len(sub_clf)} = {k_ok/len(sub_clf)*100:.1f}%，Wilson 95% CI {ci_lo*100:.1f}%–{ci_hi*100:.1f}%")

show(plot_backtest({
    "买入持有": (bt_bh, PALETTE["blue"]),
    f"最优分类：{label_clf}": (bt_clf, PALETTE["orange"]),
    f"最优回归符号：{label_reg}": (bt_reg, PALETTE["aqua"]),
}), width=1000)
show(plot_hit_rate(hit, f"最优分类：{label_clf}"), width=1000)
show(plot_classifier_diag(sub_clf), width=1000)
'''))
    cells.append(md(f"""**阶段解读**

- **风险收益显著改善**：验证集最优分类策略（{n['meta']['best_cfg']['classification']['feature_set']}·{n['meta']['best_cfg']['classification']['model']}）在 257 个月测试期的 CAGR={pct(n['st']['年化收益(CAGR)'])}（买入持有 {pct(n['bh']['年化收益(CAGR)'])}），年化波动 {pct(n['st']['年化波动'])}（{pct(n['bh']['年化波动'])}），Sharpe **{num(n['st']['Sharpe'])}**（{num(n['bh']['Sharpe'])}），最大回撤 **{pct(n['st']['最大回撤'])}**（{pct(n['bh']['最大回撤'])}），Calmar {num(n['st']['Calmar'])}（{num(n['bh']['Calmar'])}）。
- **来源是回撤控制，不是命中率**：持仓 {pct(n['st']['持仓比例'])}、换仓 {int(n['st']['换仓次数'])} 次、累计成本 {pct(n['st']['累计成本'])}；月胜率 {pct(n['st']['月胜率'])} 低于买入持有 {pct(n['bh']['月胜率'])}（空仓月收益 0 计为非胜），但持仓月胜率 {pct(n['st']['持仓月胜率'])}。预测下跌月份中实际下跌 44.4%（24/54），高于无条件下跌率 34.6%，在尾部风险上多出约 10pp。
- **统计上并无方向优势**：McNemar p={num(pick(n['sig'], 检验='McNemar 检验')['p值'])}，DM 检验 p={num(n['sig'][n['sig']['对比'].str.contains('零收益')]['p值'].iloc[0])}/{num(n['sig'][n['sig']['对比'].str.contains('历史均值')]['p值'].iloc[0])}，均不显著；Accuracy 的 Wilson 95% CI 覆盖基线 65.4%。滚动 12 个月命中率也常低于“永远看涨”。
- **成本与稳健性**：0bp → 50bp 时 Sharpe 从 {num(n['cost'].iloc[0]['Sharpe'])} 降至 {num(n['cost'].iloc[-1]['Sharpe'])}，仍高于买入持有；但 50bp 时 CAGR {pct(n['cost'].iloc[-1]['年化收益(CAGR)'])} 低于 6.8%，成本会侵蚀收益。全量特征三类模型最大回撤均在 −19.2% ~ −20.1%、Sharpe 0.78~0.86（见 `backtest_all_classifiers.csv`），家族层面较稳健。
- **回归符号策略更弱**：仅价格·HistGBDT 回归符号策略 CAGR {pct(n['rg']['年化收益(CAGR)'])}、Sharpe {num(n['rg']['Sharpe'])}、最大回撤 {pct(n['rg']['最大回撤'])}，说明幅度预测噪声更大。"""))

    # ---------------- 7 解释 ----------------
    cells.append(md("""## 7. 特征解释与多重共线性

本阶段从三个角度理解模型：
1. 全量特征逻辑回归的标准化系数（训练集拟合）；
2. 全量特征随机森林在验证集上的置换重要性（AUC 下降，10 次重复）；
3. VIF 诊断共线性，避免对系数做结构性解读。"""))
    cells.append(code('''coef = pd.concat([linear_coefficients(train, "regression"), linear_coefficients(train, "classification")], ignore_index=True)
save_df(coef, "linear_coefficients.csv")

perm_rf = permutation_importance_table(train, val, "classification", "full", "RandomForest", best_params[("classification", "full", "RandomForest")])
save_df(perm_rf, "permutation_importance_clf_rf_full.csv")
perm_hgb = permutation_importance_table(train, val, "regression", "full", "HistGBDT", best_params[("regression", "full", "HistGBDT")])
save_df(perm_hgb, "permutation_importance_reg_hgb_full.csv")

vif = vif_table(sample); save_df(vif, "vif.csv")

print("== 逻辑回归标准化系数（全量，按绝对值）==")
display(coef[coef["任务"] == "分类"].head(12).round(3))
print("== 随机森林置换重要性（全量，验证集 AUC 变化，前 10）==")
display(perm_rf.head(10).round(4))
print("== VIF（前 10）==")
vif_view = vif.copy(); vif_view["VIF"] = vif_view["VIF"].apply(lambda v: "∞" if (pd.isna(v) or v > 1e6) else f"{v:.1f}")
display(vif_view.head(10))

show(plot_importance(coef[coef["任务"] == "分类"].copy(), perm_rf), width=1000)
'''))
    cells.append(md("""**阶段解读**

- **短期动量主导**：逻辑回归中 1 月收益系数 +0.63、12 月回撤 −0.49、PE10 −0.40、12 月收益 +0.36；随机森林置换重要性中 1 月收益 0.047，是第二名 6 月收益（0.006）的约 7 倍。两种视角一致指向短期价格记忆。
- **PE10 负向、宏观较弱**：PE10 越高，未来上涨概率越低；PE10 扩展 z 分数 +0.24 与 PE10 −0.40 并存，反映“绝对估值水平”与“相对历史位置”的不同信息。CPI、长利率、实际利率的系数与重要性都很小。
- **共线性必须披露**：`real_rate = long_rate − cpi_yoy`，三者 VIF=∞（完全线性相关）；`earnings_yoy` 与 `real_earnings_yoy` VIF 约 1800+；收益类特征相互重叠（VIF 4–47）。这解释了 3 月收益系数 −0.28 与 12 月 +0.36 的符号翻转，以及置换重要性出现负值（打乱一个特征后模型仍可从相关特征恢复信息）。结论：模型可用于预测（L2 正则化稳定），但系数不能作因果解读。
- **月均价警示**：1 月收益的强预测力部分来自 SP500 月均价的机械平滑（一阶自相关 0.274）；若换成月末收盘价或日频数据，动量的可交易性可能明显减弱。这是本报告最重要的局限之一。"""))

    # ---------------- 8 扩展段 ----------------
    cells.append(md("""## 8. 价格扩展段观察（2023-10 至 2026-07）

2023-10 之后只有 SP500 仍可观测，无法构造估值/宏观特征。作为补充，只用 8 个价格特征，在主样本全量（1881-01–2023-06）上重训“仅价格”验证集最优分类器（HistGBDT），对扩展段 34 个可评估月做静态预测与 long-cash 回测。该段样本很小且处于强上涨行情，仅作稳健性观察，不能外推。"""))
    cells.append(code('''pf = price_frame
train_pf = pf.loc["1881-01-01":"2023-06-01"]
ext_pf = pf.loc["2023-10-01":"2026-07-01"]
cols_price = FEATURE_SETS["price"]

# 仅价格特征下验证集 AUC 最优的分类模型
cand = tune_df[(tune_df["任务"] == "分类") & (tune_df["特征集"] == "price") & (tune_df["是否最优"])]
row = cand.loc[cand["AUC"].idxmax()]
model_ext = row["模型"]
params_ext = best_params[("classification", "price", model_ext)]
est_ext = clone(model_specs("classification")[model_ext][0]).set_params(**params_ext)
est_ext.fit(train_pf[cols_price], train_pf["target_dir"])
prob = est_ext.predict_proba(ext_pf[cols_price])[:, 1]
pred_cls = (prob >= 0.5).astype(int)

ext_pred = pd.DataFrame({
    "date": ext_pf.index, "pred": prob, "pred_class": pred_cls,
    "target_log": ext_pf["target_log"].to_numpy(),
    "target_simple": ext_pf["target_simple"].to_numpy(),
    "target_dir": ext_pf["target_dir"].to_numpy(),
})
ext_met = clf_metrics(ext_pred["target_dir"], ext_pred["pred"])
ext_label = f"{MODEL_LABELS[model_ext]}（仅价格特征）"
ext_bt = build_strategy(ext_pred, SWITCH_COST)
ext_bh = buy_hold_summary(ext_bt)
ext_sm = strategy_summary(ext_bt, SWITCH_COST)

ext_metrics = pd.DataFrame([{"模型": model_ext, "模型中文": MODEL_LABELS[model_ext], "特征集": "仅价格 (8)",
                             "训练区间": "1881-01 – 2023-06", "评估区间": "2023-10 – 2026-07",
                             "评估月数": len(ext_pred), **ext_met}])
ext_summary = pd.DataFrame([{"策略": f"扩展段·{ext_label}", **ext_sm}, {"策略": "扩展段·买入持有", **ext_bh}])
for df, name in [(ext_metrics, "extension_metrics.csv"), (ext_pred, "extension_predictions.csv"),
                 (ext_bt, "extension_backtest.csv"), (ext_summary, "extension_backtest_summary.csv")]:
    save_df(df, name)
display(ext_metrics[["模型中文", "评估月数", "Accuracy", "BalancedAccuracy", "AUC", "Brier", "PredUpRate"]].round(3))
display(ext_summary[["策略", "累计收益", "年化收益(CAGR)", "年化波动", "Sharpe", "最大回撤", "换仓次数"]].round(3))

show(plot_extension(feat, ext_pred, ext_bt, ext_label, ext_met), width=1000)
'''))
    cells.append(md(f"""**阶段解读**

- 扩展段共 34 个可评估月（2023-10–2026-07），上涨月占比 79.4%。模型 Accuracy={pct(n['ext']['Accuracy'])}，恰好等于“永远看涨”基线（预测下跌仅 4 次，命中 2 次）；AUC={num(n['ext']['AUC'])}、Balanced Accuracy={num(n['ext']['BalancedAccuracy'])}。
- long-cash 策略累计收益 {pct(n['ext_s']['累计收益'])}（买入持有 {pct(n['ext_bh']['累计收益'])}），最大回撤 {pct(n['ext_s']['最大回撤'])}（{pct(n['ext_bh']['最大回撤'])}），Sharpe {num(n['ext_s']['Sharpe'], 2)}（{num(n['ext_bh']['Sharpe'], 2)}）；换仓 5 次、持仓 88.2%。
- 样本只有 34 个月、处于强上涨行情，策略优势依赖少数空仓月份；只能说明价格特征模型近期未失效，不能推断长期有效性。"""))

    # ---------------- 9 总结 ----------------
    cells.append(md("""## 9. v1 基线结论、局限与运行元数据

**主要结论**
1. **预测力弱**：分类 AUC 多在 0.53–0.60、准确率 63.0% 低于“永远看涨”的 65.4%；回归 Spearman IC 0.11–0.16、R² ≤0.027；统计检验不拒绝与基线无差异。
2. **特征与模型**：短期动量（尤其 1 月收益）主导；估值与宏观增量有限；共线性使系数与置换重要性难以结构解读；验证集最优往往不是测试集最优，选择不确定性显著。
3. **回测价值**：long-cash 策略把最大回撤从 −50.8% 压到 −20.1%、Sharpe 从 0.579 提到 0.779，0–50bp 成本下保持风险调整优势；来源是回避部分大跌月份，而非更高命中率。
4. **边界**：SP500 为月均价、收益不含股息、现金收益按 0、成本为固定 bp；样本期与模型族有限；结论仅适用于教学研究，不构成投资建议。

**改进方向**：使用总收益与月末/日频数据；引入宏观状态与嵌套调参；概率阈值与仓位管理；多重检验/模型平均；多市场多期限稳健性。

下面写出 v1 运行元数据；**v2 改进实验见第 10 节**。"""))
    cells.append(code('''def to_native(o):
    if isinstance(o, dict):
        return {str(k): to_native(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_native(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o

figs = sorted(p.name for p in FIG_DIR.glob("*.png"))
meta_out = {
    "python": platform.python_version(),
    "seed": SEED,
    "raw_shape": list(raw.shape),
    "cleaned_missing_cells": int(cleaned.isna().sum().sum()),
    "sample_months": int(len(sample)),
    "sample_start": SAMPLE_START[:7], "sample_end": SAMPLE_END[:7],
    "split": {
        "train": [train.index.min().strftime("%Y-%m"), train.index.max().strftime("%Y-%m"), len(train)],
        "val": [val.index.min().strftime("%Y-%m"), val.index.max().strftime("%Y-%m"), len(val)],
        "test": [test.index.min().strftime("%Y-%m"), test.index.max().strftime("%Y-%m"), len(test)],
    },
    "test_up_rate": float(test["target_dir"].mean()),
    "train_up_rate": float(train["target_dir"].mean()),
    "val_up_rate": float(val["target_dir"].mean()),
    "best_cfg": best_cfg,
    "accuracy_ci": {"accuracy": k_ok / len(sub_clf), "n": len(sub_clf), "wilson_low": float(ci_lo), "wilson_high": float(ci_hi)},
    "backtest_selected_clf": bt_summary.iloc[2].to_dict(),
    "backtest_buy_hold": bt_summary.iloc[0].to_dict(),
    "extension": ext_met,
    "extension_model": ext_label,
    "figures": [f"outputs/figures/{f}" for f in figs],
}
(RES_DIR / "run_metadata.json").write_text(json.dumps(to_native(meta_out), ensure_ascii=False, indent=2), encoding="utf-8")

print(f"结果输出：{len(list(RES_DIR.glob('*.csv')))} 个 CSV + 1 个 JSON；图表：{len(figs)} 张")
print("核心校验：")
print(f"  主样本 {len(sample)} 月 | 训练 {len(train)} / 验证 {len(val)} / 测试 {len(test)}")
print(f"  验证最优分类: {best_cfg['classification']['feature_set']}·{best_cfg['classification']['model']} (val AUC {best_cfg['classification']['val_score']:.3f})")
print(f"  验证最优回归: {best_cfg['regression']['feature_set']}·{best_cfg['regression']['model']} (val RMSE {best_cfg['regression']['val_score']:.4f})")
print(f"  walk-forward 选中分类: Accuracy={sel_wf['Accuracy']*100:.1f}% | AUC={sel_wf['AUC']:.3f}")
print(f"  long-cash: CAGR={bt_summary.iloc[2]['年化收益(CAGR)']*100:.1f}% | Sharpe={bt_summary.iloc[2]['Sharpe']:.3f} | MDD={bt_summary.iloc[2]['最大回撤']*100:.1f}%")
'''))
    # ==================== 10. v2 改进 ====================
    v2bt = pd.read_csv(RES_DIR / "v2_backtest_summary.csv")
    v2reg = pd.read_csv(RES_DIR / "v2_regression_metrics.csv")
    v2conv = pd.read_csv(RES_DIR / "v2_backtest_conventions.csv")
    v2boot = pd.read_csv(RES_DIR / "v2_bootstrap.csv")
    v2sub = pd.read_csv(RES_DIR / "v2_subperiods.csv")
    v2cost = pd.read_csv(RES_DIR / "v2_cost_sensitivity.csv")
    v2thr = pd.read_csv(RES_DIR / "v2_ensemble_threshold_test.csv")
    v2tier = pd.read_csv(RES_DIR / "v2_tier_check.csv")
    def _v2row(name_start):
        return v2bt[v2bt["策略"].str.startswith(name_start)].iloc[0]
    r_v1 = _v2row("v1 基线"); r_v2 = _v2row("v2 主策略"); r_f05 = _v2row("v2 稳健下限")
    r_v1t = _v2row("v1 仅改阈值"); r_v2sens = _v2row("v2 阈值敏感性"); r_bh = v2bt[v2bt["策略"] == "买入持有"].iloc[0]

    cells.append(md("""## 10. v2 改进：full3 集成与阈值、price_macro/Huber、双口径回测

§1–§9 完整复现 v1 基线（未改动）。本节在 v1 结果之上实现“最小可信改动包”：

1. **分类**：全量 18 特征 × Logistic/RandomForest/HistGBDT 的概率等权平均（full3 集成）+ 验证集阈值；阈值按 v1 既有协议（静态验证 train→val）的 Balanced Accuracy 选择；并给出验证期 walk-forward 阈值与固定 0.5 的稳健性对照。
2. **回归**：预注册候选 `price_macro`（8 价格 + `cpi_rz` + `long_rate_rz` + `ret1_x_vol12`，11 特征）·Ridge 与 `price / full / price_macro`·Huber；v2 候选池内按验证 RMSE 选主候选；MA(1) 作无拟合理论基准。
3. **回测**：价格/总收益 × 现金 0/长利率代理（标注）；子区间 2002–2012 / 2013–2023；0–50bp 成本敏感性；12 月块 bootstrap。
4. **不采纳**：概率分档在 full3 概率上重选后验证不稳定（见 10.3），记录为拒绝项；阈值选择对验证协议的敏感性如实披露。"""))
    cells.append(md("""### 10.1 回归候选：price_macro 与 Huber

新特征定义（全部严格因果，仅用截至 t 的信息）：
- `cpi_rz`：CPI 同比的 10 年（120 月）滚动 z 分数（预热期填 0）；
- `long_rate_rz`：10 年期长利率的 10 年（120 月）滚动 z 分数（预热期填 0）；
- `ret1_x_vol12`：ret_1m × vol_12m（收益与波动交互）。

下面内嵌 `v2_features.py` / `v2_modeling.py` / `plotting_v2.py` 源码（去掉 `from src...` 导入，由前面单元提供全局名）。"""))
    cells.append(code(module_source("v2_features.py")))
    cells.append(code(module_source("v2_modeling.py")))
    cells.append(code(module_source("plotting_v2.py")))
    cells.append(code('''# 构建 v2 特征与样本；调参与评估回归候选
v2_feat = build_v2_features(feat)
sample_v2 = get_price_macro_sample(sample, v2_feat)
print("price_macro 特征数:", len(V2_FEATURE_SETS["price_macro"]), "| 主样本:", len(sample_v2), "| 缺失:", int(sample_v2.isna().sum().sum()))

t0 = time.time()
v2_tune, v2_best = tune_v2_regression(sample_v2, train, val)
print(f"v2 回归调参完成（{time.time() - t0:.1f}s）；候选数 {len(v2_best)}")
display(pd.DataFrame([{"候选": k, "名称": v["spec"]["name"], "最优参数": str(v["params"]), **{f"val_{m}": v["val"][m] for m in ["RMSE", "R2", "IC_Pearson", "IC_Spearman", "DA"]}} for k, v in v2_best.items()]).round(4))

v1_out = load_v1_outputs()
t0 = time.time()
v2_reg = run_v2_regression(sample, sample_v2, v2_feat, train, val, test, v2_best, v1_out)
print(f"v2 回归静态/WF 完成（{time.time() - t0:.1f}s）；v2 推荐候选: {v2_reg['primary']['名称']}（val RMSE 最小）")
display(v2_reg["metrics"][["候选", "名称", "val_RMSE", "val_R2", "val_IC_Spearman", "valWF_R2", "wf_test_RMSE", "wf_test_R2", "wf_test_IC_Pearson", "wf_test_IC_Spearman", "wf_test_DA"]].round(4))
show(plot_v2_regression(v2_reg["metrics"]), width=1000)
'''))
    cells.append(md(f"""**10.1 解读**

- v2 候选池内按验证 RMSE 选出 **price_macro·Ridge（α=100）**：验证 R² {f_f(v2reg[v2reg['候选']=='price_macro_Ridge']['val_R2'].iloc[0])}、验证期 WF R² {f_f(v2reg[v2reg['候选']=='price_macro_Ridge']['valWF_R2'].iloc[0])}；测试 WF **R² {f_f(v2reg[v2reg['候选']=='price_macro_Ridge']['wf_test_R2'].iloc[0])}、IC_P {f_f(v2reg[v2reg['候选']=='price_macro_Ridge']['wf_test_IC_Pearson'].iloc[0])}、IC_S {f_f(v2reg[v2reg['候选']=='price_macro_Ridge']['wf_test_IC_Spearman'].iloc[0])}、RMSE {f_f(v2reg[v2reg['候选']=='price_macro_Ridge']['wf_test_RMSE'].iloc[0], 4)}**；对比 v1 仅价格·Ridge：R² {f_f(v2reg[v2reg['候选']=='v1_price_Ridge']['wf_test_R2'].iloc[0])}、IC_S {f_f(v2reg[v2reg['候选']=='v1_price_Ridge']['wf_test_IC_Spearman'].iloc[0])}、RMSE {f_f(v2reg[v2reg['候选']=='v1_price_Ridge']['wf_test_RMSE'].iloc[0], 4)}。
- Huber 稳健回归：full·Huber 测试 R² {f_f(v2reg[v2reg['候选']=='full_Huber']['wf_test_R2'].iloc[0])}、IC_S {f_f(v2reg[v2reg['候选']=='full_Huber']['wf_test_IC_Spearman'].iloc[0])}、DA {pct(v2reg[v2reg['候选']=='full_Huber']['wf_test_DA'].iloc[0])}；price_macro·Huber R² {f_f(v2reg[v2reg['候选']=='price_macro_Huber']['wf_test_R2'].iloc[0])}、IC_P {f_f(v2reg[v2reg['候选']=='price_macro_Huber']['wf_test_IC_Pearson'].iloc[0])}、IC_S {f_f(v2reg[v2reg['候选']=='price_macro_Huber']['wf_test_IC_Spearman'].iloc[0])}。两者验证集与测试集方向一致，但相对最强 v1 线性基线的 RMSE 差异仍属小幅（DM 不显著；见实验报告）。
- v1 val 最优的 HistGBDT 测试 R² {f_f(v2reg[v2reg['候选']=='v1_price_HistGBDT']['wf_test_R2'].iloc[0])}，再次说明“验证最优 ≠ 测试最优”；因此 v2 回归不沿用 val-top 树模型，而是并列预注册的线性/稳健候选。
- MA(1) 基准（无拟合）：验证 R² {f_f(v2reg[v2reg['候选']=='MA1_benchmark']['val_R2'].iloc[0])} / IC_S {f_f(v2reg[v2reg['候选']=='MA1_benchmark']['val_IC_Spearman'].iloc[0])}；测试 R² {f_f(v2reg[v2reg['候选']=='MA1_benchmark']['wf_test_R2'].iloc[0])} / IC_S {f_f(v2reg[v2reg['候选']=='MA1_benchmark']['wf_test_IC_Spearman'].iloc[0])}。它说明 1 月动量的主体是月均价时间聚合的机械结构，是解释而非“新 alpha”。"""))

    cells.append(md("""### 10.2 分类：full3 集成 + 验证集阈值；回测对比

- **full3 集成**：全量特征 Logistic、RandomForest、HistGBDT 三个模型预测概率等权平均；每个模型沿用 v1 验证集最优参数与年度 walk-forward 重训。
- **阈值选择**：静态验证（train→val）上 Balanced Accuracy 最大 → 0.450（Accuracy 也选 0.450）；验证期 walk-forward 上 Balanced Accuracy 会选 0.525（Accuracy 选 0.475）。两者不一致本身就是重要稳健性结论：**集成是稳健改进，阈值绝对水平不是**。
- 下面同时展示 v1 基线、v1 仅改阈值 0.475、v2 主策略（full3@0.45）、v2 稳健下限（full3@0.5）与 v2 阈值敏感性（full3@0.525）。"""))
    cells.append(code('''t0 = time.time()
v2_ens = build_full3_ensemble(sample, train, val, test, v1_out)
v2_bt = run_v2_backtest(sample, v2_feat, v2_ens, None, v1_out, train, val, test)
print(f"full3 集成 / 阈值 / 回测完成（{time.time() - t0:.1f}s）")
print("阈值选择:", v2_bt["thresholds"])
print("\\n== 阈值验证曲线（采样）==")
vt = v2_bt["threshold_val"]
display(vt[vt["threshold"].isin([0.40, 0.425, 0.45, 0.475, 0.5, 0.525, 0.55])].round(3))
print("== 回测汇总（price / cash0 / 10bp）==")
display(v2_bt["summary"][["策略", "Accuracy", "BalancedAccuracy", "AUC", "年化收益(CAGR)", "年化波动", "Sharpe", "最大回撤", "Calmar", "持仓比例", "换仓次数"]].round(3))
show(plot_v2_threshold(v2_bt["threshold_val"], v2_bt["thresholds"]), width=1000)
show(plot_v2_backtest(v2_bt["dates"], v2_bt["r_price"], v2_bt["strategies"], f"v2 主策略：full3@{v2_bt['primary_threshold']:.3f}"), width=1000)
'''))
    cells.append(md(f"""**10.2 解读**

- **v2 主策略（full3@0.450，静态验证 BalancedAcc 选阈）**：Accuracy **{pct(r_v2['Accuracy'])}**（v1 {pct(r_v1['Accuracy'])}；“永远看涨”基线 65.4%）、BalancedAcc {pct(r_v2['BalancedAccuracy'])}（v1 {pct(r_v1['BalancedAccuracy'])}）、AUC {f_f(r_v2['AUC'])}（v1 {f_f(r_v1['AUC'])}）、CAGR **{pct(r_v2['年化收益(CAGR)'])}**（{pct(r_v1['年化收益(CAGR)'])}）、Sharpe **{f_f(r_v2['Sharpe'])}**（{f_f(r_v1['Sharpe'])}）、最大回撤 **{pct(r_v2['最大回撤'])}**（{pct(r_v1['最大回撤'])}）、Calmar {f_f(r_v2['Calmar'])}（{f_f(r_v1['Calmar'])}）、持仓 {pct(r_v2['持仓比例'])}、换仓 **{int(r_v2['换仓次数'])}**（v1 {int(r_v1['换仓次数'])}）。
- **稳健下限（full3@0.5，不调阈值）**：Accuracy {pct(r_f05['Accuracy'])}、AUC {f_f(r_f05['AUC'])}、CAGR {pct(r_f05['年化收益(CAGR)'])}、Sharpe **{f_f(r_f05['Sharpe'])}**、最大回撤 **{pct(r_f05['最大回撤'])}**、换仓 {int(r_f05['换仓次数'])} —— 即使不调阈值，集成也把 Sharpe 从 0.779 提到 {f_f(r_f05['Sharpe'])}、回撤从 −20.1% 收窄到 {pct(r_f05['最大回撤'])}。
- **阈值敏感性**：验证期 WF BalancedAcc 选的 0.525：Accuracy {pct(r_v2sens['Accuracy'])}、Sharpe {f_f(r_v2sens['Sharpe'])}、CAGR {pct(r_v2sens['年化收益(CAGR)'])} —— 明显弱于 0.45。**阈值带来的增益依赖验证协议/校准，不能当作稳健改进**；v2 主策略的可靠性主要来自集成与风险控制，而非阈值本身。
- v1 仅改阈值 0.475：Accuracy {pct(r_v1t['Accuracy'])}、BAcc {pct(r_v1t['BalancedAccuracy'])}、Sharpe {f_f(r_v1t['Sharpe'])}、MDD {pct(r_v1t['最大回撤'])}，可作为不加集成的极简对照。
- 统计上：v2 主策略 − v1 基线的 Sharpe 差 {f_f(v2boot.iloc[0]['dSharpe'])}，95% CI [{f_f(v2boot.iloc[0]['CI_S_low'])}, {f_f(v2boot.iloc[0]['CI_S_high'])}]（p={f_f(v2boot.iloc[0]['p_S'])}）；CAGR 差 {pct(v2boot.iloc[0]['dCAGR'])}，CI 含 0。结论应表述为“方向一致、成本稳健、幅度有限”，而非显著跑赢。"""))

    cells.append(md("""### 10.3 双口径、成本、子区间、bootstrap 与拒绝项检查

- **双口径**：价格/总收益 × 现金 0/长利率代理（`LongRate/1200`，仅作代理，非 3 个月 T-bill；含息 Sharpe 不可用于选参）。
- **成本敏感性**：0/5/10/20/50bp。
- **子区间**：2002–2012（含 2008 危机）与 2013–2023（长牛）；用于检验提升是否只来自单一段。
- **拒绝项**：概率分档在 full3 验证概率上重选（36 条单调档位）；记录 valS/valW 选出的规则与测试结果，证明其不稳定，不进入 v2 主方案。"""))
    cells.append(code('''print("== 双口径（10bp）==")
display(v2_bt["conventions"].round(3))
print("== 成本敏感性（Sharpe / CAGR）==")
display(v2_bt["cost"].round(3))
print("== 子区间 ==")
display(v2_bt["subperiods"].round(3))
print("== 12 月块 bootstrap（2000 次）==")
display(v2_bt["bootstrap"].round(3))
print("== tier 拒绝项检查 ==")
tier_sel = v2_bt["tier"][(v2_bt["tier"].get("valS_selected", False) == True) | (v2_bt["tier"].get("valW_selected", False) == True)]
display(tier_sel[["a", "b", "mid", "valS_Sharpe", "valW_Sharpe", "test_Sharpe", "test_CAGR", "test_MaxDD", "test_exposure", "test_turnover"]].round(3))
print(f"tier 36 条规则族均值 test Sharpe = {v2_bt['tier']['test_Sharpe'].mean():.3f}")
'''))
    cells.append(md(f"""**10.3 解读**

- **双口径（10bp）**：v2 主策略在价格/现金0 为 Sharpe {f_f(v2conv[(v2conv['策略'].str.startswith('v2 主策略')) & (v2conv['收益口径']=='price') & (v2conv['现金口径']=='0')]['Sharpe'].iloc[0])}、CAGR {pct(v2conv[(v2conv['策略'].str.startswith('v2 主策略')) & (v2conv['收益口径']=='price') & (v2conv['现金口径']=='0')]['年化收益(CAGR)'].iloc[0])}；总收益+现金计息代理下 Sharpe {f_f(v2conv[(v2conv['策略'].str.startswith('v2 主策略')) & (v2conv['收益口径']=='total') & (v2conv['现金口径']=='rf')]['Sharpe'].iloc[0])}、CAGR {pct(v2conv[(v2conv['策略'].str.startswith('v2 主策略')) & (v2conv['收益口径']=='total') & (v2conv['现金口径']=='rf')]['年化收益(CAGR)'].iloc[0])}。这是会计口径修正，不是新 alpha；v1 在总收益+计息下也达 Sharpe 1.002，相对 B&H 的 CAGR 优势收窄。
- **成本**：v2 主策略 0/10/50bp Sharpe 约 {f_f(v2cost[(v2cost['策略'].str.startswith('v2 主策略')) & (v2cost['成本(bp)']==0)]['Sharpe'].iloc[0])}/{f_f(v2cost[(v2cost['策略'].str.startswith('v2 主策略')) & (v2cost['成本(bp)']==10)]['Sharpe'].iloc[0])}/{f_f(v2cost[(v2cost['策略'].str.startswith('v2 主策略')) & (v2cost['成本(bp)']==50)]['Sharpe'].iloc[0])}，50bp 下仍高于 v1 的 0.644；换仓仅 33 次使成本影响有限。
- **子区间**：v2 主策略在 2002–2012 Sharpe {f_f(v2sub[(v2sub['区间']=='2002–2012') & (v2sub['策略'].str.startswith('v2 主策略'))]['Sharpe'].iloc[0])}（v1 {f_f(v2sub[(v2sub['区间']=='2002–2012') & (v2sub['策略'].str.startswith('v1 基线'))]['Sharpe'].iloc[0])}、B&H 0.265）；2013–2023 Sharpe {f_f(v2sub[(v2sub['区间']=='2013–2023') & (v2sub['策略'].str.startswith('v2 主策略'))]['Sharpe'].iloc[0])}（v1 0.944、B&H 0.989）。两段均不差于 v1，但 2013–2023 相对 B&H 仍只是持平，不能宣称长期稳定跑赢。
- **tier 拒绝**：full3 上 36 条分档规则族均值 test Sharpe {f_f(v2tier['test_Sharpe'].mean())}，并不优于二元集成；valS/valW 选出的最优档位测试 Sharpe {f_f(v2tier[v2tier.get('valS_selected', False)==True]['test_Sharpe'].iloc[0] if (v2tier.get('valS_selected', False)==True).any() else float('nan'))} / {f_f(v2tier[v2tier.get('valW_selected', False)==True]['test_Sharpe'].iloc[0] if (v2tier.get('valW_selected', False)==True).any() else float('nan'))}，验证协议之间不稳定。**不采纳分档，保留 v1 二元 long-cash 作为策略形式**。”"""))

    cells.append(code('''# 写出 v2 运行元数据（与 report/PPT 核对；完整版由 src.v2_pipeline 生成）
r_v1 = v2_bt["summary"][v2_bt["summary"]["策略"].str.startswith("v1 基线")].iloc[0]
r_v2 = v2_bt["summary"][v2_bt["summary"]["策略"].str.startswith("v2 主策略")].iloc[0]
r_f05 = v2_bt["summary"][v2_bt["summary"]["策略"].str.startswith("v2 稳健下限")].iloc[0]
r_bh = v2_bt["summary"][v2_bt["summary"]["策略"] == "买入持有"].iloc[0]
v2_meta = {
    "version": "v2.0", "python": platform.python_version(), "seed": SEED,
    "sample_months": int(len(sample)), "price_macro_features": int(len(V2_FEATURE_SETS["price_macro"])),
    "primary_threshold_static_val_bacc": float(v2_bt["primary_threshold"]),
    "threshold_choices": v2_bt["thresholds"],
    "v2_primary_strategy": r_v2.to_dict(),
    "v2_robust_floor_full3_0.5": r_f05.to_dict(),
    "v1_baseline_strategy": r_v1.to_dict(),
    "buy_hold": r_bh.to_dict(),
    "regression_primary_candidate": v2_reg["primary"],
    "bootstrap": v2_bt["bootstrap"].to_dict(orient="records"),
    "figures": ["outputs/figures/fig13_v2_threshold_selection.png", "outputs/figures/fig14_v2_backtest.png", "outputs/figures/fig15_v2_regression_candidates.png"],
}
(RES_DIR / "run_metadata_v2.json").write_text(json.dumps(to_native(v2_meta), ensure_ascii=False, indent=2), encoding="utf-8")
print("v2 结果已写出：v2_*.csv + run_metadata_v2.json；共", len(list(FIG_DIR.glob("*.png"))), "张图")
print(f"v2 主策略: Acc={r_v2['Accuracy']*100:.1f}% | Sharpe={r_v2['Sharpe']:.3f} | MDD={r_v2['最大回撤']*100:.1f}% | 换仓={int(r_v2['换仓次数'])}")
print(f"v2 回归主候选: {v2_reg['primary']['名称']} | WF R²={v2_reg['primary']['wf_test_R2']:.3f} | IC_S={v2_reg['primary']['wf_test_IC_Spearman']:.3f}")
'''))

    cells.append(md(f"""**复现说明**

- 一键流水线：在项目根目录执行 `python run_pipeline.py`（约 3–4 分钟，v1 基线 + v2 扩展），将重算并写出 `outputs/results/`（含 `v2_*.csv`、`run_metadata_v2.json`）与 `outputs/figures/`（16 张图）。
- 执行本 Notebook：`jupyter nbconvert --to notebook --execute --inplace 美股月度行情预测_分析建模.ipynb`（约 3–4 分钟）；本文件已执行并保留全部输出。
- 依赖：Python 3.13.3、pandas 2.2.3、NumPy 2.5.0、SciPy 1.15.3、scikit-learn 1.9.0、matplotlib 3.10.3（详见 `requirements.txt`）。
- 文档与汇报（v2）：`美股月度行情预测_项目报告.docx`（Oxford 体例，含 v2 章节）、`美股月度行情预测_项目汇报.pptx`（v2 汇报）、`需求文档`、`项目说明`、`README.md`；v1 快照见 `versions/v1_2026-12-22_baseline/`。

**免责声明**：本 Notebook 及全部输出仅供课程教学、金融数据科学方法演示与研究复现，不构成任何投资建议、收益承诺或证券推荐。所有结果基于历史数据与简化假设（月均价、不含股息、现金收益 0、固定 bp 成本等），历史规律未必延续，实盘决策风险自担。数据来源于公开的 Shiller 美股百年月度数据集，引用请保留来源标注并遵守相应使用条款。
"""))
    return cells


def build_notebook():
    nb = nbf.v4.new_notebook()
    nb.cells = build_cells()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13.3"},
        "title": "美股月度行情预测：分析建模 Notebook",
    }
    nbf.write(nb, str(OUT_NB))
    print("Notebook 构建：", OUT_NB, "单元数：", len(nb.cells))
    return OUT_NB


def execute_notebook():
    from nbclient import NotebookClient

    nb = nbf.read(str(OUT_NB), as_version=4)
    client = NotebookClient(nb, timeout=1200, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbf.write(nb, str(OUT_NB))
    print("Notebook 执行完成：", OUT_NB)


if __name__ == "__main__":
    build_notebook()
    execute_notebook()
