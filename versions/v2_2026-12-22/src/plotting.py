"""图表生成：统一遵循 dataviz 调色板、细线、无双轴与选择性标注。"""
from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch

from src.config import FEATURE_LABELS, FEATURE_SETS, FIG_DIR, PALETTE, SERIES

COL = PALETTE
INK, INK2, GRID, AXIS = COL["ink"], COL["ink2"], COL["grid"], COL["axis"]
BLUE, ORANGE, AQUA, VIOLET, RED = (
    COL["blue"], COL["orange"], COL["aqua"], COL["violet"], COL["red"],
)


def setup_style():
    """全局图表样式：中文无衬线、浅色网格、去顶右轴。"""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelsize": 10,
        "axes.labelcolor": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 200,
        "figure.dpi": 110,
    })


def _clean(ax, xgrid=False, ygrid=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", visible=ygrid, color=GRID, linewidth=0.7)
    ax.grid(axis="x", visible=xgrid, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def _title(ax, title, subtitle=None):
    ax.set_title(title, loc="left", pad=24 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.013, subtitle, transform=ax.transAxes, fontsize=8.7,
                color=INK2, va="bottom", ha="left")


def _save(fig, filename):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / filename
    fig.savefig(path, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 流程示意图
# ---------------------------------------------------------------------------
def plot_workflow():
    setup_style()
    fig, ax = plt.subplots(figsize=(12.8, 4.6))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")

    stages = [
        ("数据层", BLUE, [
            "原始 CSV：1868 个月",
            "1871-01 → 2026-08，10 字段",
            "识别 0 占位缺失",
            "主样本 1710 月（10 字段全）",
            "价格扩展 34 个可评估月",
        ]),
        ("特征层", ORANGE, [
            "18 特征 / 4 组：",
            "价格动量与波动 8",
            "估值 4 · 利率通胀 3",
            "盈利股息 3",
            "3 档消融：8 / 12 / 18",
        ]),
        ("模型层", AQUA, [
            "回归：Ridge · RF · HistGBDT",
            "分类：Logistic · RF · HistGBDT",
            "基线：历史均值 / 零收益 / 看涨",
            "验证集小网格选参",
            "随机种子固定 42",
        ]),
        ("评估层", VIOLET, [
            "70/15/15 时间切分",
            "静态测试 + 年度扩展 walk-forward",
            "RMSE / R² / IC / 准确率 / AUC",
            "long-cash 回测，10bp 成本",
            "成本敏感性与价格扩展",
        ]),
    ]
    x0, w, gap = 1.2, 21.6, 4.4
    for i, (name, color, lines) in enumerate(stages):
        x = x0 + i * (w + gap)
        box = FancyBboxPatch((x, 12), w, 68, boxstyle="round,pad=0.0,rounding_size=1.6",
                             linewidth=1.0, edgecolor="#d9d9d9", facecolor="white", zorder=1)
        ax.add_patch(box)
        ax.add_patch(FancyBboxPatch((x, 68), w, 12, boxstyle="round,pad=0.0,rounding_size=1.6",
                                    linewidth=0, facecolor=color, zorder=2))
        ax.add_patch(plt.Rectangle((x, 68), w, 4, facecolor=color, zorder=2))
        ax.text(x + 1.6, 74.5, name, color="white", fontsize=13, fontweight="bold",
                va="center", ha="left", zorder=3)
        for j, line in enumerate(lines):
            ax.text(x + 1.4, 60.5 - j * 8.6, line, fontsize=9.0, color=INK,
                    va="center", ha="left", zorder=3)
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + w + gap - 0.4, 46), xytext=(x + w + 0.4, 46),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4,
                                        mutation_scale=16), zorder=4)
    ax.text(1.2, 96, "技术路线：从百年月度数据到可复现的回测", fontsize=16,
            fontweight="bold", color=INK, va="top")
    ax.text(1.2, 89.5, "数据层 → 特征层 → 模型层 → 评估层；所有特征变换与标准化均按时间截断，测试集不参与选参",
            fontsize=10, color=INK2, va="top")
    ax.text(1.2, 4, "数据来源：Shiller 美股百年月度数据集；仅供教学研究，不构成投资建议。",
            fontsize=8.6, color=INK2, va="center")
    return _save(fig, "fig00_workflow.png")


# ---------------------------------------------------------------------------
# 数据覆盖
# ---------------------------------------------------------------------------
def plot_coverage(cleaned: pd.DataFrame):
    setup_style()
    cols = list(cleaned.columns)
    short = ["SP500", "Dividend", "Earnings", "CPI", "Long Rate",
             "Real Price", "Real Dividend", "Real Earnings", "PE10"]
    cmap = ListedColormap(["#f4b59a", "#9dc8f7"])  # 0=缺失, 1=有效

    fig, axes = plt.subplots(2, 1, figsize=(11.8, 6.2),
                             gridspec_kw={"height_ratios": [1.2, 1], "hspace": 0.62})
    spans = [
        (pd.Timestamp("1871-01-01"), pd.Timestamp("2026-09-01"), "全区间：1871-01 至 2026-08"),
        (pd.Timestamp("2022-01-01"), pd.Timestamp("2026-09-01"), "放大：2022-01 至 2026-08"),
    ]
    for ax, (start, end, title) in zip(axes, spans):
        sub = cleaned.loc[start:pd.Timestamp("2026-08-01")]
        mat = sub.notna().to_numpy().T.astype(int)
        x0 = mdates.date2num(sub.index[0])
        x1 = mdates.date2num(sub.index[-1]) + 30
        ax.imshow(mat, aspect="auto", interpolation="nearest", cmap=cmap,
                  extent=[x0, x1, len(cols) - 0.5, -0.5])
        ax.set_yticks(range(len(cols)))
        ax.set_yticklabels(short, fontsize=8.8)
        ax.set_xlim(start, end)
        ax.xaxis.set_major_locator(mdates.YearLocator(
            20 if start.year < 2000 else 1, month=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(axis="x", labelsize=8.8)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", pad=10)
        for y in np.arange(-0.5, len(cols), 1):
            ax.axhline(y, color="white", linewidth=1.4)

    axes[0].axvline(pd.Timestamp("1881-01-01"), color=INK2, lw=1.1, ls=(0, (5, 3)), ymin=0.04, ymax=0.96)
    axes[1].axvline(pd.Timestamp("2023-07-01"), color=INK2, lw=1.1, ls=(0, (5, 3)), ymin=0.04, ymax=0.96)
    axes[1].axvline(pd.Timestamp("2023-10-01"), color=INK2, lw=1.1, ls=(0, (5, 3)), ymin=0.04, ymax=0.96)

    handles = [Patch(facecolor="#9dc8f7", label="有效值"),
               Patch(facecolor="#f4b59a", label="缺失（原始 0 占位）"),
               Line2D([0], [0], color=INK2, lw=1.1, ls=(0, (5, 3)), label="字段断点")]
    fig.legend(handles=handles, loc="upper right", ncol=3, bbox_to_anchor=(0.99, 0.995))
    fig.text(0.01, 0.005,
             "PE10 在 1871–1880 缺失；2023-07 起股息/盈利、2023-10 起 CPI/利率/Real Price/PE10 以 0 占位。"
             "数据来源：美股百年每月行情数据集。",
             fontsize=8.3, color=INK2)
    return _save(fig, "fig01_data_coverage.png")


# ---------------------------------------------------------------------------
# 价格、估值与宏观历史
# ---------------------------------------------------------------------------
def plot_history(feat: pd.DataFrame):
    setup_style()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.8, 6.8), sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1], "hspace": 0.22},
    )
    ax1.axvspan(pd.Timestamp("1881-01-01"), pd.Timestamp("2023-06-01"),
                color="#e8f2fd", zorder=0)
    ax1.axvspan(pd.Timestamp("2023-10-01"), pd.Timestamp("2026-08-01"),
                color="#fdece3", zorder=0)
    ax1.plot(feat.index, feat["SP500"], color=BLUE, lw=1.4, zorder=2)
    ax1.set_yscale("log")
    ax1.set_yticks([5, 20, 100, 500, 2000, 8000])
    ax1.set_yticklabels(["5", "20", "100", "500", "2,000", "8,000"])
    ax1.set_ylabel("SP500（对数刻度）")
    _clean(ax1)
    _title(ax1, "标普 500 指数与周期调整市盈率（PE10）",
           "阴影：主样本 1881-01–2023-06（蓝）与价格扩展段 2023-10–2026-08（橙）")
    handles = [Patch(facecolor="#e8f2fd", label="主样本（全字段）"),
               Patch(facecolor="#fdece3", label="价格扩展段（仅 SP500）")]
    ax1.legend(handles=handles, loc="upper left", ncol=2)

    pe = feat["PE10"].dropna()
    ax2.plot(pe.index, pe.values, color=ORANGE, lw=1.2)
    mean_pe = pe.mean()
    ax2.axhline(mean_pe, color=INK2, lw=1.1, ls=(0, (5, 3)))
    ax2.text(pd.Timestamp("1881-06-01"), mean_pe + 1.2, f"长期均值 {mean_pe:.1f}",
             fontsize=8.8, color=INK2)
    hi = pe.idxmax()
    ax2.annotate(f"峰值 {pe.max():.1f}（{hi.strftime('%Y-%m')}）",
                 xy=(hi, pe.max()), xytext=(pd.Timestamp("1972-01-01"), 41.5),
                 fontsize=8.8, color=INK,
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    lo = pe.idxmin()
    ax2.annotate(f"低点 {pe.min():.1f}（{lo.strftime('%Y-%m')}）",
                 xy=(lo, pe.min()), xytext=(pd.Timestamp("1905-01-01"), 7.2),
                 fontsize=8.8, color=INK,
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax2.set_ylabel("PE10（倍）")
    _clean(ax2)
    ax2.set_xlim(pd.Timestamp("1871-01-01"), pd.Timestamp("2026-12-31"))
    ax2.xaxis.set_major_locator(mdates.YearLocator(20, month=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.text(0.01, 0.005, "数据来源：Shiller 月度数据集；1871-01 至 1880-12 的 PE10 为缺失占位，不计入曲线。",
             fontsize=8.4, color=INK2)
    return _save(fig, "fig02_price_pe10_history.png")


def plot_returns(feat: pd.DataFrame):
    setup_style()
    s = feat.loc["1871-02-01":"2023-06-01", "ret_1m"].dropna() * 100
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.8, 5.2), gridspec_kw={"width_ratios": [2.15, 1], "wspace": 0.28}
    )
    ax1.plot(s.index, s.values, color=BLUE, lw=0.7, alpha=0.9)
    ax1.axhline(0, color=AXIS, lw=0.8)
    _clean(ax1)
    _title(ax1, "月度对数收益的时间序列（1871-02 至 2023-06）",
           "波动聚集与极端月份：1929、1932、2008、2020")
    events = [
        ("1929-11-01", "1929-11\n−26.5%", "1874-01-01", -26.5),
        ("1932-08-01", "1932-08\n+50.3%", "1946-01-01", 35.0),
        ("2008-10-01", "2008-10\n−20.4%", "1991-01-01", -26.5),
        ("2020-03-01", "2020-03\n−19.1%", "2010-01-01", 20.0),
    ]
    for d, label, tx, ty in events:
        d = pd.Timestamp(d)
        y = s.loc[d]
        ax1.annotate(label, xy=(d, y), xytext=(pd.Timestamp(tx), ty), textcoords="data",
                     fontsize=8.2, color=INK, ha="left", va="center",
                     arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
    ax1.set_ylabel("月度对数收益（%）")
    ax1.set_ylim(-32, 44)
    ax1.set_xlim(pd.Timestamp("1871-01-01"), pd.Timestamp("2023-12-31"))
    ax1.xaxis.set_major_locator(mdates.YearLocator(20, month=1))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    ax2.hist(s.values, bins=56, color="#9dc8f7", edgecolor="white", linewidth=0.5)
    ax2.axvline(0, color=AXIS, lw=0.8)
    ax2.axvline(s.mean(), color=INK2, lw=1.1, ls=(0, (5, 3)))
    ax2.text(s.mean() + 0.5, ax2.get_ylim()[1] * 0.93, f"均值 {s.mean():.2f}%",
             fontsize=8.6, color=INK2)
    _clean(ax2)
    _title(ax2, "收益分布",
           f"标准差 {s.std(ddof=1):.2f}%；偏度 {s.skew():.2f}，峰度 {s.kurt():.2f}")
    ax2.set_xlabel("月度对数收益（%）")
    ax2.set_ylabel("月份数")
    fig.text(0.01, 0.005, "数据来源：Shiller 月度数据集。SP500 为月内日均价，月度收益存在机械平滑，后文作为重要局限讨论。",
             fontsize=8.4, color=INK2)
    return _save(fig, "fig03_return_distribution.png")


def plot_macro(feat: pd.DataFrame):
    setup_style()
    d = feat.loc["1871-01-01":"2023-06-01"]
    fig, axes = plt.subplots(3, 1, figsize=(11.8, 7.6), sharex=True,
                             gridspec_kw={"hspace": 0.34})
    ax = axes[0]
    ax.plot(d.index, d["cpi_yoy"], color=BLUE, lw=1.0)
    ax.axhline(0, color=AXIS, lw=0.8)
    _clean(ax)
    _title(ax, "通胀：CPI 同比（%）", "战前通缩、1970 年代滞胀与 2021–2022 再通胀")
    ax.set_ylabel("同比（%）")

    ax = axes[1]
    ax.plot(d.index, d["long_rate"], color=BLUE, lw=1.1, label="10 年期长利率")
    ax.plot(d.index, d["real_rate"], color=ORANGE, lw=1.1, label="实际利率（名义 − CPI 同比）")
    ax.axhline(0, color=AXIS, lw=0.8)
    _clean(ax)
    ax.legend(loc="upper right", ncol=2)
    _title(ax, "利率：名义长利率与实际利率（%）")
    ax.set_ylabel("（%）")

    ax = axes[2]
    ax.plot(d.index, d["dividend_yield"] * 100, color=BLUE, lw=1.1, label="股息率")
    ax.plot(d.index, d["earnings_yield"] * 100, color=ORANGE, lw=1.1, label="盈利收益率（1/PE10）")
    _clean(ax)
    ax.legend(loc="upper right", ncol=2)
    _title(ax, "估值收益：股息率与周期调整盈利收益率（%）")
    ax.set_ylabel("（%）")
    ax.set_xlim(pd.Timestamp("1871-01-01"), pd.Timestamp("2023-12-31"))
    ax.xaxis.set_major_locator(mdates.YearLocator(20, month=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.text(0.01, 0.005, "数据来源：Shiller 月度数据集；实线为月度值，未做额外平滑。", fontsize=8.4, color=INK2)
    return _save(fig, "fig04_macro_trends.png")


# ---------------------------------------------------------------------------
# 特征相关性与时间切分
# ---------------------------------------------------------------------------
def plot_feature_corr(corr_df: pd.DataFrame):
    setup_style()
    d = corr_df.sort_values("Spearman", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.8, 8.4))
    y = np.arange(len(d))
    h = 0.34
    ax.barh(y + h / 2 + 0.02, d["Pearson"], height=h, color=BLUE, label="Pearson 线性相关")
    ax.barh(y - h / 2 - 0.02, d["Spearman"], height=h, color=ORANGE, label="Spearman 秩相关")
    ax.axvline(0, color=AXIS, lw=0.8)
    _clean(ax, xgrid=True, ygrid=False)
    ax.grid(axis="y", visible=False)
    for i, v in enumerate(d["Spearman"]):
        ax.text(v + (0.008 if v >= 0 else -0.008), i - h / 2 - 0.02, f"{v:+.2f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8.2, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(d["中文名"], fontsize=9.2)
    ax.set_xlabel("与未来一期对数收益的相关系数")
    ax.set_xlim(-0.18, 0.36)
    ax.legend(loc="lower right")
    _title(ax, "单变量相关性：短期动量最强，估值与宏观较弱",
           "主样本 1881-01–2023-06，n=1710；相关系数只描述同期关系，不代表因果或样本外预测力")
    fig.text(0.01, 0.005, "注：1 月收益与下月收益的相关系数主要来自 SP500 月均价造成的机械平滑，详见局限性。",
             fontsize=8.2, color=INK2)
    return _save(fig, "fig05_feature_target_corr.png")


def plot_split_timeline(train, val, test):
    setup_style()
    fig, ax = plt.subplots(figsize=(11.8, 4.7))
    date = mdates.date2num
    h = 0.62

    def seg(s, color, y, label=None, text_color="white"):
        a, b = date(s.index.min()), date(s.index.max())
        ax.broken_barh([(a, b - a)], (y - h / 2, h), facecolors=color, edgecolor="white", linewidth=1.2)
        if label:
            ax.text((a + b) / 2, y, label, ha="center", va="center", fontsize=8.8, color=text_color)

    seg(train, BLUE, 5, "训练集  1197 月\n1881-01 – 1980-09")
    seg(val, ORANGE, 5, "验证集 256 月\n1980-10 – 2002-01")
    seg(test, AQUA, 5, "测试集 257 月\n2002-02 – 2023-06", text_color="#0b0b0b")

    # 扩展窗口示例
    for i, year in enumerate([2002, 2010, 2018, 2023]):
        y = 4 - i * 1.05
        end_train = pd.Timestamp(f"{year - 1}-12-01")
        a, b = date(pd.Timestamp("1881-01-01")), date(end_train)
        ax.broken_barh([(a, b - a)], (y - h / 2, h), facecolors="#b6d5f8",
                       edgecolor="white", linewidth=1.0)
        first_month = pd.Timestamp(f"{year}-01-01")
        if year == 2002:
            first_month = pd.Timestamp("2002-02-01")
        end_pred = pd.Timestamp(f"{year}-12-01")
        if year == 2023:
            end_pred = test.index.max()
        c, d = date(first_month), date(end_pred)
        ax.broken_barh([(c, max(d - c, 150))], (y - h / 2, h), facecolors=ORANGE,
                       edgecolor="white", linewidth=1.0)
        ax.text(c - 35, y, f"预测 {year}", fontsize=8.4,
                color=INK, va="center", ha="right")

    ax.set_yticks([5, 4, 3, 2, 1])
    ax.set_yticklabels(["固定切分", "walk-forward\n示例 2002", "示例 2010", "示例 2018", "示例 2023"], fontsize=8.8)
    ax.set_ylim(1 - 0.7, 5 + 0.9)
    ax.set_xlim(pd.Timestamp("1881-01-01"), pd.Timestamp("2024-06-01"))
    ax.xaxis.set_major_locator(mdates.YearLocator(20, month=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _clean(ax, xgrid=True, ygrid=False)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    _title(ax, "时间切分与扩展窗口验证（walk-forward）",
           "上：固定 70/15/15；下：测试期内按自然年重训，训练集只含该年首个预测月之前已实现标签的样本")
    handles = [Patch(facecolor=BLUE, label="训练集"), Patch(facecolor=ORANGE, label="验证集 / 预测年份"),
               Patch(facecolor=AQUA, label="测试集"), Patch(facecolor="#b6d5f8", label="每年重训所用历史")]
    ax.legend(handles=handles, loc="lower right", ncol=4, fontsize=8.4, bbox_to_anchor=(1.0, -0.24))
    return _save(fig, "fig06_split_walkforward.png")


# ---------------------------------------------------------------------------
# 模型对比
# ---------------------------------------------------------------------------
def plot_model_comparison(clf_wf: pd.DataFrame, reg_wf: pd.DataFrame, test_up_rate: float):
    setup_style()
    fs_order = ["price", "price_val", "full"]
    fs_labels = ["仅价格 (8)", "价格+估值 (12)", "全量 (18)"]
    clf_models = [("Logistic", "逻辑回归"), ("RandomForest", "随机森林"), ("HistGBDT", "HistGBDT")]
    reg_models = [("Ridge", "岭回归"), ("RandomForest", "随机森林"), ("HistGBDT", "HistGBDT")]
    model_colors = {"Logistic": BLUE, "Ridge": BLUE, "RandomForest": ORANGE, "HistGBDT": AQUA}

    def get(df, fs, model, col):
        row = df[(df["特征集"] == fs) & (df["模型"] == model)]
        return float(row[col].iloc[0]) if len(row) else np.nan

    def base_val(df, name, col):
        row = df[(df["特征集"] == "none") & (df["模型"] == name)]
        return float(row[col].iloc[0]) if len(row) else np.nan

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.0),
                             gridspec_kw={"hspace": 0.48, "wspace": 0.22})
    panels = [
        (axes[0, 0], clf_wf, clf_models, "AUC", "分类：AUC", 0.5, "AUC", "{:.3f}",
         "虚线：随机排序基线 0.500", (0.44, 0.635)),
        (axes[0, 1], clf_wf, clf_models, "Accuracy", "分类：方向准确率", test_up_rate,
         "准确率（%）", "{:.1f}%", f"虚线：永远看涨基线 {test_up_rate * 100:.1f}%", (55, 70)),
        (axes[1, 0], reg_wf, reg_models, "IC_Spearman", "回归：Spearman IC", 0.0,
         "Spearman IC", "{:.3f}", "虚线：零相关基线 0", (-0.02, 0.20)),
        (axes[1, 1], reg_wf, reg_models, "RMSE", "回归：RMSE（越低越好）", base_val(reg_wf, "Zero", "RMSE"),
         "RMSE", "{:.4f}", f"虚线：零收益基线 {base_val(reg_wf, 'Zero', 'RMSE'):.4f}", (0.0365, 0.0402)),
    ]
    for ax, df, models, col, title, baseline, ylab, fmt, blabel, ylim in panels:
        _clean(ax)
        for gi, fs in enumerate(fs_order):
            vals = [get(df, fs, m, col) for m, _ in models]
            vals_plot = [v * 100 for v in vals] if col == "Accuracy" else vals
            xs = gi + np.array([-0.27, 0.0, 0.27])
            for xi, v, (mk, _) in zip(xs, vals_plot, models):
                ax.scatter(xi, v, s=66, color=model_colors[mk], edgecolor="white",
                           linewidth=1.5, zorder=5)
                ax.annotate(fmt.format(v), (xi, v), xytext=(0, 8), textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.6, color=INK, zorder=6,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
        b = baseline * 100 if col == "Accuracy" else baseline
        ax.axhline(b, color=INK2, lw=1.1, ls=(0, (5, 3)), zorder=2)
        ax.text(0.985, 0.975, blabel, transform=ax.transAxes, ha="right", va="top",
                fontsize=8.2, color=INK2, zorder=7)
        ax.set_xticks(range(3))
        ax.set_xticklabels(fs_labels, fontsize=9)
        ax.set_xlim(-0.55, 2.55)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylab)
        _title(ax, title)
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=model_colors[m],
                      markeredgecolor="white", markersize=8, label=lab) for m, lab in clf_models]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.985))
    fig.text(0.01, 0.005, "扩展窗口 walk-forward 测试集（257 个月）；每个点为一个模型×特征集组合，虚线为对应基线。",
             fontsize=8.3, color=INK2)
    return _save(fig, "fig07_model_comparison.png")


# ---------------------------------------------------------------------------
# 回测与诊断
# ---------------------------------------------------------------------------
def _with_initial(strat: pd.DataFrame, col: str, init: float = 1.0):
    d = pd.concat([
        pd.DataFrame({"date": [strat["signal_date"].iloc[0]], col: [init]}),
        pd.DataFrame({"date": strat["realize_date"], col: strat[col]}),
    ], ignore_index=True)
    return d


def plot_backtest(strategies: dict):
    """strategies: {label: (strat_df, color)}。"""
    setup_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 7.2), sharex=True,
                                    gridspec_kw={"height_ratios": [1.7, 1], "hspace": 0.22})
    for label, (strat, color) in strategies.items():
        eq = _with_initial(strat, "equity")
        ax1.plot(eq["date"], eq["equity"], color=color, lw=1.8, label=label)
        last = eq.iloc[-1]
        ax1.text(last["date"] + pd.DateOffset(days=45), last["equity"],
                 f"{last['equity']:.2f}×", fontsize=8.8, color=INK, va="center")
        dd = _with_initial(strat, "drawdown", init=0.0)
        ax2.plot(dd["date"], dd["drawdown"] * 100, color=color, lw=1.3, label=label)
    ax1.axhline(1.0, color=AXIS, lw=0.8)
    _clean(ax1)
    _title(ax1, "长期持有 / 择时策略净值（walk-forward 测试期，10bp 换仓成本）",
           "信号在 t 月末形成，持有期为 t → t+1；初始净值 1.0")
    ax1.set_ylabel("累计净值（倍）")
    ax1.set_xlim(pd.Timestamp("2002-01-15"), pd.Timestamp("2025-03-31"))
    ax1.legend(loc="upper left")

    ax2.axhline(0, color=AXIS, lw=0.8)
    _clean(ax2)
    ax2.set_ylabel("回撤（%）")
    ax2.set_xlabel("收益实现月末")
    ax2.xaxis.set_major_locator(mdates.YearLocator(2, month=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.text(0.01, 0.005, "注：SP500 为月均价、不含股息；现金收益按 0。基准与策略同区间、同为价格收益。",
             fontsize=8.3, color=INK2)
    return _save(fig, "fig08_backtest_equity.png")


def plot_hit_rate(hit_df: pd.DataFrame, model_label: str):
    setup_style()
    d = hit_df.dropna()
    fig, ax = plt.subplots(figsize=(11.8, 4.2))
    ax.plot(d["date"], d["model_hit"] * 100, color=BLUE, lw=1.5, label=model_label)
    ax.plot(d["date"], d["base_hit"] * 100, color=ORANGE, lw=1.5, label="永远看涨基线")
    ax.axhline(50, color=INK2, lw=1.0, ls=(0, (5, 3)))
    ax.text(pd.Timestamp("2002-06-01"), 52.0, "50%", fontsize=8.4, color=INK2, ha="left")
    _clean(ax)
    _title(ax, "滚动 12 个月方向命中率：模型未稳定跑赢“永远看涨”",
           "walk-forward 测试期 2002-02 至 2023-06；逐月滚动窗口")
    ax.set_ylabel("命中率（%）")
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.legend(loc="lower left", ncol=2)
    ax.set_xlim(pd.Timestamp("2002-01-01"), pd.Timestamp("2023-09-30"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2, month=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return _save(fig, "fig09_rolling_hit_rate.png")


def plot_classifier_diag(pred_clf: pd.DataFrame):
    setup_style()
    g = pred_clf.sort_values("date")
    y = g["target_dir"].to_numpy()
    p = g["pred"].to_numpy()
    pred = (p >= 0.5).astype(int)
    cm = np.array([[np.sum((y == 0) & (pred == 0)), np.sum((y == 0) & (pred == 1))],
                   [np.sum((y == 1) & (pred == 0)), np.sum((y == 1) & (pred == 1))]])
    row_sum = cm.sum(axis=1, keepdims=True)
    rate = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=float), where=row_sum > 0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8),
                                   gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.28})
    cmap = LinearSegmentedColormap.from_list(
        "blue_seq", ["#f7fafd", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
    im = ax1.imshow(rate, cmap=cmap, vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            txt = f"{cm[i, j]} 月\n({rate[i, j] * 100:.1f}%)"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=10,
                     color="white" if rate[i, j] > 0.55 else INK)
    ax1.set_xticks([0, 1]); ax1.set_xticklabels(["预测跌", "预测涨"])
    ax1.set_yticks([0, 1]); ax1.set_yticklabels(["实际跌", "实际涨"])
    ax1.grid(False)
    for sp in ax1.spines.values():
        sp.set_visible(False)
    ax1.tick_params(length=0)
    _title(ax1, "混淆矩阵（行内占比）", "walk-forward 测试期，共 257 个月")
    cb = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.set_label("行内占比", fontsize=8.6)

    up = p[y == 1]; down = p[y == 0]
    bins = np.linspace(min(p.min(), 0.25), max(p.max(), 0.85), 34)
    ax2.hist(up, bins=bins, density=True, color=BLUE, alpha=0.18)
    ax2.hist(down, bins=bins, density=True, color=ORANGE, alpha=0.18)
    ax2.hist(up, bins=bins, density=True, histtype="step", color=BLUE, lw=1.6, label="实际上涨")
    ax2.hist(down, bins=bins, density=True, histtype="step", color=ORANGE, lw=1.6, label="实际下跌")
    ax2.axvline(0.5, color=INK2, lw=1.1, ls=(0, (5, 3)))
    ax2.text(0.505, ax2.get_ylim()[1] * 0.95, "阈值 0.5", fontsize=8.4, color=INK2)
    _clean(ax2)
    _title(ax2, "预测上涨概率的分布", "两类分布高度重叠：区分能力有限")
    ax2.set_xlabel("预测上涨概率")
    ax2.set_ylabel("密度")
    ax2.legend(loc="upper left", ncol=2)
    return _save(fig, "fig10_classifier_diagnostics.png")


def plot_importance(coef_df: pd.DataFrame, perm_df: pd.DataFrame):
    setup_style()
    c = coef_df.sort_values("标准化系数", ascending=True).reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 7.8),
                                   gridspec_kw={"width_ratios": [1, 1], "wspace": 0.55})
    colors = [BLUE if v >= 0 else RED for v in c["标准化系数"]]
    ax1.barh(np.arange(len(c)), c["标准化系数"], color=colors, height=0.62)
    ax1.axvline(0, color=AXIS, lw=0.8)
    for i, v in enumerate(c["标准化系数"]):
        ax1.text(v + (0.006 if v >= 0 else -0.006), i, f"{v:+.2f}", va="center",
                 ha="left" if v >= 0 else "right", fontsize=7.6, color=INK)
    ax1.set_yticks(np.arange(len(c)))
    ax1.set_yticklabels(c["特征中文"], fontsize=8.8)
    ax1.set_xlabel("标准化系数（逻辑回归，全量特征）")
    xmax = max(abs(c["标准化系数"])) * 1.35
    ax1.set_xlim(-xmax, xmax)
    _clean(ax1, xgrid=True, ygrid=False)
    ax1.grid(axis="y", visible=False)
    _title(ax1, "线性视角：逻辑回归标准化系数", "蓝=推高上涨概率；红=压低；训练集拟合")
    ax1.set_ylim(-0.7, len(c) - 0.3)

    p = perm_df.sort_values("重要性", ascending=True).reset_index(drop=True)
    pcolors = [BLUE if v >= 0 else RED for v in p["重要性"]]
    ax2.barh(np.arange(len(p)), p["重要性"], color=pcolors, height=0.62)
    ax2.axvline(0, color=AXIS, lw=0.8)
    for i, v in enumerate(p["重要性"]):
        ax2.text(v + (0.0012 if v >= 0 else -0.0012), i, f"{v:.4f}", va="center",
                 ha="left" if v >= 0 else "right", fontsize=7.4, color=INK)
    ax2.set_yticks(np.arange(len(p)))
    ax2.set_yticklabels(p["特征中文"], fontsize=8.8)
    ax2.set_xlabel("验证集 AUC 变化（置换后；正=有贡献）")
    lo = min(p["重要性"].min() * 1.55, -0.011)
    hi = max(p["重要性"].max() * 1.18, 0.01)
    ax2.set_xlim(lo, hi)
    _clean(ax2, xgrid=True, ygrid=False)
    ax2.grid(axis="y", visible=False)
    _title(ax2, "非线性视角：随机森林置换重要性",
           "全量特征，验证集 n=256，10 次重复；蓝=正贡献，红=负贡献（共线性所致）")
    ax2.set_ylim(-0.7, len(p) - 0.3)
    fig.text(0.01, 0.005, "注：重要性基于验证集，未使用测试集；共线性会使置换重要性分散，解释时需结合线性系数与 VIF。",
             fontsize=8.2, color=INK2)
    return _save(fig, "fig11_feature_importance.png")


# ---------------------------------------------------------------------------
# 价格扩展段
# ---------------------------------------------------------------------------
def plot_extension(feat: pd.DataFrame, ext_pred: pd.DataFrame, ext_strat: pd.DataFrame,
                   model_label: str, ext_stats: dict):
    setup_style()
    price = feat.loc["2023-01-01":"2026-08-01", "SP500"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9),
                                   gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.26})
    ax1.axvspan(pd.Timestamp("2023-10-01"), pd.Timestamp("2026-08-01"),
                color="#fdece3", zorder=0)
    ax1.plot(price.index, price.values, color=BLUE, lw=1.7, zorder=2)
    p = ext_pred.sort_values("date")
    up = p[p["pred_class"] == 1]
    dn = p[p["pred_class"] == 0]
    ax1.scatter(up["date"], price.reindex(up["date"]).values, s=26, color=AQUA,
                edgecolor="white", linewidth=0.8, zorder=4, label="预测涨（做多）")
    ax1.scatter(dn["date"], price.reindex(dn["date"]).values, s=34, marker="v", color=RED,
                edgecolor="white", linewidth=0.8, zorder=5, label="预测跌（空仓）")
    _clean(ax1)
    _title(ax1, "价格扩展段：SP500 与模型信号",
           "2023-10 至 2026-08（34 个可评估月）；模型仅使用 8 个价格特征")
    ax1.set_ylabel("SP500")
    ax1.legend(loc="upper left", ncol=2)
    ax1.set_xlim(pd.Timestamp("2023-01-01"), pd.Timestamp("2026-12-31"))
    ax1.xaxis.set_major_locator(mdates.YearLocator(1, month=1))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    strat = ext_strat
    bh = _with_initial(strat.rename(columns={"bench_equity": "bench"}), "bench")
    st = _with_initial(strat, "equity")
    ax2.plot(bh["date"], bh["bench"], color=BLUE, lw=1.7, label="买入持有")
    ax2.plot(st["date"], st["equity"], color=ORANGE, lw=1.7, label=model_label)
    ax2.text(bh["date"].iloc[-1] + pd.DateOffset(days=20), bh["bench"].iloc[-1],
             f"{bh['bench'].iloc[-1]:.2f}×", fontsize=8.6, color=INK, va="center")
    ax2.text(st["date"].iloc[-1] + pd.DateOffset(days=20), st["equity"].iloc[-1],
             f"{st['equity'].iloc[-1]:.2f}×", fontsize=8.6, color=INK, va="center")
    ax2.axhline(1.0, color=AXIS, lw=0.8)
    _clean(ax2)
    _title(ax2, "扩展段累计净值", "同区间、10bp 换仓成本；样本小，仅作观察")
    ax2.set_ylabel("累计净值（倍）")
    ax2.legend(loc="upper left")
    ax2.set_xlim(pd.Timestamp("2023-09-01"), pd.Timestamp("2027-02-28"))
    ax2.xaxis.set_major_locator(mdates.YearLocator(1, month=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.text(0.01, 0.005,
             f"扩展段：命中率 {ext_stats['Accuracy'] * 100:.1f}%、AUC {ext_stats['AUC']:.3f}（n=34）；"
             "仅价格特征；训练于 1881-01–2023-06 全主样本。",
             fontsize=8.2, color=INK2)
    return _save(fig, "fig12_price_extension.png")
