"""v2 图表：阈值选择、v2 回测对比、回归候选对比。"""
from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.config import FIG_DIR, PALETTE
from src.plotting import _clean, _title, _save, setup_style, _with_initial

COL = PALETTE
INK, INK2, AXIS, GRID = COL["ink"], COL["ink2"], COL["axis"], COL["grid"]
BLUE, ORANGE, AQUA, RED, VIOLET = COL["blue"], COL["orange"], COL["aqua"], COL["red"], COL["violet"]


def plot_v2_threshold(val_tab: pd.DataFrame, choices: dict):
    """两面板：验证集 Accuracy / BalancedAccuracy 随阈值变化；标出 static 与 val-WF 选点。"""
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), gridspec_kw={"wspace": 0.22})
    labels = {"static_val": "静态验证（train→val）", "val_wf": "验证期 walk-forward"}
    colors = {"static_val": BLUE, "val_wf": ORANGE}
    for ax, metric, title in [(axes[0], "accuracy", "验证集 Accuracy"), (axes[1], "balanced_accuracy", "验证集 Balanced Accuracy")]:
        for proto in ["static_val", "val_wf"]:
            d = val_tab[val_tab["protocol"] == proto].sort_values("threshold")
            ax.plot(d["threshold"], d[metric] * 100, color=colors[proto], lw=1.7, label=labels[proto])
        for key, proto, col in [("static_val_bacc", "static_val", BLUE), ("val_wf_bacc", "val_wf", ORANGE)]:
            t = choices[key]
            d = val_tab[(val_tab["protocol"] == proto) & (np.isclose(val_tab["threshold"], t))]
            if len(d):
                y = float(d[metric].iloc[0]) * 100
                ax.scatter([t], [y], s=46, color=col, edgecolor="white", linewidth=1.2, zorder=5)
                ax.annotate(f"{t:.3f}\n{y:.1f}%", (t, y), xytext=(6, 8 if proto == "static_val" else -24),
                            textcoords="offset points", fontsize=8.4, color=INK,
                            arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7))
        ax.set_xlabel("上涨概率阈值")
        ax.set_ylabel(f"{title}（%）")
        _clean(ax)
        _title(ax, title)
    axes[0].legend(loc="lower left", fontsize=8.6)
    fig.text(0.5, -0.04,
             "圆点为 Balanced Accuracy 选出的阈值：静态验证 0.450；验证期 walk-forward 0.525。两协议选点不同 → 阈值绝对水平对验证协议敏感。",
             ha="center", fontsize=8.6, color=INK2)
    return _save(fig, "fig13_v2_threshold_selection.png")


def plot_v2_backtest(dates, r_price, strategies: dict, primary_label: str):
    """v2 回测：B&H / v1@0.5 / v2 full3@阈值 的净值与回撤。"""
    setup_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 7.0), sharex=True,
                                    gridspec_kw={"height_ratios": [1.7, 1], "hspace": 0.22})
    spec = [
        ("买入持有", strategies["买入持有"]["pos"], BLUE),
        ("v1 基线：全量·Logistic@0.5", strategies["v1 基线：全量·Logistic@0.5"]["pos"], ORANGE),
        (primary_label, strategies[primary_label]["pos"], AQUA),
    ]
    dates = pd.DatetimeIndex(dates)
    x0 = dates[0]
    for label, pos, color in spec:
        pos = np.asarray(pos, dtype=float)
        r = np.asarray(r_price, dtype=float)
        prev = np.concatenate([[0.0], pos[:-1]])
        sw = np.abs(pos - prev)
        ret = pos * r - 0.001 * sw
        eq = np.concatenate([[1.0], np.cumprod(1 + ret)])
        xs = pd.DatetimeIndex([x0 - pd.DateOffset(months=1)]).append(dates + pd.DateOffset(months=1))
        dd = eq / np.maximum.accumulate(eq) - 1.0
        ax1.plot(xs, eq, color=color, lw=1.8, label=label)
        ax1.text(xs[-1] + pd.DateOffset(days=45), eq[-1], f"{eq[-1]:.2f}×", fontsize=8.8, color=INK, va="center")
        ax2.plot(xs, dd * 100, color=color, lw=1.3, label=label)
    ax1.axhline(1.0, color=AXIS, lw=0.8)
    _clean(ax1)
    _title(ax1, "v1 → v2：full3 集成 + 验证集阈值（walk-forward 测试期，10bp 成本）",
           "信号在 t 月末形成，持有期 t → t+1；初始净值 1.0；v2 主策略与 v1 基线同区间")
    ax1.set_ylabel("累计净值（倍）")
    ax1.set_xlim(pd.Timestamp("2002-01-15"), pd.Timestamp("2025-03-31"))
    ax1.legend(loc="upper left")
    ax2.axhline(0, color=AXIS, lw=0.8)
    _clean(ax2)
    ax2.set_ylabel("回撤（%）")
    ax2.set_xlabel("收益实现月末")
    ax2.xaxis.set_major_locator(mdates.YearLocator(2, month=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.text(0.01, 0.005, "注：SP500 月均价、价格收益、不含股息；现金收益 0。v2 主策略阈值由静态验证 BalancedAcc 选出（0.45）。",
             fontsize=8.3, color=INK2)
    return _save(fig, "fig14_v2_backtest.png")


def plot_v2_regression(reg_tab: pd.DataFrame):
    """回归候选：val（静态验证）与 WF 测试的 R² / IC_Spearman / RMSE。"""
    setup_style()
    keys = ["v1_price_Ridge", "v1_price_HistGBDT", "price_macro_Ridge", "price_Huber", "full_Huber", "price_macro_Huber", "MA1_benchmark"]
    d = reg_tab[reg_tab["候选"].isin(keys)].copy()
    order = [k for k in keys if k in set(d["候选"])]
    d["order"] = d["候选"].map({k: i for i, k in enumerate(order)})
    d = d.sort_values("order", ascending=False).reset_index(drop=True)
    labels = d["名称"].tolist()
    y = np.arange(len(d))
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 5.0), gridspec_kw={"wspace": 0.52})
    specs = [
        ("R2", "R²（越大越好）", "{:.3f}", (-0.07, 0.12)),
        ("IC_Spearman", "Spearman IC（越大越好）", "{:.3f}", (0.08, 0.29)),
        ("RMSE", "RMSE（越小越好）", "{:.4f}", (0.0365, 0.0400)),
    ]
    for ax, (col, title, fmt, xlim) in zip(axes, specs):
        vcol = f"val_{col}"
        tcol = f"wf_test_{col}"
        for i in range(len(d)):
            v, t = float(d.loc[i, vcol]), float(d.loc[i, tcol])
            ax.plot([v, t], [i, i], color="#d9d9d9", lw=1.2, zorder=1)
            ax.scatter([v], [i], s=48, color=BLUE, edgecolor="white", linewidth=1.2, zorder=4)
            ax.scatter([t], [i], s=48, color=ORANGE, edgecolor="white", linewidth=1.2, zorder=4)
            ax.annotate(fmt.format(t), (t, i), xytext=(0, 8), textcoords="offset points",
                        fontsize=7.2, ha="center", color=INK, zorder=5)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if col == "R2" else [""] * len(labels), fontsize=8.6)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.6, len(d) - 0.35)
        _clean(ax, xgrid=True, ygrid=False)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(title, fontsize=9.2)
        ax.set_title(title.split("（")[0], loc="left", fontsize=11.0, pad=8)
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor="white", markersize=8, label="验证集（1980-10–2002-01）"),
               Line2D([0], [0], marker="o", color="none", markerfacecolor=ORANGE, markeredgecolor="white", markersize=8, label="WF 测试（2002-02–2023-06）")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.985), fontsize=8.8)
    fig.text(0.01, 0.005, "注：点旁数字为 WF 测试值；MA(1) 为无拟合理论基准；v1_price_HistGBDT 为 v1 val 最优但 WF 失效。",
             fontsize=8.2, color=INK2)
    return _save(fig, "fig15_v2_regression_candidates.png")
