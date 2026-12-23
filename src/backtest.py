"""简易 long-cash 策略回测与风险收益指标。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import COST_GRID, SWITCH_COST


def drawdown_series(returns: pd.Series) -> pd.Series:
    """由月度收益序列计算回撤序列（≤0）。"""
    eq = (1.0 + returns.fillna(0.0)).cumprod()
    return eq / eq.cummax() - 1.0


def return_metrics(returns: pd.Series, positions: pd.Series | None = None,
                   switches: pd.Series | None = None, cost: float = 0.0) -> dict:
    """由月度收益与仓位计算风险收益指标。"""
    r = np.asarray(returns, dtype=float)
    n = len(r)
    eq = np.cumprod(1.0 + r)
    total = float(eq[-1] - 1.0) if n else np.nan
    cagr = float(eq[-1] ** (12.0 / n) - 1.0) if n else np.nan
    std = float(np.std(r, ddof=1)) if n > 1 else np.nan
    ann_vol = float(std * np.sqrt(12)) if n > 1 else np.nan
    sharpe = float(np.mean(r) / std * np.sqrt(12)) if (n > 1 and std > 0) else np.nan
    peak = np.maximum.accumulate(eq)
    mdd = float(np.min(eq / peak - 1.0)) if n else np.nan
    calmar = float(cagr / abs(mdd)) if (n and mdd < 0) else np.nan
    invested_mask = np.asarray(positions) > 0 if positions is not None else np.ones(n, dtype=bool)
    inv = r[invested_mask]
    return {
        "月数": n,
        "累计收益": total,
        "年化收益(CAGR)": cagr,
        "年化波动": ann_vol,
        "Sharpe": sharpe,
        "最大回撤": mdd,
        "Calmar": calmar,
        "月胜率": float(np.mean(r > 0)) if n else np.nan,
        "持仓月胜率": float(np.mean(inv > 0)) if len(inv) else np.nan,
        "持仓比例": float(np.mean(np.asarray(positions) > 0)) if positions is not None else 1.0,
        "换仓次数": int(np.sum(switches)) if switches is not None else 0,
        "累计成本": float(np.sum(switches) * cost) if switches is not None else 0.0,
    }


def build_strategy(pred_sub: pd.DataFrame, cost: float = SWITCH_COST) -> pd.DataFrame:
    """把一组预测转为 long-cash 策略收益序列。

    参数
    ----
    pred_sub : 单组预测（同一 task/feature_set/model），需含 date、pred_class、target_simple。
    cost : 每次换仓成本（小数，0.001 = 10bp）。

    信号在 t 月末形成，收益在 t → t+1 实现；首月默认前一日空仓。
    """
    g = pred_sub.sort_values("date").reset_index(drop=True)
    pos = g["pred_class"].astype(float)
    prev = pos.shift(1).fillna(0.0)
    switch = (pos != prev).astype(float)
    strategy_ret = pos * g["target_simple"].astype(float) - cost * switch
    out = pd.DataFrame({
        "signal_date": g["date"],
        "realize_date": g["date"] + pd.DateOffset(months=1),
        "position": pos,
        "switch": switch,
        "strategy_ret": strategy_ret,
        "bench_ret": g["target_simple"].astype(float),
        "pred": g["pred"],
        "pred_class": g["pred_class"],
        "target_log": g["target_log"],
        "target_dir": g["target_dir"],
    })
    out["equity"] = (1.0 + out["strategy_ret"]).cumprod()
    out["bench_equity"] = (1.0 + out["bench_ret"]).cumprod()
    out["drawdown"] = out["equity"] / out["equity"].cummax() - 1.0
    out["bench_drawdown"] = out["bench_equity"] / out["bench_equity"].cummax() - 1.0
    return out


def strategy_summary(strat: pd.DataFrame, cost: float = SWITCH_COST) -> dict:
    """策略指标：净收益（含成本）。"""
    return return_metrics(strat["strategy_ret"], strat["position"], strat["switch"], cost)


def buy_hold_summary(strat: pd.DataFrame) -> dict:
    """买入持有基准指标（同区间，无交易成本）。"""
    return return_metrics(strat["bench_ret"])


def cost_sensitivity(pred_sub: pd.DataFrame) -> pd.DataFrame:
    """对同一组信号，遍历换仓成本。"""
    rows = []
    for c in COST_GRID:
        strat = build_strategy(pred_sub, cost=c)
        m = strategy_summary(strat, cost=c)
        rows.append({"换仓成本(bp)": round(c * 10000, 1), **m})
    return pd.DataFrame(rows)


def rolling_hit_rate(pred_wf: pd.DataFrame, model_sub: pd.DataFrame,
                     baseline_sub: pd.DataFrame, window: int = 12) -> pd.DataFrame:
    """滚动 12 个月方向命中率：模型 vs 永远看涨基线。"""
    a = model_sub.sort_values("date").set_index("date")
    b = baseline_sub.sort_values("date").set_index("date")
    hit_model = (a["pred_class"] == a["target_dir"]).astype(float)
    hit_base = (b["pred_class"].reindex(a.index) == b["target_dir"].reindex(a.index)).astype(float)
    return pd.DataFrame({
        "date": a.index,
        "model_hit": hit_model.rolling(window, min_periods=window).mean().to_numpy(),
        "base_hit": hit_base.rolling(window, min_periods=window).mean().to_numpy(),
    })
