"""v2 特征扩展：price_macro（11 特征）与因果 MA(1) 基准。

只追加在 v1 特征基础上的 3 个严格因果特征：
- cpi_rz：CPI 同比的 10 年（120 月）滚动 z 分数（预热期填 0）
- long_rate_rz：长利率的 10 年（120 月）滚动 z 分数（预热期填 0）
- ret1_x_vol12：ret_1m × vol_12m（收益与波动交互）
并给出 MA(1) 时间聚合预测（月均价 → 月度对数收益呈 MA(1) 结构）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_SETS

V2_EXT = ["long_rate_rz", "cpi_rz", "ret1_x_vol12"]

V2_FEATURE_SETS = {
    "price_macro": FEATURE_SETS["price"] + V2_EXT,
    "price": FEATURE_SETS["price"],
    "full": FEATURE_SETS["full"],
}

V2_LABELS = {
    "long_rate_rz": "长利率10年滚动z",
    "cpi_rz": "CPI同比10年滚动z",
    "ret1_x_vol12": "1月收益×12月波动",
}


def _rolling_z(s: pd.Series, window: int = 120, min_periods: int = 120) -> pd.Series:
    """截至 t 的滚动 z 分数；窗口内只含 t 及以前（无未来信息）。"""
    m = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std(ddof=1)
    return (s - m) / sd


def build_v2_features(feat: pd.DataFrame) -> pd.DataFrame:
    """在 v1 feat 基础上追加 v2 的 3 个特征（完整历史，索引不变）。"""
    out = feat.copy()
    out["long_rate_rz"] = _rolling_z(out["long_rate"], 120, 120).fillna(0.0)
    out["cpi_rz"] = _rolling_z(out["cpi_yoy"], 120, 120).fillna(0.0)
    out["ret1_x_vol12"] = out["ret_1m"] * out["vol_12m"]
    return out


def get_price_macro_sample(sample: pd.DataFrame, feat_v2: pd.DataFrame) -> pd.DataFrame:
    """v2 样本（1881-01–2023-06）：含 price / full / price_macro 全部特征与目标。"""
    cols = []
    for c in list(V2_FEATURE_SETS["price"]) + list(V2_FEATURE_SETS["full"]) + list(V2_FEATURE_SETS["price_macro"]):
        if c not in cols:
            cols.append(c)
    cols += ["target_log", "target_simple", "target_dir"]
    out = feat_v2.loc[sample.index, cols].copy()
    assert out.isna().sum().sum() == 0, out.isna().sum()[out.isna().sum() > 0]
    out["target_dir"] = out["target_dir"].astype(int)
    return out


def ma1_walkforward_forecast(returns: pd.Series, min_obs: int = 24, theta_grid=None) -> pd.DataFrame:
    """因果 MA(1) 一步预测（月均价时间聚合结构）。

    参数
    ----
    returns : Series（月度对数收益；尺度任意）
    每年初仅用上一年及以前的数据估计 (c, theta)；年内递推创新 ε_t。
    行 t 的 `ma1_forecast` = c + θ·ε_t，预测 r_{t+1}（与项目目标 t→t+1 对齐）；
    `ma1_innov` = ε_t（截至 t 已知）。
    """
    from scipy.signal import lfilter

    if theta_grid is None:
        theta_grid = np.round(np.arange(-0.90, 0.91, 0.02), 2)
    r = returns.astype(float).copy()
    idx = r.index
    years = sorted(idx.year.unique())
    forecast = pd.Series(index=idx, dtype=float)
    innov = pd.Series(index=idx, dtype=float)
    theta_out = pd.Series(index=idx, dtype=float)

    params = {}
    for year in years:
        hist = r.loc[: f"{year - 1}-12-31"].dropna()
        if len(hist) >= min_obs:
            c0 = hist.mean()
            arr = hist.to_numpy()
            best = None
            for th in theta_grid:
                eps = lfilter([1.0], [1.0, th], arr - c0)  # ε_t = x_t − c − θ ε_{t−1}
                sse = float(np.sum(eps * eps))
                if best is None or sse < best[0]:
                    best = (sse, th)
            params[year] = (c0, float(best[1]))
        elif len(hist) > 0:
            params[year] = (float(hist.mean()), 0.0)
        else:
            params[year] = (0.0, 0.0)

    last_eps = 0.0
    for year in years:
        c, th = params[year]
        mask = idx.year == year
        hist_before = r.loc[: f"{year - 1}-12-31"].dropna()
        if len(hist_before) > 0:
            e_hist = lfilter([1.0], [1.0, th], hist_before.to_numpy() - c)
            last_eps = float(e_hist[-1])
        for d in idx[mask]:
            x = r.loc[d]
            e = x - c - th * last_eps          # 当期创新 ε_t
            forecast.loc[d] = c + th * e       # 下一月 r_{t+1} 的预测（行 t 已知）
            innov.loc[d] = e
            last_eps = e
            theta_out.loc[d] = th
    return pd.DataFrame({"ma1_forecast": forecast, "ma1_innov": innov, "ma1_theta": theta_out}, index=idx)
