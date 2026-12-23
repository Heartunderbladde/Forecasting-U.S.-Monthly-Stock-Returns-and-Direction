"""Track d_features：经济/技术特征扩展与特征精简。

在 v1 的 18 个特征（src/data.py build_features）基础上，构造一批**严格因果**
（仅使用截至 t 月的信息）的新特征，并定义若干候选特征集用于验证集扫描。

约定
----
* 不修改 src/；本模块只读 `feat`（load_base() 返回的完整历史特征表）。
* 新特征全部在完整历史上计算；滚动/扩展统计量只回溯历史。
* 主样本仍为 1881-01–2023-06 的 1710 个月（与 v1 完全一致，便于比较）。
  个别差分/滚动 z 特征在样本最前端存在 12 个月（或 PE10 滚动 z 的 120 个月）
  预热缺失，统一填 0（全部落在训练集 1881-01–1980-09 内，不涉及验证/测试，
  也不引入未来信息）。该规则见 WARMUP_ZERO_COLS。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import FEATURE_SETS

# ---------------------------------------------------------------------------
# 特征中文名 / 定义
# ---------------------------------------------------------------------------
NEW_LABELS = {
    # 动量/技术
    "ret_2m": "2月收益",
    "ret_24m": "24月收益",
    "mom_12_1": "12-1动量",
    "vol_ratio_6_12": "波动率6/12比",
    "down_vol_12m": "12月下行波动",
    "skew_12m": "12月偏度",
    "range_pos_12m": "12月区间位置",
    "ma_gap_3m": "3月均线偏离",
    "ma_gap_24m": "24月均线偏离",
    "drawdown_24m": "24月回撤",
    "risk_adj_mom_12": "12月风险调整动量",
    "vol_24m": "24月波动率",
    # 估值/宏观/基本面
    "log_pe10": "ln(PE10)",
    "pe10_chg_12m": "PE10 12月变化",
    "erp": "股权风险溢价ERP",
    "real_earnings_yield": "实际盈利收益率",
    "div_yield_z": "股息率扩展z",
    "div_yield_rz": "股息率10年滚动z",
    "pe10_rz": "PE10 10年滚动z",
    "erp_z": "ERP扩展z",
    "erp_rz": "ERP 10年滚动z",
    "long_rate_rz": "长利率10年滚动z",
    "cpi_rz": "CPI同比10年滚动z",
    "cpi_chg_12m": "CPI同比12月变化",
    "long_rate_chg_12m": "长利率12月变化",
    "real_rate_chg_12m": "实际利率12月变化",
    "earnings_accel": "盈利同比加速",
    "real_earnings_accel": "实际盈利加速",
    # 交互
    "ret1_x_vol12": "1月收益×12月波动",
    "mom_x_pe10z": "12月动量×PE10扩展z",
    "mom_x_pe10rz": "12月动量×PE10滚动z",
    "rate_high": "高利率哑变量",
    "val_high": "高估值哑变量",
}

NEW_DESCRIPTIONS = {
    "ret_2m": "ln(P_t / P_{t-2})，近 2 月对数价格收益",
    "ret_24m": "ln(P_t / P_{t-24})，近 24 月对数价格收益",
    "mom_12_1": "ret_12m − ret_1m = ln(P_{t-1}/P_{t-12})，跳过最近 1 月的 12 月动量",
    "vol_ratio_6_12": "vol_6m / vol_12m，短长波动率之比（波动率期限结构）",
    "down_vol_12m": "近 12 月负收益平方均值的平方根 ×√12，下行半波动",
    "skew_12m": "近 12 月月度对数收益的样本偏度",
    "range_pos_12m": "(P_t − min_12) / (max_12 − min_12)，近 12 月高低区间位置（0–1）",
    "ma_gap_3m": "ln(P_t / 近 3 月均线)",
    "ma_gap_24m": "ln(P_t / 近 24 月均线)",
    "drawdown_24m": "ln(P_t / 近 24 月最高价)（≤0）",
    "risk_adj_mom_12": "ret_12m / vol_12m，风险调整动量",
    "vol_24m": "近 24 月月度对数收益标准差，年化（×√12）",
    "log_pe10": "ln(PE10)",
    "pe10_chg_12m": "ln(PE10_t / PE10_{t-12})，估值 12 月对数变化",
    "erp": "100/PE10 − long_rate，股权风险溢价（百分点）",
    "real_earnings_yield": "100/PE10 − cpi_yoy，实际盈利收益率（百分点）",
    "div_yield_z": "股息率的扩展 z 分数（截至 t 的扩展均值/标准差；预热期填 0）",
    "div_yield_rz": "股息率的 10 年（120 月）滚动 z 分数（预热期填 0）",
    "pe10_rz": "PE10 的 10 年（120 月）滚动 z 分数（预热期填 0）",
    "erp_z": "ERP 的扩展 z 分数（预热期填 0）",
    "erp_rz": "ERP 的 10 年（120 月）滚动 z 分数（预热期填 0）",
    "long_rate_rz": "长利率的 10 年（120 月）滚动 z 分数（预热期填 0）",
    "cpi_rz": "CPI 同比的 10 年（120 月）滚动 z 分数（预热期填 0）",
    "cpi_chg_12m": "cpi_yoy_t − cpi_yoy_{t-12}，通胀同比的 12 月变化（百分点）",
    "long_rate_chg_12m": "long_rate_t − long_rate_{t-12}，长利率 12 月变化（百分点）",
    "real_rate_chg_12m": "real_rate_t − real_rate_{t-12}，实际利率 12 月变化（百分点）",
    "earnings_accel": "earnings_yoy_t − earnings_yoy_{t-12}，盈利同比的 12 月变化",
    "real_earnings_accel": "real_earnings_yoy_t − real_earnings_yoy_{t-12}",
    "ret1_x_vol12": "ret_1m × vol_12m，收益与波动的交互",
    "mom_x_pe10z": "ret_12m × pe10_z，动量与估值的交互",
    "mom_x_pe10rz": "ret_12m × pe10_rz，动量与滚动估值 z 的交互",
    "rate_high": "long_rate 高于其 10 年滚动中位数（min_periods=60）记 1，否则 0",
    "val_high": "pe10_rz > 0（PE10 高于其 10 年滚动均值）记 1，否则 0",
}

# 预热期填 0 的新特征（缺失仅出现在训练集最前端）
WARMUP_ZERO_COLS = [
    "pe10_chg_12m", "pe10_rz", "erp_z", "erp_rz", "div_yield_z", "div_yield_rz",
    "cpi_chg_12m", "long_rate_chg_12m", "real_rate_chg_12m",
    "earnings_accel", "real_earnings_accel", "cpi_rz", "long_rate_rz",
]


def _expanding_z(s: pd.Series, min_periods: int = 12) -> pd.Series:
    m = s.expanding(min_periods=min_periods).mean()
    sd = s.expanding(min_periods=min_periods).std(ddof=1)
    return (s - m) / sd


def _rolling_z(s: pd.Series, window: int = 120, min_periods: int = 120) -> pd.Series:
    m = s.rolling(window, min_periods=min_periods).mean()
    sd = s.rolling(window, min_periods=min_periods).std(ddof=1)
    return (s - m) / sd


def build_extended_features(feat: pd.DataFrame) -> pd.DataFrame:
    """在 v1 feat 基础上追加新特征，返回完整历史表（索引不变）。"""
    out = feat.copy()
    p = out["SP500"].astype(float)
    logret = np.log(p / p.shift(1))

    # ---------------- 动量 / 技术 ----------------
    out["ret_2m"] = np.log(p / p.shift(2))
    out["ret_24m"] = np.log(p / p.shift(24))
    out["mom_12_1"] = out["ret_12m"] - out["ret_1m"]
    out["vol_ratio_6_12"] = out["vol_6m"] / out["vol_12m"]
    out["vol_24m"] = logret.rolling(24, min_periods=24).std(ddof=1) * np.sqrt(12)
    neg = logret.clip(upper=0.0)
    out["down_vol_12m"] = np.sqrt((neg ** 2).rolling(12, min_periods=12).mean()) * np.sqrt(12)
    out["skew_12m"] = logret.rolling(12, min_periods=12).skew()
    min12 = p.rolling(12, min_periods=12).min()
    max12 = p.rolling(12, min_periods=12).max()
    rng = (max12 - min12).replace(0.0, np.nan)
    out["range_pos_12m"] = (p - min12) / rng
    out["ma_gap_3m"] = np.log(p / p.rolling(3, min_periods=3).mean())
    out["ma_gap_24m"] = np.log(p / p.rolling(24, min_periods=24).mean())
    out["drawdown_24m"] = np.log(p / p.rolling(24, min_periods=24).max())
    out["risk_adj_mom_12"] = out["ret_12m"] / out["vol_12m"]

    # ---------------- 估值 / 宏观 / 基本面 ----------------
    pe = out["PE10"].astype(float)
    out["log_pe10"] = np.log(pe)
    out["pe10_chg_12m"] = np.log(pe / pe.shift(12))
    out["erp"] = 100.0 / pe - out["long_rate"]
    out["real_earnings_yield"] = 100.0 / pe - out["cpi_yoy"]
    out["div_yield_z"] = _expanding_z(out["dividend_yield"], 12)
    out["div_yield_rz"] = _rolling_z(out["dividend_yield"], 120, 120)
    out["pe10_rz"] = _rolling_z(pe, 120, 120)
    out["erp_z"] = _expanding_z(out["erp"], 12)
    out["erp_rz"] = _rolling_z(out["erp"], 120, 120)
    out["long_rate_rz"] = _rolling_z(out["long_rate"], 120, 120)
    out["cpi_rz"] = _rolling_z(out["cpi_yoy"], 120, 120)
    out["cpi_chg_12m"] = out["cpi_yoy"] - out["cpi_yoy"].shift(12)
    out["long_rate_chg_12m"] = out["long_rate"] - out["long_rate"].shift(12)
    out["real_rate_chg_12m"] = out["real_rate"] - out["real_rate"].shift(12)
    out["earnings_accel"] = out["earnings_yoy"] - out["earnings_yoy"].shift(12)
    out["real_earnings_accel"] = out["real_earnings_yoy"] - out["real_earnings_yoy"].shift(12)

    # ---------------- 交互 ----------------
    for c in WARMUP_ZERO_COLS:
        out[c] = out[c].fillna(0.0)

    out["ret1_x_vol12"] = out["ret_1m"] * out["vol_12m"]
    out["mom_x_pe10z"] = out["ret_12m"] * out["pe10_z"]
    out["mom_x_pe10rz"] = out["ret_12m"] * out["pe10_rz"]
    rate_med = out["long_rate"].rolling(120, min_periods=60).median()
    out["rate_high"] = (out["long_rate"] > rate_med).astype(float).where(rate_med.notna())
    out["val_high"] = (out["pe10_rz"] > 0).astype(float).where(out["pe10_rz"].notna())
    out["rate_high"] = out["rate_high"].fillna(0.0)
    out["val_high"] = out["val_high"].fillna(0.0)

    return out


# 技术扩展组（8 个）：全部进入 price_v2 / full_plus
TECH_EXT = [
    "ret_2m", "vol_ratio_6_12", "down_vol_12m", "skew_12m",
    "range_pos_12m", "drawdown_24m", "ma_gap_3m", "risk_adj_mom_12",
]
# 估值/宏观/基本面/交互扩展组（10 个）：进入 full_plus
VALMACRO_EXT = [
    "mom_12_1", "erp", "pe10_chg_12m", "div_yield_z", "cpi_chg_12m",
    "long_rate_chg_12m", "earnings_accel", "ret1_x_vol12",
    "mom_x_pe10rz", "val_high",
]

# ---------------------------------------------------------------------------
# 候选特征集（3–5 个主候选 + v1 三个基线）
# ---------------------------------------------------------------------------
CURATED_V1 = [
    # 价格：去掉重叠的 3/6 月收益与 vol_6m；保留 1m/12m、波动、均线、回撤
    "ret_1m", "ret_12m", "vol_12m", "ma_gap_12m", "drawdown_12m",
    # 估值：pe10 与 earnings_yield 单调等价、与 pe10_z 高度共线；保留 z 与股息率
    "pe10_z", "dividend_yield",
    # 宏观：real_rate = long_rate − cpi_yoy 精确线性组合，删 real_rate
    "long_rate", "cpi_yoy",
    # 基本面：删 earnings_yoy（与 real_earnings_yoy、cpi_yoy 近似共线）
    "real_earnings_yoy", "real_dividend_yoy",
]

CURATED_V2 = [
    # 精简 v1 + 3 个有经济含义的新特征：ERP、12 月区间位置、1 月收益×波动（14 个）
    "ret_1m", "ret_12m", "vol_12m", "ma_gap_12m", "drawdown_12m",
    "pe10_z", "dividend_yield", "long_rate", "cpi_yoy",
    "real_earnings_yoy", "real_dividend_yoy",
    "erp", "range_pos_12m", "ret1_x_vol12",
]

CURATED_V3 = [
    # 精简 + 宏观/估值的滚动 z 化（替代水平量），保留 ret1×vol 交互（12 个）
    "ret_1m", "ret_12m", "vol_12m", "ma_gap_12m", "drawdown_12m",
    "pe10_z", "div_yield_rz", "erp_z", "long_rate_rz", "cpi_rz",
    "real_earnings_yoy", "ret1_x_vol12",
]

FULL_MACRO = FEATURE_SETS["full"] + VALMACRO_EXT          # 28 个
PRICE_MACRO = FEATURE_SETS["price"] + ["long_rate_rz", "cpi_rz", "ret1_x_vol12"]  # 11 个

FEATURE_SETS_EXT = {
    # v1 基线
    "v1_price": FEATURE_SETS["price"],
    "v1_price_val": FEATURE_SETS["price_val"],
    "v1_full": FEATURE_SETS["full"],
    # 预注册候选（扫描前定义）
    "price_v2": FEATURE_SETS["price"] + TECH_EXT,
    "full_plus": FEATURE_SETS["full"] + TECH_EXT + VALMACRO_EXT,
    "curated_v1": CURATED_V1,
    "curated_v2": CURATED_V2,
    "curated_v3": CURATED_V3,
    # 验证集诊断后细化的候选（仍只用验证集信息构造/选择）
    "full_macro": FULL_MACRO,
    "price_macro": PRICE_MACRO,
}

FEATURE_SET_LABELS_EXT = {
    "v1_price": "v1仅价格 (8)",
    "v1_price_val": "v1价格+估值 (12)",
    "v1_full": "v1全量 (18)",
    "price_v2": "价格v2 (16)",
    "full_plus": "全量+全扩展 (36)",
    "curated_v1": "精简v1 (11)",
    "curated_v2": "精简v1+新 (14)",
    "curated_v3": "精简z化 (12)",
    "full_macro": "全量+精选扩展 (28)",
    "price_macro": "价格核心+精选3 (11)",
}

FEATURE_SET_SOURCE = {
    "v1_price": "v1基线", "v1_price_val": "v1基线", "v1_full": "v1基线",
    "price_v2": "预注册候选", "full_plus": "预注册候选",
    "curated_v1": "预注册候选", "curated_v2": "预注册候选", "curated_v3": "预注册候选",
    "full_macro": "验证集诊断后细化", "price_macro": "验证集诊断后细化",
}

CANDIDATES = ["price_v2", "full_plus", "curated_v1", "curated_v2", "curated_v3",
              "full_macro", "price_macro"]


def all_new_cols():
    return list(NEW_LABELS.keys())
