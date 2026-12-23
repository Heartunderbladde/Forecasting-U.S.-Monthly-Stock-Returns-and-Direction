"""数据读取、清洗、特征工程、样本切分与描述统计。

口径要点
--------
1. 原始 CSV 中基本面/宏观字段的 0.00 是缺失占位，清洗时一律转为 NaN（不改原始文件）。
2. 所有特征只使用截至当月 t 的信息；目标为 t → t+1 的对数价格收益。
3. 特征在完整历史上计算（1871 起），因此 1881-01 的 12 月滚动特征也能用 1880 年数据。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ERAS, RAW_COLS, RAW_CSV, SAMPLE_END, SAMPLE_START


# ---------------------------------------------------------------------------
# 读取与清洗
# ---------------------------------------------------------------------------
def load_raw(path=RAW_CSV) -> pd.DataFrame:
    """读取原始 CSV，日期解析为索引，按时间升序。"""
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").set_index("Date")
    df.index.name = "Date"
    return df


def clean_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """把非 SP500 字段的 0.00 视为缺失占位并转为 NaN。

    注意：只改内存中的副本，不覆盖原始 CSV。
    """
    df = raw.copy()
    for col in df.columns:
        if col == "SP500":
            continue
        df[col] = df[col].replace(0.0, np.nan)
    return df


def missing_ranges(cleaned: pd.DataFrame) -> pd.DataFrame:
    """列出每个原始字段的连续缺失区间（用于数据质量说明）。"""
    rows = []
    for col in cleaned.columns:
        miss = cleaned[col].isna()
        if not miss.any():
            continue
        groups = (miss != miss.shift()).cumsum()
        for _, block in miss[miss].groupby(groups[miss]):
            rows.append({
                "字段": col,
                "缺失起点": block.index[0].strftime("%Y-%m"),
                "缺失终点": block.index[-1].strftime("%Y-%m"),
                "月数": len(block),
            })
    return pd.DataFrame(rows)


def data_dictionary(cleaned: pd.DataFrame) -> pd.DataFrame:
    """原始字段说明表：含义、单位、有效区间、非缺失月数。"""
    desc = {
        "SP500": ("标普 500 指数月度价格（月内日均）", "指数点", "主样本与扩展段的价格来源"),
        "Dividend": ("过去 12 个月每股股息", "指数点", "股息率、实际股息同比"),
        "Earnings": ("过去 12 个月每股盈利", "指数点", "盈利同比、盈利收益率对照"),
        "Consumer Price Index": ("居民消费价格指数（月度）", "指数", "CPI 同比、实际利率"),
        "Long Interest Rate": ("10 年期美国国债收益率", "%", "长利率、实际利率"),
        "Real Price": ("经 CPI 调整的 SP500 实际价格", "指数点", "通胀调整后的价格水平（未直接入模）"),
        "Real Dividend": ("经 CPI 调整的实际股息", "指数点", "实际股息同比"),
        "Real Earnings": ("经 CPI 调整的实际盈利", "指数点", "实际盈利同比"),
        "PE10": ("周期调整市盈率（价格 / 过去十年平均实际盈利）", "倍", "估值特征"),
    }
    rows = []
    for col in cleaned.columns:
        s = cleaned[col].dropna()
        rows.append({
            "字段": col,
            "含义": desc[col][0],
            "单位": desc[col][1],
            "用途": desc[col][2],
            "有效起点": s.index.min().strftime("%Y-%m"),
            "有效终点": s.index.max().strftime("%Y-%m"),
            "有效月数": int(s.shape[0]),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 特征工程
# ---------------------------------------------------------------------------
def build_features(cleaned: pd.DataFrame) -> pd.DataFrame:
    """在完整历史上构造 18 个特征与下一期目标。

    所有滚动/扩展统计量均只回溯历史，不包含未来月份。
    """
    out = cleaned.copy()
    p = out["SP500"].astype(float)

    # ---- 价格动量与波动（8 个）----
    logret = np.log(p / p.shift(1))
    out["ret_1m"] = logret
    out["ret_3m"] = np.log(p / p.shift(3))
    out["ret_6m"] = np.log(p / p.shift(6))
    out["ret_12m"] = np.log(p / p.shift(12))
    out["vol_6m"] = logret.rolling(6, min_periods=6).std(ddof=1) * np.sqrt(12)
    out["vol_12m"] = logret.rolling(12, min_periods=12).std(ddof=1) * np.sqrt(12)
    out["ma_gap_12m"] = np.log(p / p.rolling(12, min_periods=12).mean())
    out["drawdown_12m"] = np.log(p / p.rolling(12, min_periods=12).max())

    # ---- 估值（4 个）----
    pe = out["PE10"].astype(float)
    exp_mean = pe.expanding(min_periods=12).mean()
    exp_std = pe.expanding(min_periods=12).std(ddof=1)
    z = (pe - exp_mean) / exp_std
    z = z.fillna(0.0).where(pe.notna())          # 仅预热期填 0；PE10 原本缺失处保持 NaN
    out["pe10"] = pe
    out["pe10_z"] = z
    out["earnings_yield"] = 1.0 / pe
    out["dividend_yield"] = out["Dividend"] / p

    # ---- 利率与通胀（3 个）----
    cpi_yoy = (out["Consumer Price Index"] / out["Consumer Price Index"].shift(12) - 1.0) * 100.0
    out["long_rate"] = out["Long Interest Rate"]
    out["cpi_yoy"] = cpi_yoy
    out["real_rate"] = out["long_rate"] - cpi_yoy

    # ---- 盈利与股息（3 个）----
    out["earnings_yoy"] = (out["Earnings"] / out["Earnings"].shift(12) - 1.0) * 100.0
    out["real_earnings_yoy"] = (out["Real Earnings"] / out["Real Earnings"].shift(12) - 1.0) * 100.0
    out["real_dividend_yoy"] = (out["Real Dividend"] / out["Real Dividend"].shift(12) - 1.0) * 100.0

    # ---- 目标变量：t → t+1 ----
    out["target_log"] = np.log(p.shift(-1) / p)          # 未来一期对数收益
    out["target_simple"] = p.shift(-1) / p - 1.0         # 回测用简单收益
    dir_ = (out["target_log"] > 0).astype(float)
    dir_[out["target_log"].isna()] = np.nan
    out["target_dir"] = dir_

    return out


def get_main_sample(feat: pd.DataFrame) -> pd.DataFrame:
    """主样本：1881-01 至 2023-06，10 个字段与 18 个特征均完整。"""
    from src.config import FEATURE_SETS

    cols = FEATURE_SETS["full"] + ["target_log", "target_simple", "target_dir"]
    sample = feat.loc[SAMPLE_START:SAMPLE_END, cols].copy()
    sample = sample.dropna()
    sample["target_dir"] = sample["target_dir"].astype(int)
    return sample


def get_price_frame(feat: pd.DataFrame) -> pd.DataFrame:
    """价格特征样本：仅用 8 个价格特征，覆盖 1872-01 至 2026-07（含扩展段）。"""
    from src.config import FEATURE_GROUPS

    cols = FEATURE_GROUPS["price"] + ["target_log", "target_simple", "target_dir"]
    df = feat[cols].dropna().copy()
    df["target_dir"] = df["target_dir"].astype(int)
    return df


def split_sample(sample: pd.DataFrame, train_frac=0.70, val_frac=0.15):
    """按行数（时间顺序）切分训练/验证/测试集。"""
    n = len(sample)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = sample.iloc[:n_train]
    val = sample.iloc[n_train:n_train + n_val]
    test = sample.iloc[n_train + n_val:]
    return train, val, test


def split_summary(train, val, test) -> pd.DataFrame:
    rows = []
    for name, s in [("训练集", train), ("验证集", val), ("测试集", test)]:
        rows.append({
            "数据集": name,
            "起点": s.index.min().strftime("%Y-%m"),
            "终点": s.index.max().strftime("%Y-%m"),
            "月数": len(s),
            "占比": f"{len(s) / (len(train) + len(val) + len(test)) * 100:.1f}%",
            "上涨月占比": f"{s['target_dir'].mean() * 100:.1f}%",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 描述统计
# ---------------------------------------------------------------------------
def descriptive_stats(cleaned: pd.DataFrame) -> pd.DataFrame:
    """原始字段（清洗后）的描述统计。"""
    rows = []
    for col in cleaned.columns:
        s = cleaned[col].dropna()
        rows.append({
            "字段": col,
            "非缺失月数": int(s.shape[0]),
            "均值": s.mean(),
            "标准差": s.std(ddof=1),
            "最小值": s.min(),
            "中位数": s.median(),
            "最大值": s.max(),
        })
    return pd.DataFrame(rows)


def era_stats(feat: pd.DataFrame) -> pd.DataFrame:
    """按历史阶段统计收益、波动、估值与宏观特征。"""
    rows = []
    for label, start, end, note in ERAS:
        s = feat.loc[start:end]
        price = s["SP500"].dropna()
        if len(price) > 1:
            mdd = float((price / price.cummax() - 1.0).min() * 100)
        else:
            mdd = np.nan
        ret = s["ret_1m"].dropna()
        rows.append({
            "阶段": label,
            "特征": note,
            "月数": len(s),
            "年化收益(%)": ret.mean() * 12 * 100 if len(ret) else np.nan,
            "年化波动(%)": ret.std(ddof=1) * np.sqrt(12) * 100 if len(ret) > 1 else np.nan,
            "上涨月占比(%)": s["target_dir"].mean() * 100,
            "PE10均值": s["pe10"].mean(),
            "10年利率均值(%)": s["long_rate"].mean(),
            "CPI同比均值(%)": s["cpi_yoy"].mean(),
            "股息率均值(%)": s["dividend_yield"].mean() * 100,
            "阶段最大回撤(%)": mdd,
        })
    return pd.DataFrame(rows)


def feature_dictionary() -> pd.DataFrame:
    """18 个特征的分组、代码、中文名与定义（用于报告与说明文档）。"""
    from src.config import FEATURE_DESCRIPTIONS, FEATURE_GROUPS, FEATURE_LABELS, FEATURE_SETS

    group_cn = {"price": "价格动量与波动", "valuation": "估值", "macro": "利率通胀", "fundamental": "盈利股息"}
    rows = []
    for g, cols in FEATURE_GROUPS.items():
        for c in cols:
            rows.append({
                "分组": group_cn[g], "特征": c, "中文名": FEATURE_LABELS[c],
                "定义": FEATURE_DESCRIPTIONS[c],
                "仅价格集": "是" if c in FEATURE_SETS["price"] else "",
                "价格+估值集": "是" if c in FEATURE_SETS["price_val"] else "",
                "全量集": "是" if c in FEATURE_SETS["full"] else "",
            })
    return pd.DataFrame(rows)


def feature_target_corr(sample: pd.DataFrame) -> pd.DataFrame:
    """18 个特征与未来一期收益的 Pearson / Spearman 相关系数。"""
    from scipy.stats import pearsonr, spearmanr
    from src.config import FEATURE_LABELS, FEATURE_SETS

    rows = []
    for col in FEATURE_SETS["full"]:
        x = sample[col].astype(float)
        y = sample["target_log"].astype(float)
        pr = pearsonr(x, y)[0]
        sr = spearmanr(x, y)[0]
        rows.append({
            "特征": col,
            "中文名": FEATURE_LABELS[col],
            "Pearson": pr,
            "Spearman": sr,
        })
    df = pd.DataFrame(rows)
    return df.sort_values("Spearman", ascending=False).reset_index(drop=True)
