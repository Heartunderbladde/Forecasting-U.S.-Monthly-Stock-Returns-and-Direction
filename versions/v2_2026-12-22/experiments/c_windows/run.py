"""Track C：训练窗口、样本权重与重训频率（应对非平稳）。

问题
----
v1 使用 1881 年起扩展窗口 + 年度重训。非平稳可能使旧样本拖累近期表现，
也可能使短窗口方差过大。本脚本系统比较四类方案：

1) 滚动窗口长度：24/36/48/60 年 vs 扩展窗口（年度重训，严格 walk-forward）。
2) 重训频率：季度 / 半年 / 年度（full·Logistic、full·Ridge）。
3) 起始年份：丢弃 1946 前 / 1970 前样本（扩展窗口分别从 1946 / 1970 开始）。
4) 近期样本加权：指数衰减样本权重（半衰期 10/20/30/40 年，归一化到均值 1）。

口径与防泄露
------------
* 数据：主样本 1881-01–2023-06（1710 月）。目标为 t→t+1 对数价格收益（分类为涨/跌）。
* 年度 walk-forward：预测日历年 Y（全部 12 个月）时，训练样本截止 Y-1-12
  （即首个预测月的前一个月；该月及更早的标签在形成 Y-1 月末信号时已实现）。
  季度/半年重训：每个区块从首个预测月 m 起，训练截止 m-1，区块内不重训。
* 滚动 N 年：训练区间 [fit_end 往前 N 年整, fit_end]，即 N*12 个月。
* 起始年：扩展窗口下界改为 1946-01 或 1970-01。
* 指数权重：w_i = 0.5 ** (months(fit_end) - months(date_i)) / (12*HL)，再除以均值
  归一化到均值 1（保持与未加权模型相同的正则化尺度）；标准化器与模型同处 Pipeline，
  且仅在当前训练折上拟合（scaler__sample_weight / model__sample_weight 同时传入）。
* 超参数：全部固定为 v1 验证集最优（outputs/results/best_params.csv），不重调。
* 评估：验证期 = 1980-10–2002-01（256 月），测试期 = 2002-02–2023-06（257 月）。
  验证期 walk-forward 覆盖 1980–2002 各年：1980-10..1980-12 来自 1980 模型
  （训练截至 1979-12），1981–2001 整年，2002-01 来自 2002 模型（训练截至 2001-12）。
  所有窗口在 1980 年均有足够训练数据（最短 = 24 年 = 288 月；起始年 1970 在 1980
  年为 10 年 = 120 月，见 block_meta.csv 的 min_n_train）。
* 选优只看验证期；测试集只报告一次。选优规则在代码中预注册（select_candidates），
  其输入 DataFrame 不含任何测试列。测试期结果用于回答“是否只是测试期好看”。

输出：experiments/c_windows/results/*.csv|json
"""
from __future__ import annotations

import argparse
import ast
import json
import platform
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import rankdata
from sklearn.base import clone

from common import (
    load_base, save_df, save_json, eval_classification, eval_regression,
    bt_from_pred_series, bt_from_positions, EXP,
)
from src.config import FEATURE_SETS, SWITCH_COST, SEED
from src.modeling import model_specs, TARGETS, diebold_mariano, mcnemar_test
from src.backtest import return_metrics

TRACK = "c_windows"
TASK_CN = {"regression": "回归", "classification": "分类"}
VAL_START = pd.Timestamp("1980-10-01")
VAL_END = pd.Timestamp("2002-01-01")
TEST_START = pd.Timestamp("2002-02-01")
TEST_END = pd.Timestamp("2023-06-01")
SUB_PERIODS = {
    "val_early": ("1980-10-01", "1990-12-01"),
    "val_late": ("1991-01-01", "2002-01-01"),
    "test_early": ("2002-02-01", "2012-12-01"),
    "test_late": ("2013-01-01", "2023-06-01"),
}
N_BOOT = 1000
BLOCK_LEN = 12
THRESHOLD = 0.5
COST = SWITCH_COST
FIRST_YEAR, LAST_YEAR = 1980, 2023

# ---------------------------------------------------------------------------
# 配置注册（超参数来自 v1 best_params.csv，固定不重调）
# ---------------------------------------------------------------------------
CONFIGS = {
    "clf_full_Logistic": dict(
        task="classification", fs="full", model="Logistic",
        label="全量·Logistic", role="主要",
    ),
    "clf_price_Logistic": dict(
        task="classification", fs="price", model="Logistic",
        label="仅价格·Logistic", role="主要",
    ),
    "clf_full_HistGBDT": dict(
        task="classification", fs="full", model="HistGBDT",
        label="全量·HistGBDT", role="主要",
    ),
    "clf_price_HistGBDT": dict(
        task="classification", fs="price", model="HistGBDT",
        label="仅价格·HistGBDT", role="补充",
    ),
    "reg_full_Ridge": dict(
        task="regression", fs="full", model="Ridge",
        label="全量·Ridge", role="主要",
    ),
    "reg_price_Ridge": dict(
        task="regression", fs="price", model="Ridge",
        label="仅价格·Ridge", role="补充（起始年必需）",
    ),
    "reg_price_HistGBDT": dict(
        task="regression", fs="price", model="HistGBDT",
        label="仅价格·HistGBDT", role="主要",
    ),
    "reg_full_HistGBDT": dict(
        task="regression", fs="full", model="HistGBDT",
        label="全量·HistGBDT", role="补充",
    ),
}

# family -> (config keys, variant list including baseline)
FAMILIES = {
    "window": (
        list(CONFIGS.keys()),
        ["base", "roll24", "roll36", "roll48", "roll60"],
    ),
    "retrain": (
        ["clf_full_Logistic", "reg_full_Ridge"],
        ["base", "semi", "quarter"],
    ),
    "start_year": (
        ["clf_full_Logistic", "reg_price_Ridge", "clf_full_HistGBDT", "reg_full_HistGBDT"],
        ["base", "start1946", "start1970"],
    ),
    "weighting": (
        ["clf_full_Logistic", "clf_price_Logistic", "reg_full_Ridge", "reg_price_Ridge"],
        ["base", "hl10", "hl20", "hl30", "hl40"],
    ),
}

FAMILY_CN = {
    "window": "滚动窗口 vs 扩展窗口",
    "retrain": "重训频率（季度/半年/年度）",
    "start_year": "起始年份（丢弃 1946/1970 前样本）",
    "weighting": "指数衰减样本权重",
    "baseline": "基线",
}

# variant -> (freq, window, start_year, half_life, description)
VARIANT_SPECS = {
    "base": ("annual", None, None, None, "扩展窗口·年度重训·1881起·无权重"),
    "roll24": ("annual", 24, None, None, "滚动24年·年度重训"),
    "roll36": ("annual", 36, None, None, "滚动36年·年度重训"),
    "roll48": ("annual", 48, None, None, "滚动48年·年度重训"),
    "roll60": ("annual", 60, None, None, "滚动60年·年度重训"),
    "semi": ("semiannual", None, None, None, "扩展窗口·半年重训"),
    "quarter": ("quarterly", None, None, None, "扩展窗口·季度重训"),
    "start1946": ("annual", None, 1946, None, "扩展窗口·1946起·年度重训"),
    "start1970": ("annual", None, 1970, None, "扩展窗口·1970起·年度重训"),
    "hl10": ("annual", None, None, 10.0, "扩展窗口·指数权重半衰期10年"),
    "hl20": ("annual", None, None, 20.0, "扩展窗口·指数权重半衰期20年"),
    "hl30": ("annual", None, None, 30.0, "扩展窗口·指数权重半衰期30年"),
    "hl40": ("annual", None, None, 40.0, "扩展窗口·指数权重半衰期40年"),
}

# 指标集合
CLF_METRICS = ["Accuracy", "BalancedAccuracy", "Precision", "Recall", "F1", "AUC", "Brier", "PredUpRate"]
REG_METRICS = ["RMSE", "MAE", "R2", "IC_Pearson", "IC_Spearman", "DA"]
BT_METRICS = ["CAGR", "AnnVol", "Sharpe", "MaxDD", "Calmar", "Exposure", "Switches", "Cost", "MonthlyWinRate"]
CLF_PRIMARY = "AUC"
REG_PRIMARY = "RMSE"
CLF_SECONDARY = ["Accuracy", "BalancedAccuracy", "Sharpe", "MaxDD"]
REG_SECONDARY = ["R2", "IC_Spearman", "DA", "Sharpe"]
CLF_BOOT = ["AUC", "Accuracy", "BalancedAccuracy", "Sharpe"]
REG_BOOT = ["RMSE", "R2", "IC_Spearman", "DA", "Sharpe"]


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def load_best_params() -> dict:
    bp = pd.read_csv(ROOT / "outputs" / "results" / "best_params.csv")
    out = {}
    for _, r in bp.iterrows():
        task = "regression" if r["任务"] == "回归" else "classification"
        out[(task, r["特征集"], r["模型"])] = ast.literal_eval(r["参数"])
    return out


BEST_PARAMS = load_best_params()


def get_estimator(cfg_key: str):
    cfg = CONFIGS[cfg_key]
    params = BEST_PARAMS[(cfg["task"], cfg["fs"], cfg["model"])]
    base, _ = model_specs(cfg["task"])[cfg["model"]]
    est = clone(base).set_params(**params)
    return est, params


def scheme_id(cfg_key: str, variant: str) -> str:
    return f"{cfg_key}__{variant}"


def make_blocks(freq: str, start_year: int = FIRST_YEAR, end_year: int = LAST_YEAR) -> list[dict]:
    """生成 walk-forward 区块：每个区块从首个预测月 m 起，训练截止 m-1。"""
    blocks = []
    for Y in range(start_year, end_year + 1):
        if freq == "annual":
            starts = [pd.Timestamp(f"{Y}-01-01")]
        elif freq == "semiannual":
            starts = [pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y}-07-01")]
        elif freq == "quarterly":
            starts = [pd.Timestamp(f"{Y}-{m:02d}-01") for m in (1, 4, 7, 10)]
        else:
            raise ValueError(freq)
        for s in starts:
            if freq == "annual":
                e = pd.Timestamp(f"{Y}-12-01")
            elif freq == "semiannual":
                e = pd.Timestamp(f"{Y}-06-01") if s.month == 1 else pd.Timestamp(f"{Y}-12-01")
            else:
                e = s + pd.DateOffset(months=3) - pd.DateOffset(months=1)
            blocks.append({
                "year": Y, "block_start": s, "block_end": e,
                "fit_end": s - pd.DateOffset(months=1),
            })
    return blocks


def fit_start_for(start_year, window, fit_end, sample_start):
    starts = [sample_start]
    if start_year is not None:
        starts.append(pd.Timestamp(f"{start_year}-01-01"))
    if window is not None:
        starts.append(fit_end - pd.DateOffset(years=window) + pd.DateOffset(months=1))
    return max(starts)


def month_distance(fit_end: pd.Timestamp, idx: pd.DatetimeIndex) -> np.ndarray:
    months = (fit_end.year - idx.year) * 12 + (fit_end.month - idx.month)
    return np.asarray(months, dtype=float)


# ---------------------------------------------------------------------------
# 单方案 walk-forward
# ---------------------------------------------------------------------------
def run_scheme(sample: pd.DataFrame, cfg_key: str, variant: str, blocks: list[dict],
               family: str, task_override=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """执行一个方案的完整 walk-forward，返回 (逐月预测, 区块元数据)。"""
    cfg = CONFIGS[cfg_key]
    task = cfg["task"]
    fs, model = cfg["fs"], cfg["model"]
    cols = FEATURE_SETS[fs]
    target = TARGETS[task]
    freq, window, start_year, half_life, _ = VARIANT_SPECS[variant]
    est0, _ = get_estimator(cfg_key)
    sample_start = sample.index.min()
    sid = scheme_id(cfg_key, variant)

    pred_parts, meta_rows = [], []
    for b in blocks:
        pr = sample.loc[b["block_start"]:b["block_end"]]
        if len(pr) == 0:
            continue
        fit_end = b["fit_end"]
        fit_start = fit_start_for(start_year, window, fit_end, sample_start)
        fit = sample.loc[fit_start:fit_end]
        # ---- 防泄露断言 ----
        assert len(fit) > 0, (sid, b)
        assert fit.index.max() <= fit_end
        assert fit.index.min() >= fit_start
        assert (fit.index < pr.index.min()).all()
        assert fit.index.is_unique and pr.index.is_unique

        est = clone(est0)
        t0 = time.perf_counter()
        ess = np.nan
        if half_life is not None:
            months = month_distance(fit_end, fit.index)
            assert (months >= 0).all()
            w = 0.5 ** (months / (12.0 * half_life))
            w = w / w.mean()  # 归一化到均值 1，保持正则化尺度可比
            ess = float(w.sum() ** 2 / np.sum(w ** 2))
            est.fit(fit[cols], fit[target], scaler__sample_weight=w, model__sample_weight=w)
        else:
            est.fit(fit[cols], fit[target])
        if task == "regression":
            pred = est.predict(pr[cols])
            pred_class = (pred > 0).astype(int)
        else:
            pred = est.predict_proba(pr[cols])[:, 1]
            pred_class = (pred >= THRESHOLD).astype(int)
        fit_seconds = time.perf_counter() - t0

        pred_parts.append(pd.DataFrame({
            "scheme_id": sid, "cfg_key": cfg_key, "variant": variant,
            "family": family, "task": task, "date": pr.index,
            "pred": pred, "pred_class": pred_class,
            "target_log": pr["target_log"].to_numpy(),
            "target_simple": pr["target_simple"].to_numpy(),
            "target_dir": pr["target_dir"].to_numpy().astype(int),
            "fit_start": fit_start, "fit_end": fit_end,
            "n_train": len(fit), "ess": ess,
        }))
        meta_rows.append({
            "scheme_id": sid, "cfg_key": cfg_key, "variant": variant,
            "task": task, "family": family, "freq": freq,
            "year": b["year"], "block_start": b["block_start"],
            "block_end": b["block_end"], "fit_start": fit_start,
            "fit_end": fit_end, "n_train": len(fit), "ess": ess,
            "fit_seconds": fit_seconds, "n_pred": len(pr),
        })

    pred_df = pd.concat(pred_parts, ignore_index=True).sort_values("date").reset_index(drop=True)
    meta_df = pd.DataFrame(meta_rows)
    return pred_df, meta_df


def run_reference(sample: pd.DataFrame, kind: str, blocks: list[dict]) -> pd.DataFrame:
    """参考基线：AlwaysUp / HistMean / Zero（与年度 walk-forward 同区块）。"""
    parts = []
    for b in blocks:
        pr = sample.loc[b["block_start"]:b["block_end"]]
        if len(pr) == 0:
            continue
        fit = sample.loc[:b["fit_end"]]
        if kind == "AlwaysUp":
            prior = float(fit["target_dir"].mean())
            parts.append(pd.DataFrame({
                "scheme_id": "ref__AlwaysUp", "task": "classification", "date": pr.index,
                "pred": np.full(len(pr), prior), "pred_class": 1,
                "target_log": pr["target_log"].to_numpy(),
                "target_simple": pr["target_simple"].to_numpy(),
                "target_dir": pr["target_dir"].to_numpy().astype(int),
            }))
        elif kind == "HistMean":
            m = float(fit["target_log"].mean())
            parts.append(pd.DataFrame({
                "scheme_id": "ref__HistMean", "task": "regression", "date": pr.index,
                "pred": np.full(len(pr), m), "pred_class": int(m > 0),
                "target_log": pr["target_log"].to_numpy(),
                "target_simple": pr["target_simple"].to_numpy(),
                "target_dir": pr["target_dir"].to_numpy().astype(int),
            }))
        elif kind == "Zero":
            parts.append(pd.DataFrame({
                "scheme_id": "ref__Zero", "task": "regression", "date": pr.index,
                "pred": np.zeros(len(pr)), "pred_class": 0,
                "target_log": pr["target_log"].to_numpy(),
                "target_simple": pr["target_simple"].to_numpy(),
                "target_dir": pr["target_dir"].to_numpy().astype(int),
            }))
        else:
            raise ValueError(kind)
    return pd.concat(parts, ignore_index=True).sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 单期指标
# ---------------------------------------------------------------------------
def metrics_for(pred: pd.DataFrame, task: str, start, end, scheme_name: str = "") -> dict:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    g = pred[(pred["date"] >= start) & (pred["date"] <= end)].sort_values("date").reset_index(drop=True)
    out = {"scheme_id": scheme_name, "period_start": start.strftime("%Y-%m"), "period_end": end.strftime("%Y-%m"), "N": len(g)}
    if task == "classification":
        cm = eval_classification(g["target_dir"], g["pred"], THRESHOLD)
        out.update({k: cm[k] for k in CLF_METRICS + ["TP", "FP", "TN", "FN"]})
        bm = bt_from_pred_series(g, THRESHOLD, COST)
        out.update({
            "CAGR": bm["年化收益(CAGR)"], "AnnVol": bm["年化波动"], "Sharpe": bm["Sharpe"],
            "MaxDD": bm["最大回撤"], "Calmar": bm["Calmar"], "Exposure": bm["持仓比例"],
            "Switches": int(bm["换仓次数"]), "Cost": bm["累计成本"], "MonthlyWinRate": bm["月胜率"],
        })
    else:
        rm = eval_regression(g["target_log"], g["pred"])
        out.update({k: rm[k] for k in REG_METRICS})
        pos = pd.Series(g["pred_class"].to_numpy(dtype=float), index=g["date"])
        bm = bt_from_positions(g, pos, COST)
        out.update({
            "CAGR": bm["年化收益(CAGR)"], "AnnVol": bm["年化波动"], "Sharpe": bm["Sharpe"],
            "MaxDD": bm["最大回撤"], "Calmar": bm["Calmar"], "Exposure": bm["持仓比例"],
            "Switches": int(bm["换仓次数"]), "Cost": bm["累计成本"], "MonthlyWinRate": bm["月胜率"],
        })
    return out


def eval_reference(pred: pd.DataFrame, task: str, kind: str, start, end, name: str) -> dict:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    g = pred[(pred["date"] >= start) & (pred["date"] <= end)].sort_values("date").reset_index(drop=True)
    out = {"scheme_id": name, "task": task, "N": len(g)}
    if task == "classification":
        # AlwaysUp：恒定看涨，概率用各年训练期上涨率
        cm = eval_classification(g["target_dir"], g["pred"], THRESHOLD)
        out.update({k: cm[k] for k in CLF_METRICS})
        pos = pd.Series(np.ones(len(g)), index=g["date"])
        bm = bt_from_positions(g, pos, COST)
        out.update({
            "CAGR": bm["年化收益(CAGR)"], "AnnVol": bm["年化波动"], "Sharpe": bm["Sharpe"],
            "MaxDD": bm["最大回撤"], "Calmar": bm["Calmar"], "Exposure": bm["持仓比例"],
            "Switches": int(bm["换仓次数"]), "Cost": bm["累计成本"], "MonthlyWinRate": bm["月胜率"],
        })
    else:
        rm = eval_regression(g["target_log"], g["pred"])
        out.update({k: rm[k] for k in REG_METRICS})
        pos = pd.Series(g["pred_class"].to_numpy(dtype=float), index=g["date"])
        bm = bt_from_positions(g, pos, COST)
        out.update({
            "CAGR": bm["年化收益(CAGR)"], "AnnVol": bm["年化波动"], "Sharpe": bm["Sharpe"],
            "MaxDD": bm["最大回撤"], "Calmar": bm["Calmar"], "Exposure": bm["持仓比例"],
            "Switches": int(bm["换仓次数"]), "Cost": bm["累计成本"], "MonthlyWinRate": bm["月胜率"],
        })
    return out


def buy_hold_metrics(pred: pd.DataFrame, start, end) -> dict:
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    g = pred[(pred["date"] >= start) & (pred["date"] <= end)].sort_values("date")
    m = return_metrics(g["target_simple"], positions=None, switches=None, cost=0.0)
    return {
        "scheme_id": "ref__BuyHold", "task": "reference", "N": len(g),
        "CAGR": m["年化收益(CAGR)"], "AnnVol": m["年化波动"], "Sharpe": m["Sharpe"],
        "MaxDD": m["最大回撤"], "Calmar": m["Calmar"], "Exposure": 1.0,
        "Switches": 0, "Cost": 0.0, "MonthlyWinRate": m["月胜率"],
    }


# ---------------------------------------------------------------------------
# 配对移动区块 bootstrap（验证期）与显著性检验
# ---------------------------------------------------------------------------
def auc_fast(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y); p = np.asarray(p)
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def bacc_fast(y: np.ndarray, p: np.ndarray) -> float:
    pred = (p >= THRESHOLD).astype(int)
    tpr = pred[y == 1].mean() if (y == 1).any() else np.nan
    tnr = (1 - pred[y == 0]).mean() if (y == 0).any() else np.nan
    return float(0.5 * (tpr + tnr))


def rmse_fast(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def r2_fast(y: np.ndarray, p: np.ndarray) -> float:
    sse = np.sum((y - p) ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    return float(1.0 - sse / sst) if sst > 0 else np.nan


def ic_spear_fast(y: np.ndarray, p: np.ndarray) -> float:
    ry, rp = rankdata(y), rankdata(p)
    if np.std(ry) == 0 or np.std(rp) == 0:
        return np.nan
    return float(np.corrcoef(ry, rp)[0, 1])


def da_fast(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p > 0) == (y > 0)))


def monthly_ret(pos: np.ndarray, rs: np.ndarray, cost: float = COST) -> np.ndarray:
    prev = np.concatenate([[0.0], pos[:-1]])
    return pos * rs - cost * np.abs(pos - prev)


def sharpe_fast(ret: np.ndarray) -> float:
    sd = np.std(ret, ddof=1)
    return float(np.mean(ret) / sd * np.sqrt(12)) if sd > 0 else np.nan


def make_boot_indices(n: int, n_boot: int = N_BOOT, block_len: int = BLOCK_LEN, seed: int = SEED) -> np.ndarray:
    """循环移动区块 bootstrap 索引矩阵（同一套重采样用于所有方案，保证配对）。"""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    idx = np.empty((n_boot, n), dtype=np.int32)
    base = np.arange(block_len)
    for b in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx[b] = np.concatenate([(s + base) % n for s in starts])[:n]
    return idx


def bootstrap_compare(base_pred: pd.DataFrame, scheme_pred: pd.DataFrame, task: str,
                      boot_idx: np.ndarray) -> dict:
    """对验证期指标计算 scheme - baseline 的配对区块 bootstrap CI / 符号 p。

    改进方向统一为 δ>0 = 方案优于基线：RMSE 取 baseline - scheme，其余取 scheme - baseline。
    """
    b = base_pred.sort_values("date").reset_index(drop=True)
    s = scheme_pred.sort_values("date").reset_index(drop=True)
    assert len(b) == len(s) and (b["date"].to_numpy() == s["date"].to_numpy()).all()
    y_dir = b["target_dir"].to_numpy(dtype=int)
    y_log = b["target_log"].to_numpy(dtype=float)
    rs = b["target_simple"].to_numpy(dtype=float)

    if task == "classification":
        pb, ps = b["pred"].to_numpy(float), s["pred"].to_numpy(float)
        pos_b, pos_s = (pb >= THRESHOLD).astype(float), (ps >= THRESHOLD).astype(float)
        ret_b, ret_s = monthly_ret(pos_b, rs), monthly_ret(pos_s, rs)

        def f(y, p, r):
            return {"AUC": auc_fast(y, p), "Accuracy": float(np.mean((p >= THRESHOLD) == y)),
                    "BalancedAccuracy": bacc_fast(y, p), "Sharpe": sharpe_fast(r)}

        obs_b, obs_s = f(y_dir, pb, ret_b), f(y_dir, ps, ret_s)
        boot_b = {m: np.empty(len(boot_idx)) for m in CLF_BOOT}
        boot_s = {m: np.empty(len(boot_idx)) for m in CLF_BOOT}
        for i, idx in enumerate(boot_idx):
            fb = f(y_dir[idx], pb[idx], ret_b[idx])
            fsv = f(y_dir[idx], ps[idx], ret_s[idx])
            for m in CLF_BOOT:
                boot_b[m][i] = fb[m]
                boot_s[m][i] = fsv[m]
        out = {}
        for m in CLF_BOOT:
            deltas = boot_s[m] - boot_b[m]
            lo, hi = np.percentile(deltas, [5, 95])
            p_two = 2.0 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))
            out[f"boot_delta_{m}"] = float(obs_s[m] - obs_b[m])
            out[f"boot_ci_lo_{m}"] = float(lo)
            out[f"boot_ci_hi_{m}"] = float(hi)
            out[f"boot_p_{m}"] = float(min(1.0, p_two))
        # 附加配对检验：McNemar（准确率）
        mb, mc, mp = mcnemar_test(y_dir, (ps >= THRESHOLD).astype(int), (pb >= THRESHOLD).astype(int))
        out["McNemar_b"] = int(mb); out["McNemar_c"] = int(mc); out["McNemar_p"] = float(mp)
        return out

    # regression
    pb, ps = b["pred"].to_numpy(float), s["pred"].to_numpy(float)
    pos_b, pos_s = (pb > 0).astype(float), (ps > 0).astype(float)
    ret_b, ret_s = monthly_ret(pos_b, rs), monthly_ret(pos_s, rs)

    def g(y, p, r):
        return {"RMSE": rmse_fast(y, p), "R2": r2_fast(y, p),
                "IC_Spearman": ic_spear_fast(y, p), "DA": da_fast(y, p), "Sharpe": sharpe_fast(r)}

    obs_b, obs_s = g(y_log, pb, ret_b), g(y_log, ps, ret_s)
    boot_b = {m: np.empty(len(boot_idx)) for m in REG_BOOT}
    boot_s = {m: np.empty(len(boot_idx)) for m in REG_BOOT}
    for i, idx in enumerate(boot_idx):
        fb = g(y_log[idx], pb[idx], ret_b[idx])
        fsv = g(y_log[idx], ps[idx], ret_s[idx])
        for m in REG_BOOT:
            boot_b[m][i] = fb[m]
            boot_s[m][i] = fsv[m]
    out = {}
    for m in REG_BOOT:
        if m == "RMSE":
            deltas = boot_b[m] - boot_s[m]
            obs_delta = obs_b[m] - obs_s[m]
        else:
            deltas = boot_s[m] - boot_b[m]
            obs_delta = obs_s[m] - obs_b[m]
        lo, hi = np.percentile(deltas, [5, 95])
        p_two = 2.0 * min(np.mean(deltas <= 0), np.mean(deltas >= 0))
        out[f"boot_delta_{m}"] = float(obs_delta)
        out[f"boot_ci_lo_{m}"] = float(lo)
        out[f"boot_ci_hi_{m}"] = float(hi)
        out[f"boot_p_{m}"] = float(min(1.0, p_two))
    dm_stat, dm_p = diebold_mariano(y_log, ps, pb)
    out["DM_stat"] = float(dm_stat)  # <0 表示方案误差更小
    out["DM_p"] = float(dm_p)
    return out


# ---------------------------------------------------------------------------
# 预注册选优规则（只接收验证期列）
# ---------------------------------------------------------------------------
def classify_scheme(row: dict) -> str:
    """按预注册规则给出分类标签（只用验证期列 + test_primary_better 用于事后归类）。"""
    if row.get("is_baseline", False):
        return "baseline"
    if row["val_robust"]:
        return "val_robust+test_ok" if row["test_primary_better"] else "val_robust+test_fail"
    if row["val_moderate"]:
        return "val_moderate+test_ok" if row["test_primary_better"] else "val_moderate"
    if row["test_primary_better"]:
        return "test_only"
    if row["val_d_primary"] > 0:
        return "val_weak"
    return "val_worse"


def select_candidates(val_df: pd.DataFrame) -> dict:
    """预注册选优：只用验证期列（val_df 不得包含测试列）。

    分层：
      T1 = val_robust（主指标改善且 90% 区块 bootstrap CI>0 且早/晚两段都改善
           且 ≥2 个次要指标改善）且 family_consistent（同族方案多数同向）
      T2 = val_robust
      T3 = val_moderate（主指标改善、≥2 个次要指标改善、早/晚至少一段改善）且 family_consistent
    先在 T1 中按验证期主指标改进量取最大；无则 T2；再无则 T3；否则无候选。
    """
    pool = val_df[(~val_df["is_baseline"]) & (val_df["role"].isin(["主要", "补充（起始年必需）", "补充"]))].copy()
    out = {}
    for task, primary in [("classification", CLF_PRIMARY), ("regression", REG_PRIMARY)]:
        sub = pool[pool["task"] == task].copy()
        if len(sub) == 0:
            out[task] = None
            continue
        tiers = [
            ("T1", sub["val_robust"] & sub["family_consistent"]),
            ("T2", sub["val_robust"]),
            ("T3", sub["val_moderate"] & sub["family_consistent"]),
        ]
        chosen = None
        for tier, mask in tiers:
            cand = sub[mask].sort_values("val_d_primary", ascending=False)
            if len(cand):
                r = cand.iloc[0]
                chosen = {
                    "tier": tier, "scheme_id": r["scheme_id"], "cfg_key": r["cfg_key"],
                    "config_label": r["config_label"], "variant": r["variant"],
                    "spec": r["spec"], "role": r["role"],
                    "val_primary_metric": primary,
                    "val_primary": float(r[f"val_{primary}"]),
                    "val_d_primary": float(r["val_d_primary"]),
                    "val_boot_ci": [float(r["boot_ci_lo"]), float(r["boot_ci_hi"])],
                    "val_boot_p": float(r["boot_p"]),
                    "val_early_d_primary": float(r["val_early_d_primary"]),
                    "val_late_d_primary": float(r["val_late_d_primary"]),
                }
                break
        out[task] = chosen
    return out


# ---------------------------------------------------------------------------
# 其它上下文表
# ---------------------------------------------------------------------------
def regime_by_decade(sample: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    rows = []
    s = sample.copy()
    s["decade"] = (s.index.year // 10) * 10
    for dec, g in s.groupby("decade"):
        rs = g["target_simple"].to_numpy(float)
        eq = np.cumprod(1.0 + rs)
        mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1)) if len(eq) else np.nan
        rows.append({
            "decade": f"{dec}s", "months": len(g),
            "up_rate": float(g["target_dir"].mean()),
            "mean_log_ret_pct": float(g["target_log"].mean() * 100),
            "ann_ret_pct": float(g["target_log"].mean() * 1200),
            "ann_vol_pct": float(g["target_log"].std(ddof=1) * np.sqrt(12) * 100),
            "max_drawdown": mdd,
            "ret_1m_autocorr": float(g["ret_1m"].autocorr(1)),
            "corr_ret1m_target": float(np.corrcoef(g["ret_1m"], g["target_log"])[0, 1]),
            "pe10_mean": float(g["pe10"].mean()),
            "long_rate_mean": float(g["long_rate"].mean()),
            "cpi_yoy_mean": float(g["cpi_yoy"].mean()),
            "real_rate_mean": float(g["real_rate"].mean()),
            "vol_12m_mean": float(g["vol_12m"].mean()),
            "div_yield_mean_pct": float(g["dividend_yield"].mean() * 100),
        })
    return pd.DataFrame(rows)


def v1_replication_check(base_metrics_test: pd.DataFrame, base_preds: pd.DataFrame,
                         v1) -> pd.DataFrame:
    """把本脚本扩展窗口基线的测试期结果与 v1 已发布结果核对。"""
    rows = []
    for _, r in base_metrics_test.iterrows():
        cfg = CONFIGS[r["cfg_key"]]
        task, fs, model = cfg["task"], cfg["fs"], cfg["model"]
        sid = r["scheme_id"]
        pred = base_preds[base_preds["scheme_id"] == sid].sort_values("date")
        v1p = v1["pw"]
        v1p = v1p[(v1p["task"] == task) & (v1p["feature_set"] == fs) & (v1p["model"] == model)].sort_values("date")
        m = pred.merge(v1p[["date", "pred", "pred_class"]], on="date", suffixes=("_ours", "_v1"))
        corr = float(np.corrcoef(m["pred_ours"], m["pred_v1"])[0, 1]) if len(m) > 2 else np.nan
        maxdiff = float(np.max(np.abs(m["pred_ours"] - m["pred_v1"]))) if len(m) else np.nan
        m2002 = m[m["date"].dt.year == 2002]
        maxdiff2002 = float(np.max(np.abs(m2002["pred_ours"] - m2002["pred_v1"]))) if len(m2002) else np.nan
        # v1 已发布指标
        vt = v1["metrics_wf_clf"] if task == "classification" else v1["metrics_wf_reg"]
        vrow = vt[(vt["特征集"] == fs) & (vt["模型"] == model)]
        vbt = v1["bt_clf"] if task == "classification" else v1["bt_reg"]
        vbrow = vbt[(vbt["特征集"] == fs) & (vbt["模型"] == model)]
        row = {
            "scheme_id": sid, "task": task, "feature_set": fs, "model": model,
            "pred_corr": corr, "pred_max_abs_diff": maxdiff, "pred_max_abs_diff_2002": maxdiff2002,
            "n_merged": len(m),
        }
        if len(vrow):
            vrow = vrow.iloc[0]
            if task == "classification":
                for k in ["Accuracy", "BalancedAccuracy", "AUC", "PredUpRate"]:
                    row[f"ours_{k}"] = float(r[f"test_{k}"]); row[f"v1_{k}"] = float(vrow[k])
                    row[f"diff_{k}"] = float(r[f"test_{k}"] - vrow[k])
            else:
                for k in ["RMSE", "R2", "IC_Spearman", "DA"]:
                    row[f"ours_{k}"] = float(r[f"test_{k}"]); row[f"v1_{k}"] = float(vrow[k])
                    row[f"diff_{k}"] = float(r[f"test_{k}"] - vrow[k])
        if len(vbrow):
            vbrow = vbrow.iloc[0]
            for k_src, k_dst in [("年化收益(CAGR)", "CAGR"), ("Sharpe", "Sharpe"), ("最大回撤", "MaxDD")]:
                if k_src in vbrow:
                    row[f"ours_{k_dst}"] = float(r[f"test_{k_dst}"])
                    row[f"v1_{k_dst}"] = float(vbrow[k_src])
                    row[f"diff_{k_dst}"] = float(r[f"test_{k_dst}"] - vbrow[k_src])
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="只跑验证期（1980-2002），写入 experiments/c_windows/dev/")
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    subdir = f"{TRACK}/dev" if args.dry_run else TRACK
    end_year = 2002 if args.dry_run else LAST_YEAR
    include_test = not args.dry_run

    d = load_base()
    sample, train, val, test = d["sample"], d["train"], d["val"], d["test"]
    pw, feat = d["pw"], d["feat"]
    print(f"[c_windows] sample={sample.shape} train={len(train)} val={len(val)} test={len(test)}")
    print(f"[c_windows] dry_run={args.dry_run} end_year={end_year}")

    timing = {"warmup_seconds": 0.0, "scheme_fit_seconds": {}, "n_fits": {}}

    # ---- HistGBDT 首次调用有一次性初始化开销，先预热并单独计时 ----
    t0 = time.perf_counter()
    warm_est, _ = get_estimator("clf_full_HistGBDT")
    warm_est.fit(sample[FEATURE_SETS["full"]].iloc[:300], sample["target_dir"].iloc[:300])
    timing["warmup_seconds"] = time.perf_counter() - t0
    print(f"[c_windows] warmup {timing['warmup_seconds']:.2f}s")

    # ---- 1. 构建所有唯一方案 ----
    # 每个方案记录首次出现的 family；baseline 记 'baseline'
    schemes = {}
    for fam, (cfg_keys, variants) in FAMILIES.items():
        for cfg_key in cfg_keys:
            for variant in variants:
                sid = scheme_id(cfg_key, variant)
                if sid not in schemes:
                    schemes[sid] = {"cfg_key": cfg_key, "variant": variant, "family": fam}
    print(f"[c_windows] unique schemes: {len(schemes)}")

    # ---- 2. 运行所有方案（年度/半年/季度生成块） ----
    blocks_by_freq = {f: make_blocks(f, FIRST_YEAR, end_year) for f in ["annual", "semiannual", "quarterly"]}
    all_preds, all_meta = [], []
    scheme_seconds = {}
    for sid, info in schemes.items():
        cfg_key, variant = info["cfg_key"], info["variant"]
        fam = "baseline" if variant == "base" else info["family"]
        freq = VARIANT_SPECS[variant][0]
        t0 = time.perf_counter()
        pred, meta = run_scheme(sample, cfg_key, variant, blocks_by_freq[freq], family=fam)
        dt = time.perf_counter() - t0
        scheme_seconds[sid] = dt
        timing["scheme_fit_seconds"][sid] = float(meta["fit_seconds"].sum())
        timing["n_fits"][sid] = int(len(meta))
        all_preds.append(pred)
        all_meta.append(meta)
        n_val = int(((pred["date"] >= VAL_START) & (pred["date"] <= VAL_END)).sum())
        n_test = int(((pred["date"] >= TEST_START) & (pred["date"] <= TEST_END)).sum())
        assert n_val == 256, (sid, n_val)
        if include_test:
            assert n_test == 257, (sid, n_test)
        print(f"  {sid:36s} fits={len(meta):3d} time={dt:5.1f}s n_val={n_val}"
              + (f" n_test={n_test}" if include_test else ""))

    preds_all = pd.concat(all_preds, ignore_index=True)
    meta_all = pd.concat(all_meta, ignore_index=True)
    # 仅保留验证/测试覆盖的月份（1980-10 起）
    preds_all = preds_all[preds_all["date"] >= VAL_START].reset_index(drop=True)
    # 方案元数据
    scheme_rows = []
    for sid, info in schemes.items():
        cfg = CONFIGS[info["cfg_key"]]
        variant = info["variant"]
        freq, window, start_year, half_life, desc = VARIANT_SPECS[variant]
        scheme_rows.append({
            "scheme_id": sid, "cfg_key": info["cfg_key"], "config_label": cfg["label"],
            "task": cfg["task"], "feature_set": cfg["fs"], "model": cfg["model"],
            "role": cfg["role"],
            "family": "baseline" if variant == "base" else info["family"],
            "family_cn": FAMILY_CN["baseline" if variant == "base" else info["family"]],
            "variant": variant, "is_baseline": variant == "base",
            "freq": freq, "window_years": window, "start_year": start_year,
            "half_life_years": half_life, "spec": desc,
            "params": str(BEST_PARAMS[(cfg["task"], cfg["fs"], cfg["model"])]),
        })
    schemes_df = pd.DataFrame(scheme_rows).sort_values(["task", "cfg_key", "is_baseline", "variant"]).reset_index(drop=True)
    timing["scheme_wall_seconds"] = scheme_seconds

    # ---- 3. 参考基线 ----
    ref_blocks = blocks_by_freq["annual"]
    refs = {k: run_reference(sample, k, ref_blocks) for k in ["AlwaysUp", "HistMean", "Zero"]}
    ref_rows = []
    for kind, pred in refs.items():
        task = "classification" if kind == "AlwaysUp" else "regression"
        for per, (s, e) in [("val", (VAL_START, VAL_END))] + ([("test", (TEST_START, TEST_END))] if include_test else []):
            m = eval_reference(pred, task, kind, s, e, f"ref__{kind}")
            m["period"] = per
            ref_rows.append(m)
    for per, (s, e) in [("val", (VAL_START, VAL_END))] + ([("test", (TEST_START, TEST_END))] if include_test else []):
        m = buy_hold_metrics(refs["AlwaysUp"], s, e)
        m["period"] = per
        ref_rows.append(m)
    refs_df = pd.DataFrame(ref_rows)

    # ---- 4. 指标：全期（val / test）与子期 ----
    periods = [("val", VAL_START, VAL_END)]
    if include_test:
        periods.append(("test", TEST_START, TEST_END))
    for k, (s, e) in SUB_PERIODS.items():
        if include_test or k.startswith("val"):
            periods.append((k, pd.Timestamp(s), pd.Timestamp(e)))

    metrics_rows = []
    meta_lookup = schemes_df.set_index("scheme_id")
    for sid, g in preds_all.groupby("scheme_id", sort=False):
        task = meta_lookup.loc[sid, "task"]
        for per, s, e in periods:
            m = metrics_for(g, task, s, e, scheme_name=sid)
            m["task"] = task
            m["period"] = per
            metrics_rows.append(m)
    metrics_long = pd.DataFrame(metrics_rows)
    # 宽表：val / test / 子期
    key_metrics = CLF_METRICS + REG_METRICS + BT_METRICS
    val_core = metrics_long[metrics_long["period"] == "val"].set_index("scheme_id")
    val_early = metrics_long[metrics_long["period"] == "val_early"].set_index("scheme_id")
    val_late = metrics_long[metrics_long["period"] == "val_late"].set_index("scheme_id")
    cols_exist = [c for c in key_metrics if c in val_core.columns]
    val_wide = val_core[cols_exist].copy()
    val_wide.columns = [f"val_{c}" for c in val_wide.columns]
    if include_test:
        test_core = metrics_long[metrics_long["period"] == "test"].set_index("scheme_id")
        test_wide = test_core[cols_exist].copy()
        test_wide.columns = [f"test_{c}" for c in test_wide.columns]
        test_early = metrics_long[metrics_long["period"] == "test_early"].set_index("scheme_id")
        test_late = metrics_long[metrics_long["period"] == "test_late"].set_index("scheme_id")
    else:
        test_wide = test_early = test_late = None

    # ---- 5. 配对 bootstrap（验证期）+ 检验 + 相对基线 delta ----
    boot_idx = make_boot_indices(256)
    # 各配置的基线验证期预测
    base_val = {}
    for cfg_key in CONFIGS:
        sid = scheme_id(cfg_key, "base")
        bp = preds_all[preds_all["scheme_id"] == sid]
        base_val[cfg_key] = bp[(bp["date"] >= VAL_START) & (bp["date"] <= VAL_END)].sort_values("date").reset_index(drop=True)

    rows = []
    n_done = 0
    for _, srow in schemes_df.iterrows():
        sid, cfg_key, variant = srow["scheme_id"], srow["cfg_key"], srow["variant"]
        task = srow["task"]
        primary = CLF_PRIMARY if task == "classification" else REG_PRIMARY
        secondary = CLF_SECONDARY if task == "classification" else REG_SECONDARY
        is_base = bool(srow["is_baseline"])
        row = srow.to_dict()
        row.update({f"val_{c}": val_wide.loc[sid, f"val_{c}"] for c in cols_exist})
        if include_test:
            row.update({f"test_{c}": test_wide.loc[sid, f"test_{c}"] for c in cols_exist})
        # 子期主指标
        row["val_early_primary"] = val_early.loc[sid, primary]
        row["val_late_primary"] = val_late.loc[sid, primary]
        if include_test:
            row["test_early_primary"] = test_early.loc[sid, primary]
            row["test_late_primary"] = test_late.loc[sid, primary]
        # 相对基线
        base_row = val_wide.loc[scheme_id(cfg_key, "base")]
        row["val_d_primary"] = (base_row[f"val_{primary}"] - row[f"val_{primary}"]) if primary == "RMSE" else (row[f"val_{primary}"] - base_row[f"val_{primary}"])
        for m in secondary + [primary]:
            if m == primary:
                continue
            row[f"val_d_{m}"] = row[f"val_{m}"] - base_row[f"val_{m}"]
        row["val_early_d_primary"] = (
            val_early.loc[scheme_id(cfg_key, "base"), primary] - row["val_early_primary"]
            if primary == "RMSE" else row["val_early_primary"] - val_early.loc[scheme_id(cfg_key, "base"), primary]
        )
        row["val_late_d_primary"] = (
            val_late.loc[scheme_id(cfg_key, "base"), primary] - row["val_late_primary"]
            if primary == "RMSE" else row["val_late_primary"] - val_late.loc[scheme_id(cfg_key, "base"), primary]
        )
        if include_test:
            base_test = test_wide.loc[scheme_id(cfg_key, "base")]
            row["test_d_primary"] = (base_test[f"test_{primary}"] - row[f"test_{primary}"]) if primary == "RMSE" else (row[f"test_{primary}"] - base_test[f"test_{primary}"])
            for m in secondary + [primary]:
                if m == primary:
                    continue
                row[f"test_d_{m}"] = row[f"test_{m}"] - base_test[f"test_{m}"]
            row["test_early_d_primary"] = (
                test_early.loc[scheme_id(cfg_key, "base"), primary] - row["test_early_primary"]
                if primary == "RMSE" else row["test_early_primary"] - test_early.loc[scheme_id(cfg_key, "base"), primary]
            )
            row["test_late_d_primary"] = (
                test_late.loc[scheme_id(cfg_key, "base"), primary] - row["test_late_primary"]
                if primary == "RMSE" else row["test_late_primary"] - test_late.loc[scheme_id(cfg_key, "base"), primary]
            )

        # bootstrap & 检验
        if not is_base:
            sp = preds_all[preds_all["scheme_id"] == sid]
            sp_val = sp[(sp["date"] >= VAL_START) & (sp["date"] <= VAL_END)].sort_values("date").reset_index(drop=True)
            bt_res = bootstrap_compare(base_val[cfg_key], sp_val, task, boot_idx)
            row.update(bt_res)
            row["boot_delta_primary"] = bt_res[f"boot_delta_{primary}"]
            row["boot_ci_lo"] = bt_res[f"boot_ci_lo_{primary}"]
            row["boot_ci_hi"] = bt_res[f"boot_ci_hi_{primary}"]
            row["boot_p"] = bt_res[f"boot_p_{primary}"]
        else:
            row.update({f"boot_delta_{m}": 0.0 for m in (CLF_BOOT if task == "classification" else REG_BOOT)})
            row.update({f"boot_ci_lo_{m}": 0.0 for m in (CLF_BOOT if task == "classification" else REG_BOOT)})
            row.update({f"boot_ci_hi_{m}": 0.0 for m in (CLF_BOOT if task == "classification" else REG_BOOT)})
            row.update({f"boot_p_{m}": 1.0 for m in (CLF_BOOT if task == "classification" else REG_BOOT)})
            row.update({"boot_delta_primary": 0.0, "boot_ci_lo": 0.0, "boot_ci_hi": 0.0, "boot_p": 1.0})
            if task == "classification":
                row.update({"McNemar_b": 0, "McNemar_c": 0, "McNemar_p": 1.0})
            else:
                row.update({"DM_stat": 0.0, "DM_p": 1.0})

        # ---- 预注册标志（仅验证期）----
        d_prim = float(row["val_d_primary"])
        boot_sig = (not is_base) and (row["boot_ci_lo"] > 0)
        early_better = d_prim > 0 and row["val_early_d_primary"] > 0
        late_better = d_prim > 0 and row["val_late_d_primary"] > 0
        sec_better = [m for m in secondary if row[f"val_d_{m}"] > 0]
        row["val_n_secondary_better"] = len(sec_better)
        row["val_secondary_better_list"] = ",".join(sec_better)
        row["secondary_good"] = len(sec_better) >= 2
        row["val_primary_better"] = (not is_base) and d_prim > 0
        row["val_boot_sig10"] = bool(boot_sig)
        row["val_early_better"] = bool(early_better)
        row["val_late_better"] = bool(late_better)
        row["val_robust"] = bool((not is_base) and d_prim > 0 and boot_sig and early_better and late_better and row["secondary_good"])
        row["val_moderate"] = bool((not is_base) and d_prim > 0 and (early_better or late_better) and row["secondary_good"])
        if include_test:
            row["test_primary_better"] = (not is_base) and (row["test_d_primary"] > 0)
            row["test_n_secondary_better"] = int(sum(row[f"test_d_{m}"] > 0 for m in secondary))
        else:
            row["test_primary_better"] = False
        rows.append(row)
        n_done += 1
        if n_done % 10 == 0 or n_done == len(schemes_df):
            print(f"  evaluated {n_done}/{len(schemes_df)}")

    res = pd.DataFrame(rows)
    # family consistency：同一 (family, cfg_key) 内非基线方案的主指标改进方向是否一致
    def fam_stats(g):
        nonbase = g[~g["is_baseline"]]
        n = len(nonbase)
        n_better = int((nonbase["val_d_primary"] > 0).sum())
        mean_d = float(nonbase["val_d_primary"].mean()) if n else np.nan
        consistent = bool(n >= 2 and n_better >= max(2, int(np.ceil(0.5 * n))) and mean_d > 0)
        med_d = float(nonbase["val_d_primary"].median()) if n else np.nan
        return pd.Series({
            "family_n_variants": n, "family_n_better": n_better,
            "family_frac_better": n_better / n if n else np.nan,
            "family_mean_d_primary": mean_d, "family_median_d_primary": med_d,
            "family_consistent": consistent,
        })
    fs = res[~res["is_baseline"]].groupby(["family", "cfg_key"]).apply(fam_stats, include_groups=False).reset_index()
    res = res.merge(fs, on=["family", "cfg_key"], how="left")
    res.loc[res["is_baseline"], ["family_n_variants", "family_n_better", "family_frac_better",
                                  "family_mean_d_primary", "family_median_d_primary"]] = np.nan
    res.loc[res["is_baseline"], "family_consistent"] = False
    res["family_consistent"] = res["family_consistent"].fillna(False).astype(bool)

    # ---- 6. 预注册选优（只用验证期列）----
    val_only_cols = [c for c in res.columns if not c.startswith("test") and c != "test_primary_better"]
    selection = select_candidates(res[val_only_cols].copy())
    # 选优之后再并入测试结果，仅用于报告
    selected_ids = [v["scheme_id"] for v in selection.values() if v]
    for task in ["classification", "regression"]:
        cand = selection.get(task)
        if cand and include_test:
            r = res[res["scheme_id"] == cand["scheme_id"]].iloc[0]
            cand["test_primary_metric"] = cand["val_primary_metric"]
            cand["test_primary"] = float(r[f"test_{cand['val_primary_metric']}"])
            cand["test_d_primary"] = float(r["test_d_primary"])
            cand["test_primary_better"] = bool(r["test_primary_better"])
            cand["test_n_secondary_better"] = int(r["test_n_secondary_better"])
            cand["test_deltas"] = {m: float(r[f"test_d_{m}"]) for m in (CLF_SECONDARY if task == "classification" else REG_SECONDARY)}
    # 事后归类标签
    res["class"] = res.apply(classify_scheme, axis=1)

    # ---- 7. 保存 ----
    print("[c_windows] saving results ...")
    save_df(schemes_df, subdir, "schemes.csv")
    save_df(meta_all, subdir, "block_meta.csv")
    save_df(preds_all, subdir, "predictions_all.csv")
    save_df(metrics_long, subdir, "metrics_long.csv")
    save_df(val_wide.reset_index(), subdir, "metrics_val.csv")
    if include_test:
        save_df(test_wide.reset_index(), subdir, "metrics_test.csv")
    save_df(refs_df, subdir, "reference_metrics.csv")
    save_df(res, subdir, "comparison_val_test.csv")

    # family 子表（含基线行）
    for fam in FAMILIES:
        rows_f = []
        for cfg_key in FAMILIES[fam][0]:
            for variant in FAMILIES[fam][1]:
                sid = scheme_id(cfg_key, variant)
                r = res[res["scheme_id"] == sid].iloc[0].to_dict()
                r["family_view"] = fam
                rows_f.append(r)
        fdf = pd.DataFrame(rows_f)
        save_df(fdf, subdir, f"family_{fam}.csv")

    # 逐年指标
    yearly_rows = []
    for sid, g in preds_all.groupby("scheme_id", sort=False):
        task = meta_lookup.loc[sid, "task"]
        g = g.copy()
        g["year"] = g["date"].dt.year
        for yr, gy in g.groupby("year"):
            gy = gy.sort_values("date")
            r = {"scheme_id": sid, "cfg_key": meta_lookup.loc[sid, "cfg_key"],
                 "variant": meta_lookup.loc[sid, "variant"], "task": task,
                 "year": int(yr), "period": "val" if yr <= 2001 else "test", "n": len(gy),
                 "up_rate": float(gy["target_dir"].mean())}
            if task == "classification":
                cm = eval_classification(gy["target_dir"], gy["pred"], THRESHOLD)
                r.update({"Accuracy": cm["Accuracy"], "BalancedAccuracy": cm["BalancedAccuracy"],
                          "AUC": cm["AUC"] if gy["target_dir"].nunique() > 1 else np.nan,
                          "PredUpRate": cm["PredUpRate"]})
            else:
                rm = eval_regression(gy["target_log"], gy["pred"])
                r.update({"RMSE": rm["RMSE"], "R2": rm["R2"], "IC_Spearman": rm["IC_Spearman"], "DA": rm["DA"]})
            yearly_rows.append(r)
    yearly_df = pd.DataFrame(yearly_rows)
    save_df(yearly_df, subdir, "yearly_metrics_all.csv")

    # 体制/年代统计
    regime = regime_by_decade(sample, feat)
    save_df(regime, subdir, "regime_by_decade.csv")

    # v1 核对（仅非 dry-run）
    if include_test:
        v1 = {
            "pw": pw,
            "metrics_wf_clf": pd.read_csv(ROOT / "outputs/results/metrics_wf_classification.csv"),
            "metrics_wf_reg": pd.read_csv(ROOT / "outputs/results/metrics_wf_regression.csv"),
            "bt_clf": pd.read_csv(ROOT / "outputs/results/backtest_all_classifiers.csv"),
            "bt_reg": pd.read_csv(ROOT / "outputs/results/backtest_all_regression.csv"),
        }
        base_res = res[res["is_baseline"]].copy()
        v1chk = v1_replication_check(base_res, preds_all, v1)
        save_df(v1chk, subdir, "v1_replication_check.csv")

    # 选优结果
    sel_out = {
        "rule": (
            "仅使用验证期（1980-10–2002-01）walk-forward 指标；主指标：分类 AUC、回归 RMSE。"
            "δ>0 表示优于同配置扩展窗口基线（RMSE 取基线-方案）。"
            "val_robust：主指标改善 且 90% 配对移动区块 bootstrap CI 下界>0（12月区块,1000次）"
            " 且 val_early/val_late 均改善 且 ≥2 个次要指标改善"
            "（分类：Acc/BalAcc/Sharpe/MaxDD；回归：R²/IC_Spearman/DA/Sharpe）。"
            "T1=val_robust且同族一致；T2=val_robust；T3=val_moderate且同族一致；"
            "同层内取验证期主指标改进量最大者。测试集结果在选优后仅作报告。"
        ),
        "selection": selection,
        "test_included": include_test,
    }
    save_json(sel_out, subdir, "selected_candidates.json")

    # 计时与元数据
    timing["total_seconds"] = time.perf_counter() - t_all0
    timing["n_schemes"] = len(schemes)
    timing["total_fits"] = int(sum(timing["n_fits"].values()))
    save_json(timing, subdir, "timing.json")
    meta_run = {
        "track": TRACK,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "seed": SEED,
        "dry_run": args.dry_run,
        "sample": {"start": str(sample.index.min().date()), "end": str(sample.index.max().date()), "months": len(sample)},
        "split": {
            "train": [str(train.index.min().date()), str(train.index.max().date()), len(train)],
            "val": [str(val.index.min().date()), str(val.index.max().date()), len(val)],
            "test": [str(test.index.min().date()), str(test.index.max().date()), len(test)],
        },
        "walk_forward": {
            "first_year": FIRST_YEAR, "last_year": end_year,
            "rule": "预测日历年Y时训练截止Y-1-12；季度/半年区块训练截止区块首月前一个月",
            "rolling_definition": "[fit_end 往前 N 年整, fit_end]（N*12 个月）",
            "start_year": "扩展窗口下界 1946-01 或 1970-01",
            "weighting": "w=0.5**(months_to_fit_end/(12*HL))，归一化均值1；scaler与model均加权",
        },
        "cost": COST, "threshold": THRESHOLD,
        "bootstrap": {"n_boot": N_BOOT, "block_len": BLOCK_LEN, "seed": SEED, "type": "circular moving block, paired"},
        "n_schemes": len(schemes),
        "n_fits": int(sum(timing["n_fits"].values())),
        "total_seconds": timing["total_seconds"],
        "hyperparams_source": "outputs/results/best_params.csv (v1 验证集最优，固定不重调)",
    }
    save_json(meta_run, subdir, "run_metadata.json")

    # ---- 8. 控制台摘要 ----
    def fmt(x, nd=3):
        return "nan" if pd.isna(x) else f"{x:.{nd}f}"

    print("\n================ VALIDATION (1980-10..2002-01, 256m) ================")
    if include_test:
        print("\n================ TEST (2002-02..2023-06, 257m) ================")
    for fam in FAMILIES:
        print(f"\n--- family: {fam} ({FAMILY_CN[fam]}) ---")
        sub = res[res["scheme_id"].isin([scheme_id(c, v) for c in FAMILIES[fam][0] for v in FAMILIES[fam][1]])]
        for cfg_key in FAMILIES[fam][0]:
            print(f"  [{cfg_key}] {CONFIGS[cfg_key]['label']} ({CONFIGS[cfg_key]['role']})")
            for variant in FAMILIES[fam][1]:
                sid = scheme_id(cfg_key, variant)
                r = sub[sub["scheme_id"] == sid].iloc[0]
                if r["task"] == "classification":
                    s = (f"    {variant:9s} val Acc={fmt(r['val_Accuracy'])} BAcc={fmt(r['val_BalancedAccuracy'])} "
                         f"AUC={fmt(r['val_AUC'])} dAUC={fmt(r['val_d_primary'],4)} "
                         f"Sharpe={fmt(r['val_Sharpe'])} MDD={fmt(r['val_MaxDD'])} "
                         f"CI=[{fmt(r['boot_ci_lo'],4)},{fmt(r['boot_ci_hi'],4)}]")
                    if include_test:
                        s += (f" | test Acc={fmt(r['test_Accuracy'])} AUC={fmt(r['test_AUC'])} "
                              f"dAUC={fmt(r['test_d_primary'],4)} Sharpe={fmt(r['test_Sharpe'])} "
                              f"MDD={fmt(r['test_MaxDD'])}")
                else:
                    s = (f"    {variant:9s} val RMSE={fmt(r['val_RMSE'],4)} R2={fmt(r['val_R2'])} "
                         f"IC={fmt(r['val_IC_Spearman'])} DA={fmt(r['val_DA'])} "
                         f"dRMSE={fmt(r['val_d_primary'],4)} Sharpe={fmt(r['val_Sharpe'])} "
                         f"CI=[{fmt(r['boot_ci_lo'],4)},{fmt(r['boot_ci_hi'],4)}]")
                    if include_test:
                        s += (f" | test RMSE={fmt(r['test_RMSE'],4)} R2={fmt(r['test_R2'])} "
                              f"IC={fmt(r['test_IC_Spearman'])} dRMSE={fmt(r['test_d_primary'],4)} "
                              f"Sharpe={fmt(r['test_Sharpe'])}")
                print(s + f"  class={r['class']}")

    print("\n--- selected candidates (val-only rule) ---")
    print(json.dumps(selection, ensure_ascii=False, indent=2))
    print(f"\n[c_windows] done. total {timing['total_seconds']:.1f}s, fits={timing['total_fits']}, schemes={len(schemes)}")
    print(f"[c_windows] outputs -> {EXP / subdir / 'results'}")


if __name__ == "__main__":
    main()
