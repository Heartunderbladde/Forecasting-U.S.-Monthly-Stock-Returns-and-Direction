"""改进实验共享工具：数据、预测、阈值、集成、回测与结果落盘。

约定
----
* 所有实验只写 `experiments/`，不修改 `src/`、主 `outputs/` 或 v1 快照。
* 任何用于最终结论的规则/参数须在验证集（1980-10–2002-01）或历史滚动窗口上选择；
  测试集（2002-02–2023-06）只用于报告最终效果，不得用于挑参数。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from src.backtest import build_strategy, buy_hold_summary, strategy_summary
from src.config import COST_GRID, FEATURE_SETS, RES_DIR, ROOT, SWITCH_COST
from src.data import clean_raw, build_features, get_main_sample, load_raw, split_sample
from src.modeling import (
    MODEL_LABELS, TARGETS, clf_metrics, model_specs, reg_metrics,
)

EXP = ROOT / "experiments"


def load_base():
    """返回原始/清洗/特征/主样本/切分与 v1 预测。"""
    raw = load_raw()
    cleaned = clean_raw(raw)
    feat = build_features(cleaned)
    sample = get_main_sample(feat)
    train, val, test = split_sample(sample)
    pw = pd.read_csv(RES_DIR / "predictions_walkforward.csv", parse_dates=["date"])
    ps = pd.read_csv(RES_DIR / "predictions_static.csv", parse_dates=["date"])
    meta = json.loads((RES_DIR / "run_metadata.json").read_text(encoding="utf-8"))
    return {
        "raw": raw, "cleaned": cleaned, "feat": feat, "sample": sample,
        "train": train, "val": val, "test": test,
        "pw": pw, "ps": ps, "meta": meta,
        "best_cfg": meta["best_cfg"],
    }


def save_df(df: pd.DataFrame, subdir: str, name: str):
    out = EXP / subdir / "results"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / name, index=False, encoding="utf-8-sig")
    return out / name


def save_json(obj, subdir: str, name: str):
    out = EXP / subdir / "results"
    out.mkdir(parents=True, exist_ok=True)
    def native(o):
        if isinstance(o, dict):
            return {str(k): native(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [native(v) for v in o]
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    (out / name).write_text(json.dumps(native(obj), ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# 预测工具
# ---------------------------------------------------------------------------
def predict_est(est, X, task: str):
    return est.predict(X) if task == "regression" else est.predict_proba(X)[:, 1]


def fit_predict_static(trainval, pred_df, cols, task, estimator):
    """在 train+val 拟合，对给定数据框一次性预测。"""
    est = clone(estimator)
    est.fit(trainval[cols], trainval[TARGETS[task]])
    pred = predict_est(est, pred_df[cols], task)
    return est, pred


def fit_predict_val(train, val, cols, task, estimator):
    est = clone(estimator)
    est.fit(train[cols], train[TARGETS[task]])
    pred = predict_est(est, val[cols], task)
    return est, pred


def wf_predict(sample, test, cols, task, estimator, pred_col: str = "pred"):
    """年度扩展窗口 walk-forward（与 v1 相同规则）。

    预测 Y 年时，训练样本截至该年首个测试月的前一个月。
    estimator 可为已实例化的 sklearn 估计器（会 clone）。
    返回 DataFrame(date, pred, pred_class, target_log, target_simple, target_dir)。
    """
    parts = []
    for year in sorted(test.index.year.unique()):
        test_year = test[test.index.year == year]
        first = test_year.index.min()
        fit_df = sample.loc[: first - pd.DateOffset(months=1)]
        est = clone(estimator)
        est.fit(fit_df[cols], fit_df[TARGETS[task]])
        pred = predict_est(est, test_year[cols], task)
        pclass = ((pred > 0) if task == "regression" else (pred >= 0.5)).astype(int)
        parts.append(pd.DataFrame({
            "date": test_year.index, "pred": pred, "pred_class": pclass,
            "target_log": test_year["target_log"].to_numpy(),
            "target_simple": test_year["target_simple"].to_numpy(),
            "target_dir": test_year["target_dir"].to_numpy().astype(int),
        }))
    df = pd.concat(parts, ignore_index=True)
    if pred_col != "pred":
        df = df.rename(columns={"pred": pred_col})
    return df


def make_pred_frame(dates, pred, actual: pd.DataFrame, task: str, threshold: float = 0.5):
    p = pd.Series(pred, index=dates) if not isinstance(pred, pd.Series) else pred
    a = actual.reindex(p.index)
    pclass = (p >= threshold).astype(int) if task == "classification" else (p > 0).astype(int)
    return pd.DataFrame({
        "date": p.index, "pred": p.to_numpy(), "pred_class": pclass.to_numpy(),
        "target_log": a["target_log"].to_numpy(),
        "target_simple": a["target_simple"].to_numpy(),
        "target_dir": a["target_dir"].to_numpy().astype(int),
    })


# ---------------------------------------------------------------------------
# 指标
# ---------------------------------------------------------------------------
def eval_classification(y_true, prob, threshold: float = 0.5) -> dict:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(prob, dtype=float)
    pred = (p >= threshold).astype(int)
    m = clf_metrics(y, p, threshold=threshold)
    m["threshold"] = float(threshold)
    return m


def eval_regression(y_true, pred) -> dict:
    return reg_metrics(y_true, pred)


def bt_from_pred_series(pred_df: pd.DataFrame, threshold: float = 0.5,
                        cost: float = SWITCH_COST) -> dict:
    """对预测表按阈值生成 long-cash 回测指标。"""
    g = pred_df.sort_values("date").copy()
    if "pred" in g.columns:
        g["pred_class"] = (g["pred"] >= threshold).astype(int)
    st = build_strategy(g, cost)
    m = strategy_summary(st, cost)
    m["threshold"] = float(threshold)
    m["cost"] = float(cost)
    return m


def bt_from_positions(pred_df: pd.DataFrame, position_series: pd.Series,
                      cost: float = SWITCH_COST) -> dict:
    """用自定义仓位（0–1）回测；position_series 与 pred_df 按 date 对齐。"""
    g = pred_df.sort_values("date").reset_index(drop=True)
    pos = pd.Series(position_series).reindex(g["date"]).to_numpy(dtype=float)
    pos = np.nan_to_num(pos, nan=0.0)
    prev = np.concatenate([[0.0], pos[:-1]])
    sw = np.abs(pos - prev)
    ret = pos * g["target_simple"].to_numpy(dtype=float) - cost * sw
    eq = np.cumprod(1 + ret)
    n = len(ret)
    years = n / 12
    cagr = eq[-1] ** (12 / n) - 1 if n else np.nan
    vol = np.std(ret, ddof=1) * np.sqrt(12) if n > 1 else np.nan
    sharpe = np.mean(ret) / np.std(ret, ddof=1) * np.sqrt(12) if n > 1 and np.std(ret, ddof=1) > 0 else np.nan
    mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1))
    return {
        "累计收益": float(eq[-1] - 1), "年化收益(CAGR)": float(cagr), "年化波动": float(vol),
        "Sharpe": float(sharpe), "最大回撤": mdd,
        "Calmar": float(cagr / abs(mdd)) if mdd < 0 else np.nan,
        "持仓比例": float(np.mean(pos)), "换仓次数": int(np.sum(sw > 1e-9)),
        "累计成本": float(np.sum(sw) * cost), "月胜率": float(np.mean(ret > 0)),
    }


def best_threshold_by(y_true, prob, criterion: str = "balanced_acc",
                      grid=None, min_pred_up: float | None = None) -> tuple[float, pd.DataFrame]:
    """在给定数据（必须为验证集）上扫描阈值，按给定准则选最优阈值。"""
    if grid is None:
        grid = np.round(np.arange(0.25, 0.76, 0.025), 3)
    rows = []
    for t in grid:
        pred = (np.asarray(prob) >= t).astype(int)
        acc = accuracy_score(y_true, pred)
        bacc = balanced_accuracy_score(y_true, pred)
        rows.append({"threshold": float(t), "accuracy": float(acc),
                     "balanced_acc": float(bacc), "pred_up_rate": float(pred.mean())})
    df = pd.DataFrame(rows)
    if min_pred_up is not None:
        df = df[df["pred_up_rate"] >= min_pred_up]
    col = {"accuracy": "accuracy", "balanced_acc": "balanced_acc"}.get(criterion, criterion)
    row = df.loc[df[col].idxmax()]
    return float(row["threshold"]), pd.DataFrame(rows)


def threshold_scan_with_bt(y_true, prob, dates, target_simple, target_log, target_dir,
                           grid=None, cost: float = SWITCH_COST) -> pd.DataFrame:
    if grid is None:
        grid = np.round(np.arange(0.30, 0.71, 0.025), 3)
    rows = []
    actual = pd.DataFrame({"target_simple": target_simple, "target_log": target_log,
                           "target_dir": target_dir}, index=dates)
    for t in grid:
        pf = make_pred_frame(dates, prob, actual, "classification", threshold=t)
        m = bt_from_pred_series(pf, threshold=t, cost=cost)
        cm = clf_metrics(y_true, prob, threshold=t)
        rows.append({"threshold": float(t), "accuracy": cm["Accuracy"],
                     "balanced_acc": cm["BalancedAccuracy"], "pred_up_rate": cm["PredUpRate"],
                     "CAGR": m["年化收益(CAGR)"], "Sharpe": m["Sharpe"], "MaxDD": m["最大回撤"],
                     "exposure": m["持仓比例"], "switches": m["换仓次数"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# MA(1) 时间聚合特征（由月均价引起的 MA(1) 结构）
# ---------------------------------------------------------------------------
def ma1_walkforward_forecast(returns: pd.Series, min_obs: int = 24, theta_grid=None):
    """对月度收益序列生成因果的 MA(1) 一步预测与当期创新。

    参数
    ----
    returns : Series（索引为月末日期；值为百分比或小数均可，尺度不影响）
    每年初仅用上一年及以前的数据估计 (c, theta)；年内按时间递推创新。
    行 t 的 `ma1_forecast` = c + θ·ε_t，预测 r_{t+1}（与项目目标 t→t+1 对齐）；
    `ma1_innov` = ε_t（截至 t 已知）。
    返回 DataFrame(index=returns.index, ma1_forecast, ma1_innov, ma1_theta)。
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

    # 初始（首个年度）用可用历史估计；若不足 min_obs，使用 c=均值, theta=0
    params = {}
    for year in years:
        hist = r.loc[: f"{year - 1}-12-31"].dropna()
        if len(hist) >= min_obs:
            c0 = hist.mean()
            best = None
            arr = hist.to_numpy()
            for th in theta_grid:
                eps = lfilter([1.0], [1.0, th], arr - c0)
                sse = float(np.sum(eps * eps))
                if best is None or sse < best[0]:
                    best = (sse, th)
            params[year] = (c0, float(best[1]))
        elif len(hist) > 0:
            params[year] = (float(hist.mean()), 0.0)
        else:
            params[year] = (0.0, 0.0)

    # 全序列递推：年初切换参数；每年初用当年参数重新初始化 e_prev（用训练末月历史创新）
    eps_hist = pd.Series(index=idx, dtype=float)
    last_eps = 0.0
    for year in years:
        c, th = params[year]
        mask = idx.year == year
        # 用全部之前数据重新推算训练末月创新（保证与当年参数一致）
        hist_before = r.loc[: f"{year - 1}-12-31"].dropna()
        if len(hist_before) > 0:
            e_hist = lfilter([1.0], [1.0, th], hist_before.to_numpy() - c)
            last_eps = float(e_hist[-1])
        for d in idx[mask]:
            x = r.loc[d]
            e = x - c - th * last_eps          # 当期创新 ε_t
            forecast.loc[d] = c + th * e       # 对下一月 r_{t+1} 的最优线性预测（行 t 已知）
            innov.loc[d] = e
            eps_hist.loc[d] = e
            last_eps = e
            theta_out.loc[d] = th
    return pd.DataFrame({"ma1_forecast": forecast, "ma1_innov": innov, "ma1_theta": theta_out}, index=idx)


if __name__ == "__main__":
    d = load_base()
    print("sample", d["sample"].shape, "train/val/test", len(d["train"]), len(d["val"]), len(d["test"]))
    print("best cfg", d["best_cfg"])
