"""Track d_features：主流程之外的事后探索性诊断（明确标注，不可用于选参）。

内容
----
1) 额外对比：相对 v1 的 full 特征集（而不只是同模型 val 最优基线）的显著性；
2) 子区间回测（2002–2012 / 2013–2023），检查收益是否集中在单一区间；
3) 测试集上的正则化敏感性诊断（**以测试集评估，仅用于风险解释**；
   存在过拟合风险，不可直接采纳）；
4) price_macro 特征在训练集上的相关矩阵（供共线性解释）。

所有结果写入 experiments/d_features/results/，并在 CSV 的 note 列标注性质。
运行：项目根目录下 `python experiments/d_features/extra_exploratory.py`
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "d_features"))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (
    bt_from_pred_series, eval_classification, eval_regression, load_base,
    save_df, save_json, wf_predict,
)
from src.config import FEATURE_LABELS, SEED, SWITCH_COST
from src.modeling import diebold_mariano, mcnemar_test
from features import FEATURE_SETS_EXT, NEW_LABELS, PRICE_MACRO, build_extended_features

TRACK = "d_features"
N_BOOT = 2000
NOTE_EXPLORE = "事后探索（非预注册）；测试集只读；仅供解释/风险，不用于选参"
NOTE_POSTHOC = "以测试集筛选，存在过拟合风险，不可直接采纳；仅用于诊断正则化敏感性"


def logit_pipe(C):
    return Pipeline([("scaler", StandardScaler()),
                     ("model", LogisticRegression(C=float(C), max_iter=2000, solver="lbfgs",
                                                  random_state=SEED))])


def ridge_pipe(alpha):
    return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=float(alpha)))])


def _acc(y, pred):
    return float(np.mean(pred == y))


def _bacc(y, pred):
    y = np.asarray(y)
    pred = np.asarray(pred)
    tpr = pred[y == 1].mean() if np.any(y == 1) else np.nan
    tnr = (1.0 - pred[y == 0].mean()) if np.any(y == 0) else np.nan
    return float(0.5 * (tpr + tnr))


def _boot_clf(y, p_new, p_old, n_boot=N_BOOT):
    y = np.asarray(y, int)
    a = np.asarray(p_new, float)
    b = np.asarray(p_old, float)
    n = len(y)
    rng = np.random.default_rng(SEED)
    vals = {k: [] for k in ["dAccuracy", "dBAcc", "dAUC", "dBrier"]}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yb, ab, bb = y[i], a[i], b[i]
        pa, pb = (ab >= 0.5).astype(int), (bb >= 0.5).astype(int)
        vals["dAccuracy"].append(_acc(yb, pa) - _acc(yb, pb))
        vals["dBAcc"].append(_bacc(yb, pa) - _bacc(yb, pb))
        vals["dBrier"].append(np.mean((ab - yb) ** 2) - np.mean((bb - yb) ** 2))
        try:
            vals["dAUC"].append(roc_auc_score(yb, ab) - roc_auc_score(yb, bb))
        except ValueError:
            vals["dAUC"].append(np.nan)
    out = {}
    for k, v in vals.items():
        v = np.asarray(v, float)
        out[k] = {"mean": float(np.nanmean(v)),
                  "ci_low": float(np.nanpercentile(v, 2.5)),
                  "ci_high": float(np.nanpercentile(v, 97.5)),
                  "p_boot": float(min(1.0, 2 * min(np.nanmean(v <= 0), np.nanmean(v >= 0))))}
    return out


def _boot_reg(y, p_new, p_old, n_boot=N_BOOT):
    y = np.asarray(y, float)
    a = np.asarray(p_new, float)
    b = np.asarray(p_old, float)
    n = len(y)
    rng = np.random.default_rng(SEED)
    vals = {k: [] for k in ["dRMSE", "dR2", "dIC", "dDA"]}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yb, ab, bb = y[i], a[i], b[i]
        sse_a = np.sum((yb - ab) ** 2)
        sse_b = np.sum((yb - bb) ** 2)
        sst = np.sum((yb - yb.mean()) ** 2)
        vals["dRMSE"].append(np.sqrt(sse_a / n) - np.sqrt(sse_b / n))
        vals["dR2"].append((1 - sse_a / sst) - (1 - sse_b / sst))
        vals["dIC"].append(spearmanr(yb, ab)[0] - spearmanr(yb, bb)[0])
        vals["dDA"].append(np.mean((ab > 0) == (yb > 0)) - np.mean((bb > 0) == (yb > 0)))
    out = {}
    for k, v in vals.items():
        v = np.asarray(v, float)
        out[k] = {"mean": float(np.nanmean(v)),
                  "ci_low": float(np.nanpercentile(v, 2.5)),
                  "ci_high": float(np.nanpercentile(v, 97.5)),
                  "p_boot": float(min(1.0, 2 * min(np.nanmean(v <= 0), np.nanmean(v >= 0))))}
    return out


def main():
    t0 = time.time()
    d = load_base()
    ext = build_extended_features(d["feat"])
    sample = ext.loc[d["sample"].index].copy()
    test = ext.loc[d["test"].index].copy()
    train = ext.loc[d["train"].index].copy()
    for df in (sample, test, train):
        df["target_dir"] = df["target_dir"].astype(int)
    pw = d["pw"]
    preds = pd.read_csv(ROOT / "experiments/d_features/results/test_predictions_selected.csv",
                        parse_dates=["date"])
    wf = preds[preds["protocol"] == "walk-forward"].copy()

    def gp(task, fs, model):
        if fs in ("price", "price_val", "full", "none"):
            g = pw[(pw["task"] == task) & (pw["feature_set"] == fs) & (pw["model"] == model)]
        else:
            g = wf[(wf["task"] == task) & (wf["feature_set"] == fs) & (wf["model"] == model)]
        return g.sort_values("date").reset_index(drop=True)

    # ------------------------------------------------------------------
    # 1) 额外对比：相对 v1 full 特征集
    # ------------------------------------------------------------------
    rows = []

    def clf_pair(name, fs_new, m_new, fs_old, m_old):
        a, b = gp("classification", fs_new, m_new), gp("classification", fs_old, m_old)
        assert (a["date"].values == b["date"].values).all()
        y = a["target_dir"].to_numpy()
        pa = (a["pred"].to_numpy() >= 0.5).astype(int)
        pb = (b["pred"].to_numpy() >= 0.5).astype(int)
        b_, c_, p_mc = mcnemar_test(y, pa, pb)
        for metric, v in _boot_clf(y, a["pred"].to_numpy(), b["pred"].to_numpy()).items():
            rows.append({"task": "classification", "comparison": name, "metric": metric,
                         "delta": v["mean"], "ci_low": v["ci_low"], "ci_high": v["ci_high"],
                         "p_boot": v["p_boot"], "dm_stat": np.nan, "dm_p": np.nan,
                         "mcnemar_b": b_, "mcnemar_c": c_, "mcnemar_p": p_mc, "note": NOTE_EXPLORE})

    def reg_pair(name, fs_new, m_new, fs_old, m_old):
        a, b = gp("regression", fs_new, m_new), gp("regression", fs_old, m_old)
        assert (a["date"].values == b["date"].values).all()
        y = a["target_log"].to_numpy()
        dm, p_dm = diebold_mariano(y, a["pred"].to_numpy(), b["pred"].to_numpy())
        for metric, v in _boot_reg(y, a["pred"].to_numpy(), b["pred"].to_numpy()).items():
            rows.append({"task": "regression", "comparison": name, "metric": metric,
                         "delta": v["mean"], "ci_low": v["ci_low"], "ci_high": v["ci_high"],
                         "p_boot": v["p_boot"], "dm_stat": dm, "dm_p": p_dm,
                         "mcnemar_b": np.nan, "mcnemar_c": np.nan, "mcnemar_p": np.nan,
                         "note": NOTE_EXPLORE})

    # 分类：候选模型 vs v1 full 各模型 / 其他对照
    clf_pair("full_macro·RF vs v1 full·RF", "full_macro", "RandomForest", "full", "RandomForest")
    clf_pair("full_macro·RF vs v1 full·Logistic(v1验证集最优)", "full_macro", "RandomForest", "full", "Logistic")
    clf_pair("full_macro·RF vs v1 price·Logistic(v1测试集较高Acc)", "full_macro", "RandomForest", "price", "Logistic")
    clf_pair("full_macro·Logistic vs v1 price·Logistic", "full_macro", "Logistic", "price", "Logistic")
    clf_pair("full_macro·HistGBDT vs v1 full·HistGBDT", "full_macro", "HistGBDT", "full", "HistGBDT")
    clf_pair("full_macro·HistGBDT vs v1 price·HistGBDT", "full_macro", "HistGBDT", "price", "HistGBDT")
    clf_pair("price_macro·Logistic vs v1 full·Logistic", "price_macro", "Logistic", "full", "Logistic")
    clf_pair("price_macro·Logistic vs v1 price·Logistic", "price_macro", "Logistic", "price", "Logistic")
    # 回归：候选模型 vs v1 full 各模型
    reg_pair("price_macro·Ridge vs v1 full·Ridge", "price_macro", "Ridge", "full", "Ridge")
    reg_pair("price_macro·Ridge vs v1 full·RandomForest", "price_macro", "Ridge", "full", "RandomForest")
    reg_pair("price_macro·Ridge vs v1 full·HistGBDT", "price_macro", "Ridge", "full", "HistGBDT")
    reg_pair("price_macro·RandomForest vs v1 full·RandomForest", "price_macro", "RandomForest", "full", "RandomForest")
    reg_pair("price_macro·HistGBDT vs v1 full·HistGBDT", "price_macro", "HistGBDT", "full", "HistGBDT")

    extra = pd.DataFrame(rows)
    save_df(extra, TRACK, "test_exploratory_extra.csv")
    print("=== 额外对比（相对 v1 full；事后探索，非预注册）===")
    sel = extra[extra["metric"].isin(["dRMSE", "dIC", "dAccuracy", "dAUC", "dBAcc"])]
    print(sel[["task", "comparison", "metric", "delta", "ci_low", "ci_high", "p_boot",
               "dm_stat", "dm_p", "mcnemar_b", "mcnemar_c", "mcnemar_p"]].round(4).to_string(index=False))

    # ------------------------------------------------------------------
    # 2) 子区间回测
    # ------------------------------------------------------------------
    periods = [("2002-2012", "2002-02-01", "2012-12-31"),
               ("2013-2023", "2013-01-01", "2023-06-30"),
               ("2002-2023", "2002-02-01", "2023-06-30")]
    cfgs = [
        ("候选(full_macro)·RandomForest", "full_macro", "RandomForest"),
        ("候选(full_macro)·Logistic", "full_macro", "Logistic"),
        ("候选(full_macro)·HistGBDT", "full_macro", "HistGBDT"),
        ("候选(price_macro)·Logistic", "price_macro", "Logistic"),
        ("v1验证集最优(全量·逻辑回归)", "full", "Logistic"),
        ("v1全量·随机森林", "full", "RandomForest"),
        ("v1全量·HistGBDT", "full", "HistGBDT"),
        ("v1仅价格·逻辑回归", "price", "Logistic"),
        ("v1价格+估值·逻辑回归", "price_val", "Logistic"),
        ("永远看涨(满仓)", "none", "AlwaysUp"),
    ]
    bt_rows = []
    for role, fs, model in cfgs:
        g = gp("classification", fs, model)
        if len(g) == 0:
            continue
        for lab, lo, hi in periods:
            s = g[(g["date"] >= lo) & (g["date"] <= hi)]
            bm = bt_from_pred_series(s, threshold=0.5, cost=SWITCH_COST)
            bt_rows.append({
                "role": role, "feature_set": fs, "model": model, "period": lab,
                "n_months": len(s), "CAGR": bm["年化收益(CAGR)"], "Vol": bm["年化波动"],
                "Sharpe": bm["Sharpe"], "MaxDD": bm["最大回撤"],
                "exposure": bm["持仓比例"], "switches": bm["换仓次数"],
                "note": NOTE_EXPLORE,
            })
    bt = pd.DataFrame(bt_rows)
    save_df(bt, TRACK, "test_subperiod_backtest.csv")
    print("\n=== 子区间 long-cash 回测（阈值 0.5，10bp；事后探索）===")
    print(bt[["role", "period", "CAGR", "Vol", "Sharpe", "MaxDD", "exposure", "switches"]].round(4).to_string(index=False))

    # ------------------------------------------------------------------
    # 3) 测试集上的正则化敏感性诊断（不可采纳）
    # ------------------------------------------------------------------
    ph_rows = []

    def _ph_clf(fs, C):
        pf = wf_predict(sample, test, FEATURE_SETS_EXT[fs], "classification", logit_pipe(C))
        m = eval_classification(pf["target_dir"], pf["pred"])
        bm = bt_from_pred_series(pf, threshold=0.5, cost=SWITCH_COST)
        return {"task": "classification", "feature_set": fs, "model": "Logistic",
                "param_name": "C", "param": C, "Accuracy": m["Accuracy"],
                "BalancedAccuracy": m["BalancedAccuracy"], "AUC": m["AUC"],
                "Brier": m["Brier"], "PredUpRate": m["PredUpRate"],
                "CAGR": bm["年化收益(CAGR)"], "Sharpe": bm["Sharpe"],
                "MaxDD": bm["最大回撤"], "note": NOTE_POSTHOC}

    def _ph_reg(fs, alpha):
        pf = wf_predict(sample, test, FEATURE_SETS_EXT[fs], "regression", ridge_pipe(alpha))
        m = eval_regression(pf["target_log"], pf["pred"])
        return {"task": "regression", "feature_set": fs, "model": "Ridge",
                "param_name": "alpha", "param": alpha, "RMSE": m["RMSE"], "R2": m["R2"],
                "IC_Pearson": m["IC_Pearson"], "IC_Spearman": m["IC_Spearman"],
                "DA": m["DA"], "note": NOTE_POSTHOC}

    for C in [0.01, 0.03, 0.1, 0.3, 1.0, 10.0]:
        ph_rows.append(_ph_clf("full_macro", C))
    for C in [0.01, 0.03, 0.1, 0.3, 1.0]:
        ph_rows.append(_ph_clf("price_macro", C))
    for a in [10.0, 100.0, 1000.0]:
        ph_rows.append(_ph_reg("price_macro", a))
    ph = pd.DataFrame(ph_rows)
    save_df(ph, TRACK, "posthoc_test_diagnostics.csv")
    print("\n=== 事后测试集正则化敏感性（以测试集评估，存在过拟合风险，不可直接采纳）===")
    print("full_macro Logistic C:")
    print(ph[(ph.feature_set == "full_macro") & (ph.task == "classification")][
        ["param", "Accuracy", "BalancedAccuracy", "AUC", "Brier", "PredUpRate",
         "CAGR", "Sharpe", "MaxDD"]].round(4).to_string(index=False))
    print("price_macro Logistic C (exploratory):")
    print(ph[(ph.feature_set == "price_macro") & (ph.task == "classification")][
        ["param", "Accuracy", "BalancedAccuracy", "AUC", "Brier", "PredUpRate"]].round(4).to_string(index=False))
    print("price_macro Ridge alpha:")
    print(ph[(ph.task == "regression")][["param", "RMSE", "R2", "IC_Pearson", "IC_Spearman", "DA"]].round(4).to_string(index=False))

    # ------------------------------------------------------------------
    # 4) price_macro 训练集相关矩阵
    # ------------------------------------------------------------------
    corr = train[PRICE_MACRO].astype(float).corr()
    corr.index.name = "feature"
    corr = corr.reset_index()
    save_df(corr, TRACK, "price_macro_corr_train.csv")
    print("\n=== price_macro 训练集相关矩阵 ===")
    print(train[PRICE_MACRO].astype(float).corr().round(2).to_string())

    meta = {"track": TRACK, "seed": SEED, "n_boot": N_BOOT,
            "elapsed_sec": round(time.time() - t0, 2),
            "note": "事后探索性诊断；不影响 run.py 的预注册选择流程。"}
    save_json(meta, TRACK, "extra_exploratory_meta.json")
    print(f"\n[done] extra_exploratory elapsed = {meta['elapsed_sec']} s")


if __name__ == "__main__":
    main()
