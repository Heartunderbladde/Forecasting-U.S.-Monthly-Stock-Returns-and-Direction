"""Track d_features：经济/技术特征扩展与特征精简。

问题
----
v1 的 18 个特征噪声大、共线性重（real_rate = long_rate − cpi_yoy 精确共线，
earnings_yoy 与 real_earnings_yoy 近似共线，且重叠收益 1/3/6/12m 高度相关）。
能否用更合理的特征集（扩展 + 精简）提升样本外指标？

方法（严格只用验证集选择；测试集只报告一次）
-------------------------------------------
0) 特征库：在 v1 的 18 特征基础上构造 33 个严格因果的新特征（仅用截至 t 的信息）。
1) 验证集扫描（train 1881-01–1980-09 拟合 → val 1980-10–2002-01 评估）：
   10 个特征集（3 个 v1 基线 + 7 个候选）× Ridge(alpha 网格) / Logistic(C 网格)。
   另外在验证期做年度扩展窗口 walk-forward（1980-10–2002-01）作稳定性诊断。
2) 按预声明规则选候选：回归取验证 RMSE 最小，分类取验证 AUC 最大，得到 1–2 个候选。
3) 对入选候选运行测试期（2002-02–2023-06，257 月）年度扩展窗口 walk-forward，
   并补 RF / HistGBDT（小网格在验证集调参）复核；另报告静态测试作辅助。
4) 与 v1 基线（同模型 / 验证集最优）比较；DM、McNemar、配对 bootstrap；
   long-cash 回测（阈值 0.5，10bp）；分年度稳定性；共线性与系数。
5) 所有结果落盘到 experiments/d_features/results/。

运行：项目根目录下 `python experiments/d_features/run.py`
"""
from __future__ import annotations

import json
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
from scipy.stats import pearsonr, spearmanr
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, mean_squared_error, r2_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (
    bt_from_positions, bt_from_pred_series, eval_classification, eval_regression,
    fit_predict_static, fit_predict_val, load_base, make_pred_frame, predict_est,
    save_df, save_json, wf_predict,
)
from src.config import FEATURE_LABELS, FEATURE_SETS, SEED, SWITCH_COST
from src.modeling import (
    TARGETS, clf_metrics, diebold_mariano, mcnemar_test, model_specs, reg_metrics,
)
from features import (
    CANDIDATES, FEATURE_SET_LABELS_EXT, FEATURE_SET_SOURCE, FEATURE_SETS_EXT,
    NEW_DESCRIPTIONS, NEW_LABELS, PRICE_MACRO, TECH_EXT, VALMACRO_EXT,
    build_extended_features, all_new_cols,
)

TRACK = "d_features"
ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
C_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0]
N_BOOT = 2000

TECH_GROUP = {
    "ret_2m", "ret_24m", "mom_12_1", "vol_ratio_6_12", "down_vol_12m", "skew_12m",
    "range_pos_12m", "ma_gap_3m", "ma_gap_24m", "drawdown_24m", "risk_adj_mom_12", "vol_24m",
}
INTER_GROUP = {"ret1_x_vol12", "mom_x_pe10z", "mom_x_pe10rz", "rate_high", "val_high"}


def _group_of(c: str) -> str:
    if c in TECH_GROUP:
        return "技术/动量"
    if c in INTER_GROUP:
        return "交互/状态"
    if c.startswith(("long_rate", "cpi", "real_rate")):
        return "宏观"
    if c in {"erp", "erp_z", "erp_rz", "pe10_chg_12m", "pe10_rz", "log_pe10",
             "real_earnings_yield", "div_yield_z", "div_yield_rz"}:
        return "估值"
    return "基本面"


def ridge_pipe(alpha: float):
    return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=float(alpha)))])


def logit_pipe(C: float):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(C=float(C), max_iter=2000, solver="lbfgs",
                                     random_state=SEED)),
    ])


def _vif_rows(df: pd.DataFrame, cols: list[str], set_name: str) -> list[dict]:
    X = df[cols].astype(float)
    rows = []
    for c in cols:
        others = [x for x in cols if x != c]
        r2 = LinearRegression().fit(X[others], X[c]).score(X[others], X[c])
        vif = np.inf if r2 >= 1 - 1e-12 else 1.0 / (1.0 - r2)
        rows.append({"feature_set": set_name, "feature": c, "VIF": vif, "R2": r2})
    return rows


def _pick(d: dict, keys: list[str]) -> dict:
    return {k: d.get(k) for k in keys}


def _boot_delta_reg(y, p_new, p_old, n_boot: int = N_BOOT) -> dict:
    y = np.asarray(y, float)
    a = np.asarray(p_new, float)
    b = np.asarray(p_old, float)
    n = len(y)
    rng = np.random.default_rng(SEED)
    keys = ["dRMSE", "dR2", "dIC", "dDA"]
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yb, ab, bb = y[i], a[i], b[i]
        sse_a = np.sum((yb - ab) ** 2)
        sse_b = np.sum((yb - bb) ** 2)
        sst = np.sum((yb - yb.mean()) ** 2)
        vals["dRMSE"].append(np.sqrt(sse_a / n) - np.sqrt(sse_b / n))
        vals["dR2"].append((1 - sse_a / sst) - (1 - sse_b / sst))
        ic_a = spearmanr(yb, ab)[0]
        ic_b = spearmanr(yb, bb)[0]
        vals["dIC"].append(ic_a - ic_b)
        vals["dDA"].append(np.mean((ab > 0) == (yb > 0)) - np.mean((bb > 0) == (yb > 0)))
    out = {}
    for k in keys:
        v = np.asarray(vals[k], float)
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        p = 2 * min(np.mean(v <= 0), np.mean(v >= 0))
        out[k] = {"mean": float(np.nanmean(v)), "ci_low": float(lo),
                  "ci_high": float(hi), "p_boot": float(min(1.0, p))}
    return out


def _boot_delta_clf(y, p_new, p_old, n_boot: int = N_BOOT) -> dict:
    y = np.asarray(y, int)
    a = np.asarray(p_new, float)
    b = np.asarray(p_old, float)
    n = len(y)
    rng = np.random.default_rng(SEED)
    keys = ["dAccuracy", "dBAcc", "dAUC", "dBrier"]
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yb, ab, bb = y[i], a[i], b[i]
        pa, pb = (ab >= 0.5).astype(int), (bb >= 0.5).astype(int)
        vals["dAccuracy"].append(accuracy_score(yb, pa) - accuracy_score(yb, pb))
        vals["dBAcc"].append(balanced_accuracy_score(yb, pa) - balanced_accuracy_score(yb, pb))
        vals["dBrier"].append(np.mean((ab - yb) ** 2) - np.mean((bb - yb) ** 2))
        try:
            vals["dAUC"].append(roc_auc_score(yb, ab) - roc_auc_score(yb, bb))
        except ValueError:
            vals["dAUC"].append(np.nan)
    out = {}
    for k in keys:
        v = np.asarray(vals[k], float)
        lo, hi = np.nanpercentile(v, [2.5, 97.5])
        p = 2 * min(np.nanmean(v <= 0), np.nanmean(v >= 0))
        out[k] = {"mean": float(np.nanmean(v)), "ci_low": float(lo),
                  "ci_high": float(hi), "p_boot": float(min(1.0, p))}
    return out


def main():
    t_start = time.time()
    timings = {}

    # ------------------------------------------------------------------
    # 数据与特征
    # ------------------------------------------------------------------
    d = load_base()
    ext = build_extended_features(d["feat"])
    sample = ext.loc[d["sample"].index].copy()
    train = ext.loc[d["train"].index].copy()
    val = ext.loc[d["val"].index].copy()
    test = ext.loc[d["test"].index].copy()
    for df in (sample, train, val, test):
        df["target_dir"] = df["target_dir"].astype(int)
    assert len(sample) == 1710 and len(train) == 1197 and len(val) == 256 and len(test) == 257
    assert np.allclose(sample["target_log"], d["sample"]["target_log"])
    pw = d["pw"]
    pw_clf = pw[pw["task"] == "classification"].copy()
    pw_reg = pw[pw["task"] == "regression"].copy()

    print(f"[data] sample={sample.shape} train={train.shape} val={val.shape} test={test.shape}")
    print(f"[data] val up-rate={val['target_dir'].mean():.3f}, test up-rate={test['target_dir'].mean():.3f}")

    # ------------------------------------------------------------------
    # Stage 0：特征诊断（仅训练/验证集；测试集不参与任何特征决策）
    # ------------------------------------------------------------------
    t0 = time.time()
    used_new = []
    for fs, cols in FEATURE_SETS_EXT.items():
        for c in cols:
            if c not in FEATURE_SETS["full"] and c not in used_new:
                used_new.append(c)

    frows = []
    for c in used_new:
        tr_s, va_s = train[c].astype(float), val[c].astype(float)
        frows.append({
            "feature": c, "label": NEW_LABELS.get(c, c), "group": _group_of(c),
            "definition": NEW_DESCRIPTIONS.get(c, ""),
            "train_mean": float(tr_s.mean()), "train_std": float(tr_s.std(ddof=1)),
            "val_mean": float(va_s.mean()), "val_std": float(va_s.std(ddof=1)),
            "train_pearson": float(pearsonr(tr_s, train["target_log"])[0]),
            "train_spearman": float(spearmanr(tr_s, train["target_log"])[0]),
            "val_pearson": float(pearsonr(va_s, val["target_log"])[0]),
            "val_spearman": float(spearmanr(va_s, val["target_log"])[0]),
            "train_auc": float(roc_auc_score(train["target_dir"], tr_s)),
            "val_auc": float(roc_auc_score(val["target_dir"], va_s)),
        })
    feat_diag = pd.DataFrame(frows).sort_values("val_spearman", key=np.abs, ascending=False)
    save_df(feat_diag, TRACK, "new_feature_diagnostics.csv")

    # 特征集清单 + 训练集 VIF
    set_rows, vif_all, vif_sum = [], [], []
    for fs, cols in FEATURE_SETS_EXT.items():
        set_rows.append({
            "feature_set": fs, "label": FEATURE_SET_LABELS_EXT[fs],
            "source": FEATURE_SET_SOURCE[fs], "n_features": len(cols),
            "is_candidate": fs in CANDIDATES, "columns": "|".join(cols),
        })
        vr = _vif_rows(train, cols, fs)
        vif_all.extend(vr)
        v = np.array([r["VIF"] for r in vr], float)
        finite = v[np.isfinite(v)]
        vif_sum.append({
            "feature_set": fs, "label": FEATURE_SET_LABELS_EXT[fs],
            "n_features": len(cols),
            "n_inf_vif": int(np.sum(~np.isfinite(v))),
            "max_vif_finite": float(finite.max()) if len(finite) else np.nan,
            "n_vif_gt10": int(np.sum(v > 10)),
            "n_vif_gt5": int(np.sum(v > 5)),
            "median_vif": float(np.median(v[np.isfinite(v)])) if len(finite) else np.nan,
        })
    save_df(pd.DataFrame(set_rows), TRACK, "feature_sets.csv")
    save_df(pd.DataFrame(vif_all), TRACK, "vif_by_set.csv")
    vif_summary = pd.DataFrame(vif_sum).sort_values("n_vif_gt10")
    save_df(vif_summary, TRACK, "vif_summary.csv")
    vif_summary["max_vif_finite"] = vif_summary["max_vif_finite"].round(1)
    print("\n=== VIF（训练集）===")
    print(vif_summary[["feature_set", "n_features", "n_inf_vif", "max_vif_finite",
                       "n_vif_gt10", "median_vif"]].round(1).to_string(index=False))
    timings["stage0_diagnostics"] = round(time.time() - t0, 2)

    # ------------------------------------------------------------------
    # Stage 1：验证集扫描（train → val），Ridge alpha 网格 & Logistic C 网格
    # ------------------------------------------------------------------
    t0 = time.time()
    scan_rows = []
    for fs, cols in FEATURE_SETS_EXT.items():
        for a in ALPHA_GRID:
            _, p = fit_predict_val(train, val, cols, "regression", ridge_pipe(a))
            m = eval_regression(val["target_log"], p)
            scan_rows.append({"task": "regression", "feature_set": fs,
                              "label": FEATURE_SET_LABELS_EXT[fs],
                              "source": FEATURE_SET_SOURCE[fs],
                              "n_features": len(cols), "model": "Ridge",
                              "param_name": "alpha", "param": a, **m})
        for C in C_GRID:
            _, p = fit_predict_val(train, val, cols, "classification", logit_pipe(C))
            m = eval_classification(val["target_dir"], p)
            scan_rows.append({"task": "classification", "feature_set": fs,
                              "label": FEATURE_SET_LABELS_EXT[fs],
                              "source": FEATURE_SET_SOURCE[fs],
                              "n_features": len(cols), "model": "Logistic",
                              "param_name": "C", "param": C, **m})
    scan = pd.DataFrame(scan_rows)
    save_df(scan, TRACK, "val_scan_all.csv")

    best_rows = []
    best_params = {}
    for fs in FEATURE_SETS_EXT:
        reg = scan[(scan.task == "regression") & (scan.feature_set == fs)]
        row = reg.loc[reg["RMSE"].idxmin()].to_dict()
        row["selected_by"] = "min_val_RMSE"
        best_rows.append(row)
        best_params[("regression", fs)] = float(row["param"])
        clf = scan[(scan.task == "classification") & (scan.feature_set == fs)]
        row = clf.loc[clf["AUC"].idxmax()].to_dict()
        row["selected_by"] = "max_val_AUC"
        best_rows.append(row)
        best_params[("classification", fs)] = float(row["param"])
    best = pd.DataFrame(best_rows)
    save_df(best, TRACK, "val_scan_best.csv")

    print("\n=== 验证集扫描：Ridge 最优（按 val RMSE）===")
    rb = best[best.task == "regression"].sort_values("RMSE")
    print(rb[["feature_set", "label", "n_features", "param", "RMSE", "R2",
              "IC_Pearson", "IC_Spearman", "DA"]].round(4).to_string(index=False))
    print("\n=== 验证集扫描：Logistic 最优（按 val AUC）===")
    cb = best[best.task == "classification"].sort_values("AUC", ascending=False)
    print(cb[["feature_set", "label", "n_features", "param", "Accuracy", "BalancedAccuracy",
              "AUC", "Brier", "PredUpRate"]].round(4).to_string(index=False))

    # 验证期 walk-forward（1980-10–2002-01，年度扩展重训）
    vwf_rows = []
    for fs, cols in FEATURE_SETS_EXT.items():
        a = best_params[("regression", fs)]
        pf = wf_predict(sample, val, cols, "regression", ridge_pipe(a))
        m = eval_regression(pf["target_log"], pf["pred"])
        vwf_rows.append({"task": "regression", "feature_set": fs,
                         "label": FEATURE_SET_LABELS_EXT[fs],
                         "n_features": len(cols), "model": "Ridge", "param": a, **m})
        C = best_params[("classification", fs)]
        pf = wf_predict(sample, val, cols, "classification", logit_pipe(C))
        m = eval_classification(pf["target_dir"], pf["pred"])
        bm = bt_from_pred_series(pf, threshold=0.5, cost=SWITCH_COST)
        vwf_rows.append({
            "task": "classification", "feature_set": fs,
            "label": FEATURE_SET_LABELS_EXT[fs], "n_features": len(cols),
            "model": "Logistic", "param": C, **m,
            "CAGR": bm["年化收益(CAGR)"], "Sharpe": bm["Sharpe"],
            "MaxDD": bm["最大回撤"], "exposure": bm["持仓比例"],
            "switches": bm["换仓次数"],
        })
    vwf = pd.DataFrame(vwf_rows)
    save_df(vwf, TRACK, "val_wf_linear.csv")
    print("\n=== 验证期 walk-forward：Ridge（参数取自上表 val 最优）===")
    print(vwf[vwf.task == "regression"].sort_values("RMSE")[
        ["feature_set", "param", "RMSE", "R2", "IC_Spearman", "DA"]].round(4).to_string(index=False))
    print("\n=== 验证期 walk-forward：Logistic ===")
    print(vwf[vwf.task == "classification"].sort_values("AUC", ascending=False)[
        ["feature_set", "param", "Accuracy", "BalancedAccuracy", "AUC", "Brier",
         "CAGR", "Sharpe", "MaxDD", "exposure"]].round(4).to_string(index=False))

    # ------------------------------------------------------------------
    # Stage 1b：验证集诊断（增益来源；只用于解释，不用于再次筛测试）
    # ------------------------------------------------------------------
    diag_rows = []

    def _diag(analysis, base_set, variant, task, model, param, cols, estimator):
        _, p = fit_predict_val(train, val, cols, task, clone(estimator))
        if task == "regression":
            m = eval_regression(val["target_log"], p)
        else:
            m = eval_classification(val["target_dir"], p)
        row = {"analysis": analysis, "base_set": base_set, "variant": variant,
               "task": task, "model": model, "param": param, "n_features": len(cols)}
        row.update(m)
        diag_rows.append(row)

    # price_macro 去一特征（Ridge）
    pm_a = best_params[("regression", "price_macro")]
    for c in PRICE_MACRO:
        _diag("drop_one_price_macro", "price_macro", f"drop:{c}", "regression", "Ridge",
              pm_a, [x for x in PRICE_MACRO if x != c], ridge_pipe(pm_a))
    # curated_v3 去一特征（Ridge）
    c3_a = best_params[("regression", "curated_v3")]
    from features import CURATED_V3
    for c in CURATED_V3:
        _diag("drop_one_curated_v3", "curated_v3", f"drop:{c}", "regression", "Ridge",
              c3_a, [x for x in CURATED_V3 if x != c], ridge_pipe(c3_a))
    # full_macro 去一特征（Logistic）
    fm_C = best_params[("classification", "full_macro")]
    from features import FULL_MACRO
    for c in VALMACRO_EXT:
        _diag("drop_one_full_macro", "full_macro", f"drop:{c}", "classification", "Logistic",
              fm_C, [x for x in FULL_MACRO if x != c], logit_pipe(fm_C))
    # 模块消融：v1_full / +技术 / +宏观估值 / 全部
    for C in [0.1, 1.0, 10.0]:
        for name, cols in [
            ("v1_full", FEATURE_SETS_EXT["v1_full"]),
            ("v1_full+TECH", FEATURE_SETS_EXT["v1_full"] + TECH_EXT),
            ("v1_full+VALMACRO", FEATURE_SETS_EXT["v1_full"] + VALMACRO_EXT),
            ("full_plus", FEATURE_SETS_EXT["full_plus"]),
        ]:
            _diag("block_ablation_clf", "v1_full", name, "classification", "Logistic",
                  C, cols, logit_pipe(C))
    diag = pd.DataFrame(diag_rows)
    save_df(diag, TRACK, "val_diagnostics.csv")
    print("\n=== 验证集诊断：full_macro 去一特征（Logistic, C=%.2f）===" % fm_C)
    sub = diag[(diag.analysis == "drop_one_full_macro")].sort_values("AUC", ascending=False)
    print(sub[["variant", "n_features", "Accuracy", "BalancedAccuracy", "AUC", "Brier"]].round(4).to_string(index=False))
    print("\n=== 验证集诊断：模块消融（Logistic）===")
    sub = diag[diag.analysis == "block_ablation_clf"]
    print(sub.pivot_table(index=["variant", "n_features"], columns="param",
                          values=["AUC", "Accuracy"]).round(4).to_string())
    print("\n=== 验证集诊断：price_macro 去一特征（Ridge, alpha=%.0f）===" % pm_a)
    sub = diag[diag.analysis == "drop_one_price_macro"].sort_values("RMSE")
    print(sub[["variant", "RMSE", "R2", "IC_Spearman", "DA"]].round(4).to_string(index=False))
    timings["stage1_val_scan_and_diag"] = round(time.time() - t0, 2)

    # ------------------------------------------------------------------
    # Stage 2：按验证集选择 1–2 个候选
    # ------------------------------------------------------------------
    t0 = time.time()
    cand_best = best[best.feature_set.isin(CANDIDATES)].copy()
    reg_row = cand_best[cand_best.task == "regression"].sort_values(["RMSE", "feature_set"]).iloc[0]
    clf_row = cand_best[cand_best.task == "classification"].sort_values(
        ["AUC", "feature_set"], ascending=[False, True]).iloc[0]
    selected = [reg_row["feature_set"]]
    if clf_row["feature_set"] not in selected:
        selected.append(clf_row["feature_set"])
    selection = {
        "rule": ("候选=7 个（price_v2, full_plus, curated_v1, curated_v2, curated_v3, "
                 "full_macro, price_macro）；回归取验证 RMSE 最小（Ridge alpha 网格），"
                 "分类取验证 AUC 最大（Logistic C 网格）；测试集未参与选择。"),
        "provenance": {
            "预注册候选": ["price_v2", "full_plus", "curated_v1", "curated_v2", "curated_v3"],
            "验证集诊断后细化": ["full_macro", "price_macro"],
            "说明": ("full_macro = v1_full + 精选宏观/估值/交互扩展（去掉验证集上无增益的技术扩展）；"
                   "price_macro = v1_price + long_rate_rz + cpi_rz + ret1_x_vol12。"
                   "二者仍仅用训练/验证集信息构造与选择，但属于对验证集的第二次利用，"
                   "存在额外选择偏差风险。"),
        },
        "regression": {
            "feature_set": reg_row["feature_set"], "label": reg_row["label"],
            "source": reg_row["source"], "n_features": int(reg_row["n_features"]),
            "model": "Ridge", "params": {"alpha": float(reg_row["param"])},
            "val_RMSE": float(reg_row["RMSE"]), "val_R2": float(reg_row["R2"]),
            "val_IC_Spearman": float(reg_row["IC_Spearman"]), "val_DA": float(reg_row["DA"]),
        },
        "classification": {
            "feature_set": clf_row["feature_set"], "label": clf_row["label"],
            "source": clf_row["source"], "n_features": int(clf_row["n_features"]),
            "model": "Logistic", "params": {"C": float(clf_row["param"])},
            "val_Accuracy": float(clf_row["Accuracy"]),
            "val_BalancedAccuracy": float(clf_row["BalancedAccuracy"]),
            "val_AUC": float(clf_row["AUC"]), "val_Brier": float(clf_row["Brier"]),
        },
        "selected_candidates": selected,
    }
    save_json(selection, TRACK, "selection.json")
    reg_fs = reg_row["feature_set"]
    clf_fs = clf_row["feature_set"]
    reg_alpha = float(reg_row["param"])
    clf_C = float(clf_row["param"])
    print(f"\n[select] 回归候选={reg_fs} (Ridge alpha={reg_alpha}); 分类候选={clf_fs} (Logistic C={clf_C})")
    timings["stage2_select"] = round(time.time() - t0, 2)

    # ------------------------------------------------------------------
    # 工具：测试 WF / 静态测试 / 预测缓存
    # ------------------------------------------------------------------
    test_wf_rows, test_static_rows = [], []
    pred_parts = []

    def _record(protocol, fs, task, model, param_str, pf: pd.DataFrame, pred_frame: pd.DataFrame | None = None):
        """评估一份预测并落表。"""
        base = {"protocol": protocol, "task": task, "feature_set": fs,
                "label": FEATURE_SET_LABELS_EXT.get(fs, fs),
                "source": FEATURE_SET_SOURCE.get(fs, "v1基线"),
                "n_features": len(FEATURE_SETS_EXT.get(fs, [])),
                "model": model, "param": param_str}
        if task == "regression":
            m = eval_regression(pf["target_log"], pf["pred"])
            row = {**base, **m}
        else:
            m = eval_classification(pf["target_dir"], pf["pred"])
            bm = bt_from_pred_series(pf, threshold=0.5, cost=SWITCH_COST)
            row = {**base, **m,
                   "CAGR": bm["年化收益(CAGR)"], "Vol": bm["年化波动"],
                   "Sharpe": bm["Sharpe"], "MaxDD": bm["最大回撤"],
                   "exposure": bm["持仓比例"], "switches": bm["换仓次数"]}
        if protocol == "walk-forward":
            test_wf_rows.append(row)
        else:
            test_static_rows.append(row)
        return row

    def run_candidate_config(fs, task, model, estimator, param_str):
        cols = FEATURE_SETS_EXT[fs]
        pf = wf_predict(sample, test, cols, task, clone(estimator))
        _record("walk-forward", fs, task, model, param_str, pf)
        pred_parts.append(pf.assign(task=task, feature_set=fs, model=model,
                                    protocol="walk-forward"))
        fit_df = pd.concat([train, val])
        est2, sp = fit_predict_static(fit_df, test, cols, task, clone(estimator))
        spf = make_pred_frame(test.index, sp, test, task, threshold=0.5)
        _record("static", fs, task, model, param_str, spf)
        pred_parts.append(spf.assign(task=task, feature_set=fs, model=model,
                                     protocol="static"))
        return pf, spf, est2

    # ------------------------------------------------------------------
    # Stage 3：测试集 walk-forward + 静态测试（线性模型，两个入选候选 × 两任务）
    # ------------------------------------------------------------------
    t0 = time.time()
    for fs in selected:
        # 每个特征集用其自身在验证集选出的 alpha / C
        a_fs = best_params[("regression", fs)]
        c_fs = best_params[("classification", fs)]
        # Ridge（回归）
        run_candidate_config(fs, "regression", "Ridge", ridge_pipe(a_fs), f"alpha={a_fs}")
        # Logistic（分类）
        run_candidate_config(fs, "classification", "Logistic", logit_pipe(c_fs), f"C={c_fs}")

    # v1 基线（直接取 v1 walk-forward 预测重算，口径一致）
    v1_labels = {"price": "v1仅价格 (8)", "price_val": "v1价格+估值 (12)",
                 "full": "v1全量 (18)", "none": "v1基线"}
    v1_rows = []
    for task, sub in [("regression", pw_reg), ("classification", pw_clf)]:
        for (fs, model), g in sub.groupby(["feature_set", "model"], sort=False):
            g = g.sort_values("date")
            base = {"protocol": "walk-forward", "task": task, "feature_set": fs,
                    "label": v1_labels.get(fs, fs),
                    "source": "v1基线", "n_features": len(FEATURE_SETS.get(fs, [])),
                    "model": model, "param": "v1调参最优"}
            if task == "regression":
                m = eval_regression(g["target_log"], g["pred"])
                v1_rows.append({**base, **m})
            else:
                m = eval_classification(g["target_dir"], g["pred"])
                bm = bt_from_pred_series(g, threshold=0.5, cost=SWITCH_COST)
                v1_rows.append({**base, **m,
                                "CAGR": bm["年化收益(CAGR)"], "Vol": bm["年化波动"],
                                "Sharpe": bm["Sharpe"], "MaxDD": bm["最大回撤"],
                                "exposure": bm["持仓比例"], "switches": bm["换仓次数"]})
    v1_df = pd.DataFrame(v1_rows)
    save_df(v1_df, TRACK, "test_wf_v1_baseline.csv")

    print("\n=== 测试集 walk-forward：v1 基线（重算，应与 outputs 一致）===")
    print(v1_df[v1_df.task == "regression"][
        ["feature_set", "model", "RMSE", "R2", "IC_Spearman", "DA"]].round(4).to_string(index=False))
    print(v1_df[v1_df.task == "classification"][
        ["feature_set", "model", "Accuracy", "BalancedAccuracy", "AUC", "PredUpRate"]].round(4).to_string(index=False))

    print("\n=== 测试集 walk-forward：入选候选（线性）===")
    lin_df = pd.DataFrame(test_wf_rows)
    print(lin_df[["task", "feature_set", "model", "param", "RMSE", "R2", "IC_Spearman",
                  "DA", "Accuracy", "BalancedAccuracy", "AUC", "PredUpRate"]].round(4).to_string(index=False))
    timings["stage3_test_linear"] = round(time.time() - t0, 2)

    # ------------------------------------------------------------------
    # Stage 4：RF / HistGBDT 复核（小网格在验证集调参；只对候选被选中的任务）
    # ------------------------------------------------------------------
    t0 = time.time()
    tree_tune_rows = []
    task_map = {}
    task_map.setdefault(reg_fs, []).append("regression")
    if "classification" not in task_map.setdefault(clf_fs, []):
        task_map[clf_fs].append("classification")

    for fs, tasks in task_map.items():
        cols = FEATURE_SETS_EXT[fs]
        for task in tasks:
            for model_name in ["RandomForest", "HistGBDT"]:
                base, grid = model_specs(task)[model_name]
                best_score, best_params_, best_m = -np.inf, None, None
                for params in ParameterGrid(grid):
                    est = clone(base).set_params(**params)
                    est.fit(train[cols], train[TARGETS[task]])
                    p = predict_est(est, val[cols], task)
                    if task == "regression":
                        m = eval_regression(val["target_log"], p)
                        score = -m["RMSE"]
                        metric_cols = ["RMSE", "R2", "IC_Spearman", "DA"]
                    else:
                        m = eval_classification(val["target_dir"], p)
                        score = m["AUC"]
                        metric_cols = ["Accuracy", "BalancedAccuracy", "AUC", "Brier"]
                    row = {"task": task, "feature_set": fs, "model": model_name,
                           "param": str(params), "n_features": len(cols)}
                    row.update(_pick(m, metric_cols))
                    tree_tune_rows.append(row)
                    if score > best_score:
                        best_score, best_params_, best_m = score, params, m
                # 用验证集最优参数跑测试 WF + 静态
                est_best = clone(base).set_params(**best_params_)
                run_candidate_config(fs, task, model_name, est_best, str(best_params_))
                print(f"[tree] {fs} / {task} / {model_name}: val_best={best_params_} "
                      f"val={'RMSE=%.4f' % best_m['RMSE'] if task == 'regression' else 'AUC=%.4f' % best_m['AUC']}")

    tree_tune = pd.DataFrame(tree_tune_rows)
    save_df(tree_tune, TRACK, "val_tree_tuning.csv")
    timings["stage4_tree_tuning_and_test"] = round(time.time() - t0, 2)

    # ------------------------------------------------------------------
    # 汇总测试集结果
    # ------------------------------------------------------------------
    test_wf_df = pd.DataFrame(test_wf_rows)
    test_static_df = pd.DataFrame(test_static_rows)
    all_wf = pd.concat([v1_df, test_wf_df], ignore_index=True, sort=False)
    save_df(all_wf, TRACK, "test_wf_all.csv")
    save_df(test_static_df, TRACK, "test_static_selected.csv")

    preds = pd.concat(pred_parts, ignore_index=True)
    preds = preds[["date", "protocol", "task", "feature_set", "model", "pred", "pred_class",
                   "target_log", "target_simple", "target_dir"]]
    save_df(preds, TRACK, "test_predictions_selected.csv")

    print("\n=== 测试集 walk-forward：入选候选 + RF/HistGBDT ===")
    show = test_wf_df[["task", "feature_set", "model", "RMSE", "R2", "IC_Spearman", "DA",
                       "Accuracy", "BalancedAccuracy", "AUC", "PredUpRate",
                       "CAGR", "Sharpe", "MaxDD", "exposure"]]
    print(show.round(4).to_string(index=False))
    print("\n=== 测试集静态测试：入选候选 ===")
    show_s = test_static_df[["task", "feature_set", "model", "RMSE", "R2", "IC_Spearman",
                             "DA", "Accuracy", "BalancedAccuracy", "AUC", "PredUpRate"]]
    print(show_s.round(4).to_string(index=False))

    # ------------------------------------------------------------------
    # Stage 5：对比、显著性、回测、分年度、系数
    # ------------------------------------------------------------------
    t0 = time.time()

    # --- 5a. v1 同模型基线（按验证集在每个模型的 v1 三档中选最优）---
    tune_v1 = pd.read_csv(ROOT / "outputs/results/tuning_results.csv")
    tune_v1 = tune_v1[tune_v1["是否最优"] == True].copy()
    task_cn = {"regression": "回归", "classification": "分类"}
    v1_same_model = {}
    for task in ["regression", "classification"]:
        tdf = tune_v1[tune_v1["任务"] == task_cn[task]]
        for model in (["Ridge", "RandomForest", "HistGBDT"] if task == "regression"
                      else ["Logistic", "RandomForest", "HistGBDT"]):
            s = tdf[tdf["模型"] == model]
            if len(s) == 0:
                continue
            r = s.loc[s["RMSE"].idxmin()] if task == "regression" else s.loc[s["AUC"].idxmax()]
            v1_same_model[(task, model)] = {"feature_set": r["特征集"],
                                            "val_score": float(r["RMSE"] if task == "regression" else r["AUC"])}
    v1_reg_best = d["best_cfg"]["regression"]
    v1_clf_best = d["best_cfg"]["classification"]

    def get_pred(task, fs, model):
        if fs in ("price", "price_val", "full", "none"):
            g = pw[(pw.task == task) & (pw.feature_set == fs) & (pw.model == model)]
        else:
            g = preds[(preds.protocol == "walk-forward") & (preds.task == task)
                      & (preds.feature_set == fs) & (preds.model == model)]
        return g.sort_values("date").reset_index(drop=True)

    # --- 5b. 每个任务的候选最终配置：在候选的模型（线性/RF/HGB）中按验证集指标选 ---
    def best_candidate_model(task, fs):
        options = []
        # 线性
        br = best[(best.task == task) & (best.feature_set == fs)].iloc[0]
        if task == "regression":
            options.append({"model": "Ridge", "param": f"alpha={float(br['param'])}",
                            "val": float(br["RMSE"])})
        else:
            options.append({"model": "Logistic", "param": f"C={float(br['param'])}",
                            "val": float(br["AUC"])})
        tt = tree_tune[(tree_tune.task == task) & (tree_tune.feature_set == fs)]
        for model in ["RandomForest", "HistGBDT"]:
            s = tt[tt.model == model]
            if len(s) == 0:
                continue
            r = s.loc[s["RMSE"].idxmin()] if task == "regression" else s.loc[s["AUC"].idxmax()]
            options.append({"model": model, "param": r["param"],
                            "val": float(r["RMSE"] if task == "regression" else r["AUC"])})
        if task == "regression":
            return min(options, key=lambda x: x["val"])
        return max(options, key=lambda x: x["val"])

    final_cfg = {"regression": best_candidate_model("regression", reg_fs),
                 "classification": best_candidate_model("classification", clf_fs)}
    selection["final_test_configs_by_val"] = final_cfg
    save_json(selection, TRACK, "selection.json")
    print("\n=== 候选最终配置（在候选内按验证集指标选模型）===")
    print({k: {"feature_set": (reg_fs if k == "regression" else clf_fs), **v}
           for k, v in final_cfg.items()})

    # --- 5c. 焦点对比表 ---
    focus_rows = []

    def _focus(task, role, fs, model, protocol="walk-forward"):
        src = all_wf[(all_wf.task == task) & (all_wf.feature_set == fs)
                     & (all_wf.model == model)]
        if fs in ("price", "price_val", "full", "none") and protocol == "walk-forward":
            src = src[(src.protocol == "walk-forward")]
        if len(src) == 0:
            return
        r = src.iloc[0].to_dict()
        r["role"] = role
        focus_rows.append(r)

    # 回归焦点
    _focus("regression", "v1验证集最优", v1_reg_best["feature_set"], v1_reg_best["model"])
    _focus("regression", "v1同模型基线(Ridge)", v1_same_model[("regression", "Ridge")]["feature_set"], "Ridge")
    _focus("regression", "v1同模型基线(RF)", v1_same_model[("regression", "RandomForest")]["feature_set"], "RandomForest")
    _focus("regression", "v1同模型基线(HGB)", v1_same_model[("regression", "HistGBDT")]["feature_set"], "HistGBDT")
    for model in ["Ridge", "RandomForest", "HistGBDT"]:
        _focus("regression", f"候选({reg_fs})-{model}", reg_fs, model)
    # 分类焦点
    _focus("classification", "v1验证集最优", v1_clf_best["feature_set"], v1_clf_best["model"])
    _focus("classification", "基线-永远看涨", "none", "AlwaysUp")
    _focus("classification", "v1同模型基线(Logistic)", v1_same_model[("classification", "Logistic")]["feature_set"], "Logistic")
    _focus("classification", "v1同模型基线(RF)", v1_same_model[("classification", "RandomForest")]["feature_set"], "RandomForest")
    _focus("classification", "v1同模型基线(HGB)", v1_same_model[("classification", "HistGBDT")]["feature_set"], "HistGBDT")
    for model in ["Logistic", "RandomForest", "HistGBDT"]:
        _focus("classification", f"候选({clf_fs})-{model}", clf_fs, model)
    focus = pd.DataFrame(focus_rows)
    keep_cols = ["task", "role", "feature_set", "label", "model", "param", "n_features",
                 "RMSE", "MAE", "R2", "IC_Pearson", "IC_Spearman", "DA",
                 "Accuracy", "BalancedAccuracy", "Precision", "Recall", "F1", "AUC", "Brier",
                 "PredUpRate", "CAGR", "Vol", "Sharpe", "MaxDD", "exposure", "switches"]
    for c in keep_cols:
        if c not in focus.columns:
            focus[c] = np.nan
    focus = focus[keep_cols]
    save_df(focus, TRACK, "test_comparison_focus.csv")
    print("\n=== 测试集焦点对比（walk-forward）===")
    print(focus[["task", "role", "model", "RMSE", "R2", "IC_Spearman", "DA",
                 "Accuracy", "BalancedAccuracy", "AUC", "CAGR", "Sharpe", "MaxDD"]].round(4).to_string(index=False))

    # --- 5d. 显著性（DM / McNemar / 配对 bootstrap）---
    sig_rows = []

    def _reg_pair(name, fs_new, model_new, fs_old, model_old):
        g_new = get_pred("regression", fs_new, model_new)
        g_old = get_pred("regression", fs_old, model_old)
        assert (g_new["date"].values == g_old["date"].values).all()
        y = g_new["target_log"].to_numpy()
        dm_stat, dm_p = diebold_mariano(y, g_new["pred"], g_old["pred"])
        bs = _boot_delta_reg(y, g_new["pred"], g_old["pred"])
        for metric, v in bs.items():
            sig_rows.append({"task": "regression", "comparison": name,
                             "metric": metric, "delta": v["mean"],
                             "ci_low": v["ci_low"], "ci_high": v["ci_high"],
                             "p_boot": v["p_boot"], "dm_stat": dm_stat, "dm_p": dm_p,
                             "mcnemar_b": np.nan, "mcnemar_c": np.nan, "mcnemar_p": np.nan,
                             "note": "delta=新−旧; DM<0 表示新优于旧"})

    def _clf_pair(name, fs_new, model_new, fs_old, model_old):
        g_new = get_pred("classification", fs_new, model_new)
        g_old = get_pred("classification", fs_old, model_old)
        assert (g_new["date"].values == g_old["date"].values).all()
        y = g_new["target_dir"].to_numpy()
        pa = (g_new["pred"].to_numpy() >= 0.5).astype(int)
        pb = (g_old["pred"].to_numpy() >= 0.5).astype(int)
        b, c, p_mc = mcnemar_test(y, pa, pb)
        bs = _boot_delta_clf(y, g_new["pred"], g_old["pred"])
        for metric, v in bs.items():
            sig_rows.append({"task": "classification", "comparison": name,
                             "metric": metric, "delta": v["mean"],
                             "ci_low": v["ci_low"], "ci_high": v["ci_high"],
                             "p_boot": v["p_boot"], "dm_stat": np.nan, "dm_p": np.nan,
                             "mcnemar_b": b, "mcnemar_c": c, "mcnemar_p": p_mc,
                             "note": "delta=新−旧; McNemar b=新对旧错, c=新错旧对"})

    # 回归显著性：每个跑过的模型 vs v1 同模型；最终配置 vs v1 验证集最优
    reg_models_run = sorted(set(test_wf_df[test_wf_df.task == "regression"]
                                .loc[test_wf_df.feature_set == reg_fs, "model"]))
    for model in reg_models_run:
        v1fs = v1_same_model[("regression", model)]["feature_set"]
        _reg_pair(f"{reg_fs}·{model} vs v1同模型({v1fs}·{model})", reg_fs, model, v1fs, model)
    fm = final_cfg["regression"]["model"]
    if v1_reg_best["model"] != fm or v1_reg_best["feature_set"] != reg_fs:
        _reg_pair(f"候选最终({reg_fs}·{fm}) vs v1验证集最优({v1_reg_best['feature_set']}·{v1_reg_best['model']})",
                  reg_fs, fm, v1_reg_best["feature_set"], v1_reg_best["model"])
    # 分类显著性
    clf_models_run = sorted(set(test_wf_df[test_wf_df.task == "classification"]
                                .loc[test_wf_df.feature_set == clf_fs, "model"]))
    for model in clf_models_run:
        v1fs = v1_same_model[("classification", model)]["feature_set"]
        _clf_pair(f"{clf_fs}·{model} vs v1同模型({v1fs}·{model})", clf_fs, model, v1fs, model)
    fmc = final_cfg["classification"]["model"]
    if v1_clf_best["model"] != fmc or v1_clf_best["feature_set"] != clf_fs:
        _clf_pair(f"候选最终({clf_fs}·{fmc}) vs v1验证集最优({v1_clf_best['feature_set']}·{v1_clf_best['model']})",
                  clf_fs, fmc, v1_clf_best["feature_set"], v1_clf_best["model"])
    _clf_pair(f"候选最终({clf_fs}·{fmc}) vs 永远看涨", clf_fs, fmc, "none", "AlwaysUp")

    sig = pd.DataFrame(sig_rows)
    save_df(sig, TRACK, "test_significance.csv")
    print("\n=== 显著性检验（测试集；delta=新−旧）===")
    show = sig[sig.metric.isin(["dRMSE", "dIC", "dAccuracy", "dAUC", "dBAcc"])]
    print(show[["task", "comparison", "metric", "delta", "ci_low", "ci_high",
                "p_boot", "dm_stat", "dm_p", "mcnemar_b", "mcnemar_c", "mcnemar_p"]].round(4).to_string(index=False))

    # --- 5e. long-cash 回测表 ---
    bt_rows = []
    bt_cfgs = []
    for model in ["Logistic", "RandomForest", "HistGBDT"]:
        if model in clf_models_run:
            bt_cfgs.append((f"候选({clf_fs})·{model}", clf_fs, model))
    bt_cfgs += [
        ("v1验证集最优(全量·逻辑回归)", "full", "Logistic"),
        ("v1全量·随机森林", "full", "RandomForest"),
        ("v1全量·HistGBDT", "full", "HistGBDT"),
        ("v1价格+估值·逻辑回归", "price_val", "Logistic"),
        ("v1仅价格·逻辑回归", "price", "Logistic"),
        ("永远看涨(满仓)", "none", "AlwaysUp"),
    ]
    seen = set()
    for role, fs, model in bt_cfgs:
        if (fs, model) in seen:
            continue
        seen.add((fs, model))
        g = get_pred("classification", fs, model)
        if len(g) == 0:
            continue
        bm = bt_from_pred_series(g, threshold=0.5, cost=SWITCH_COST)
        cm = eval_classification(g["target_dir"], g["pred"])
        bt_rows.append({"role": role, "feature_set": fs, "model": model,
                        "Accuracy": cm["Accuracy"], "BalancedAccuracy": cm["BalancedAccuracy"],
                        "AUC": cm["AUC"], "exposure": bm["持仓比例"],
                        "CAGR": bm["年化收益(CAGR)"], "Vol": bm["年化波动"],
                        "Sharpe": bm["Sharpe"], "MaxDD": bm["最大回撤"],
                        "switches": bm["换仓次数"], "累计成本": bm["累计成本"]})
    # 买入持有
    g0 = get_pred("classification", "none", "AlwaysUp")[["date", "target_simple"]].copy()
    g0["pred"] = 1.0
    bh = bt_from_positions(g0, pd.Series(1.0, index=g0["date"]), cost=0.0)
    bt_rows.append({"role": "买入持有(无成本)", "feature_set": "none", "model": "BuyHold",
                    "Accuracy": np.nan, "BalancedAccuracy": np.nan, "AUC": np.nan,
                    "exposure": 1.0, "CAGR": bh["年化收益(CAGR)"], "Vol": bh["年化波动"],
                    "Sharpe": bh["Sharpe"], "MaxDD": bh["最大回撤"],
                    "switches": 0, "累计成本": 0.0})
    bt_df = pd.DataFrame(bt_rows)
    save_df(bt_df, TRACK, "test_backtest.csv")
    print("\n=== 测试集 long-cash 回测（阈值 0.5，单边 10bp）===")
    print(bt_df[["role", "Accuracy", "AUC", "exposure", "CAGR", "Vol", "Sharpe",
                 "MaxDD", "switches"]].round(4).to_string(index=False))
    print("v1元数据买入持有:", {k: round(d["meta"]["backtest_buy_hold"][k], 4) for k in
                                 ["年化收益(CAGR)", "年化波动", "Sharpe", "最大回撤"]})

    # --- 5f. 分年度稳定性 ---
    yr_rows = []
    yr_seen = set()

    def _yearly_reg(series_name, fs, model):
        if (series_name, "regression") in yr_seen:
            return
        yr_seen.add((series_name, "regression"))
        g = get_pred("regression", fs, model).copy()
        g["year"] = g["date"].dt.year
        for yr, s in g.groupby("year"):
            m = eval_regression(s["target_log"], s["pred"])
            yr_rows.append({"task": "regression", "series": series_name, "year": int(yr),
                            "n": len(s), "RMSE": m["RMSE"], "IC_Spearman": m["IC_Spearman"],
                            "DA": m["DA"], "Accuracy": np.nan, "BalancedAccuracy": np.nan,
                            "AUC": np.nan, "Brier": np.nan})

    def _yearly_clf(series_name, fs, model):
        if (series_name, "classification") in yr_seen:
            return
        yr_seen.add((series_name, "classification"))
        g = get_pred("classification", fs, model).copy()
        g["year"] = g["date"].dt.year
        for yr, s in g.groupby("year"):
            try:
                m = eval_classification(s["target_dir"], s["pred"])
                acc, bacc, auc_, brier = (m["Accuracy"], m["BalancedAccuracy"],
                                          m["AUC"], m["Brier"])
            except ValueError:
                y = s["target_dir"].to_numpy()
                p = s["pred"].to_numpy()
                acc = accuracy_score(y, (p >= 0.5).astype(int))
                bacc = balanced_accuracy_score(y, (p >= 0.5).astype(int))
                auc_, brier = np.nan, float(np.mean((p - y) ** 2))
            yr_rows.append({"task": "classification", "series": series_name, "year": int(yr),
                            "n": len(s), "RMSE": np.nan, "IC_Spearman": np.nan, "DA": np.nan,
                            "Accuracy": acc, "BalancedAccuracy": bacc,
                            "AUC": auc_, "Brier": brier})

    for model in reg_models_run:
        _yearly_reg(f"候选({reg_fs}·{model})", reg_fs, model)
        v1fs = v1_same_model[("regression", model)]["feature_set"]
        _yearly_reg(f"v1同模型({v1fs}·{model})", v1fs, model)
    _yearly_reg(f"v1验证集最优({v1_reg_best['feature_set']}·{v1_reg_best['model']})",
                v1_reg_best["feature_set"], v1_reg_best["model"])

    for model in clf_models_run:
        _yearly_clf(f"候选({clf_fs}·{model})", clf_fs, model)
        v1fs = v1_same_model[("classification", model)]["feature_set"]
        _yearly_clf(f"v1同模型({v1fs}·{model})", v1fs, model)
    _yearly_clf(f"v1验证集最优({v1_clf_best['feature_set']}·{v1_clf_best['model']})",
                v1_clf_best["feature_set"], v1_clf_best["model"])
    _yearly_clf("永远看涨", "none", "AlwaysUp")

    yr = pd.DataFrame(yr_rows)
    save_df(yr, TRACK, "test_yearly_metrics.csv")
    print("\n=== 分年度稳定性（测试集）===")
    reg_yr = yr[yr.task == "regression"]
    piv = reg_yr.pivot_table(index="year", columns="series", values="IC_Spearman")
    reg_cols = [c for c in piv.columns if c.startswith("候选(")] + \
               [c for c in piv.columns if c.startswith("v1验证集最优")][:1] + \
               [f"v1同模型({v1_same_model[('regression', 'Ridge')]['feature_set']}·Ridge)"]
    reg_cols = [c for c in dict.fromkeys(reg_cols) if c in piv.columns]
    print("年度 Spearman IC（节选）:\n", piv[reg_cols].round(3).to_string())
    c_ridge = f"候选({reg_fs}·Ridge)"
    b_ridge = f"v1同模型({v1_same_model[('regression', 'Ridge')]['feature_set']}·Ridge)"
    if c_ridge in piv.columns and b_ridge in piv.columns:
        both = piv[[c_ridge, b_ridge]].dropna()
        print(f"[reg] 候选Ridge IC 更高年份: {(both[c_ridge] > both[b_ridge]).sum()}/{len(both)}")
    piv_rmse = reg_yr.pivot_table(index="year", columns="series", values="RMSE")
    if c_ridge in piv_rmse.columns and b_ridge in piv_rmse.columns:
        bothr = piv_rmse[[c_ridge, b_ridge]].dropna()
        print(f"[reg] 候选Ridge RMSE 更低年份: {(bothr[c_ridge] < bothr[b_ridge]).sum()}/{len(bothr)}")
    clf_yr = yr[yr.task == "classification"]
    pivc = clf_yr.pivot_table(index="year", columns="series", values="Accuracy")
    clf_cols = [c for c in pivc.columns if c.startswith("候选(")] + \
               [c for c in pivc.columns if c.startswith("v1验证集最优")][:1] + ["永远看涨"]
    clf_cols = [c for c in dict.fromkeys(clf_cols) if c in pivc.columns]
    print("年度 Accuracy（节选）:\n", pivc[clf_cols].round(3).to_string())
    for model in clf_models_run:
        cc = f"候选({clf_fs}·{model})"
        bc = f"v1同模型({v1_same_model[('classification', model)]['feature_set']}·{model})"
        if cc in pivc.columns and bc in pivc.columns:
            bothc = pivc[[cc, bc]].dropna()
            print(f"[clf·{model}] 候选 Accuracy 更高年份: {(bothc[cc] > bothc[bc]).sum()}/{len(bothc)}")

    # --- 5g. 标准化系数（训练集拟合）---
    coef_rows = []
    for fs, task, est, pname, pval in [
        (reg_fs, "regression", ridge_pipe(reg_alpha), "alpha", reg_alpha),
        (clf_fs, "classification", logit_pipe(clf_C), "C", clf_C),
    ]:
        cols = FEATURE_SETS_EXT[fs]
        est.fit(train[cols], train[TARGETS[task]])
        coefs = est.named_steps["model"].coef_.ravel()
        for c, w in zip(cols, coefs):
            coef_rows.append({
                "feature_set": fs, "task": task, "model": est.named_steps["model"].__class__.__name__,
                "param_name": pname, "param": pval, "feature": c,
                "label": FEATURE_LABELS.get(c, NEW_LABELS.get(c, c)),
                "coef_std": float(w), "abs_coef": float(abs(w)),
            })
    coef_df = pd.DataFrame(coef_rows).sort_values(["task", "abs_coef"], ascending=[True, False])
    save_df(coef_df, TRACK, "coef_selected.csv")
    print("\n=== 候选入选线性模型标准化系数（训练集）===")
    for task in ["regression", "classification"]:
        s = coef_df[coef_df.task == task]
        print(f"-- {task} ({s.feature_set.iloc[0]}) --")
        print(s[["feature", "label", "coef_std"]].round(4).to_string(index=False))

    timings["stage5_compare"] = round(time.time() - t0, 2)

    # ------------------------------------------------------------------
    # 运行元数据
    # ------------------------------------------------------------------
    meta = {
        "track": TRACK,
        "seed": SEED,
        "python": sys.version.split()[0],
        "numpy": np.__version__, "pandas": pd.__version__,
        "sample": {"start": str(sample.index.min().date()), "end": str(sample.index.max().date()),
                   "months": len(sample)},
        "splits": {"train": [str(train.index.min().date()), str(train.index.max().date()), len(train)],
                   "val": [str(val.index.min().date()), str(val.index.max().date()), len(val)],
                   "test": [str(test.index.min().date()), str(test.index.max().date()), len(test)]},
        "alpha_grid": ALPHA_GRID, "C_grid": C_GRID,
        "selected_candidates": selected,
        "regression_selected": selection["regression"],
        "classification_selected": selection["classification"],
        "final_test_configs_by_val": final_cfg,
        "timings_sec": {**timings, "total": round(time.time() - t_start, 2)},
        "notes": [
            "新特征全部因果；差分/滚动 z 的样本前端预热缺失填 0（仅训练集最前端）。",
            "全部特征集/超参/规则仅用训练集与验证集选择；测试集只用于最终报告。",
            "full_macro 与 price_macro 为验证集诊断后细化的候选，存在二次利用验证集的选择偏差风险。",
            "RF/HistGBDT 使用与 v1 相同的小网格在验证集调参（未碰测试集）。",
            "分类阈值固定 0.5（阈值迁移由 core track 负责，此处不重复）。",
        ],
    }
    save_json(meta, TRACK, "run_meta.json")
    print(f"\n[done] total elapsed = {meta['timings_sec']['total']} s")
    print("results dir:", EXP_DIR)
    return meta


EXP_DIR = ROOT / "experiments" / TRACK / "results"

if __name__ == "__main__":
    main()
