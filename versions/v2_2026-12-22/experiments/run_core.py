"""Track A：阈值选择、概率集成、基率调整；Track B 预备：简单动量/MA(1) 基准。

所有阈值/集成规则只在验证集（1980-10–2002-01）上选择；测试集只报告。
输出：experiments/core/results/*.csv
"""
from __future__ import annotations

import sys, json, ast, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
sys.path.insert(0, "experiments")

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, log_loss

from common import (
    load_base, save_df, save_json, fit_predict_val, predict_est, eval_classification,
    threshold_scan_with_bt, best_threshold_by, bt_from_pred_series, make_pred_frame,
    ma1_walkforward_forecast, EXP,
)
from src.config import FEATURE_SETS, SWITCH_COST, FEATURE_GROUPS
from src.modeling import model_specs, clf_metrics, reg_metrics
from src.backtest import build_strategy, strategy_summary

d = load_base()
sample, train, val, test, pw, feat = d["sample"], d["train"], d["val"], d["test"], d["pw"], d["feat"]
TASKS = {"回归": "regression", "分类": "classification"}
bp_df = pd.read_csv("outputs/results/best_params.csv")
best_params = {}
for _, r in bp_df.iterrows():
    best_params[(TASKS[r["任务"]], r["特征集"], r["模型"])] = ast.literal_eval(r["参数"])

# ===========================================================================
# A1. 验证集阈值 → 测试集迁移（逐配置）
# ===========================================================================
rows = []
val_probs, test_probs = {}, {}
for fs in FEATURE_SETS:
    cols = FEATURE_SETS[fs]
    for model_name in ["Logistic", "RandomForest", "HistGBDT"]:
        est, vp = fit_predict_val(train, val, cols, "classification",
                                  clone(model_specs("classification")[model_name][0]).set_params(**best_params[("classification", fs, model_name)]))
        val_probs[(fs, model_name)] = vp
        sub = pw[(pw.task == "classification") & (pw.feature_set == fs) & (pw.model == model_name)].sort_values("date")
        tp = sub["pred"].to_numpy()
        test_probs[(fs, model_name)] = pd.Series(tp, index=sub["date"])
        val_auc = roc_auc_score(val["target_dir"], vp)
        # 验证集阈值（两种准则）
        t_bacc, _ = best_threshold_by(val["target_dir"], vp, "balanced_acc")
        t_acc, _ = best_threshold_by(val["target_dir"], vp, "accuracy")
        # 测试集：0.5 / val-bacc / val-acc
        for rule, thr in [("0.5", 0.5), ("val_bacc", t_bacc), ("val_acc", t_acc)]:
            cm = eval_classification(sub["target_dir"], tp, threshold=thr)
            bm = bt_from_pred_series(sub, threshold=thr)
            rows.append({
                "特征集": fs, "模型": model_name, "规则": rule, "threshold": thr,
                "val_AUC": val_auc,
                "Accuracy": cm["Accuracy"], "BalancedAccuracy": cm["BalancedAccuracy"],
                "AUC": cm["AUC"], "PredUpRate": cm["PredUpRate"],
                "CAGR": bm["年化收益(CAGR)"], "Sharpe": bm["Sharpe"], "MaxDD": bm["最大回撤"],
                "exposure": bm["持仓比例"], "switches": bm["换仓次数"],
            })
        # 验证集上阈值对应的指标（用于比较阈值迁移）
thr_tab = pd.DataFrame(rows)
save_df(thr_tab, "core", "a1_threshold_transfer.csv")
print("=== A1 阈值迁移（9 个分类配置，测试集）===")
piv = thr_tab.pivot_table(index=["特征集", "模型"], columns="规则",
                          values=["Accuracy", "BalancedAccuracy", "Sharpe", "MaxDD", "exposure"])
print(piv.round(3).to_string())

# 选中配置（全量·逻辑回归）阈值曲线：验证 vs 测试
sel_fs, sel_model = "full", "Logistic"
vp = val_probs[(sel_fs, sel_model)]
sub = pw[(pw.task == "classification") & (pw.feature_set == sel_fs) & (pw.model == sel_model)].sort_values("date")
grid = np.round(np.arange(0.35, 0.66, 0.025), 3)
vrows = []
for t in grid:
    vrows.append({"threshold": t, "val_acc": accuracy_score(val["target_dir"], vp >= t),
                  "val_bacc": balanced_accuracy_score(val["target_dir"], vp >= t),
                  "val_up": (vp >= t).mean(),
                  "test_acc": accuracy_score(sub["target_dir"], sub["pred"] >= t),
                  "test_bacc": balanced_accuracy_score(sub["target_dir"], sub["pred"] >= t),
                  "test_up": (sub["pred"] >= t).mean()})
vrows = pd.DataFrame(vrows)
save_df(vrows, "core", "a1_selected_threshold_curve_val_vs_test.csv")
print("\n=== 选中配置阈值曲线（验证集 vs 测试集）===")
print(vrows.round(3).to_string(index=False))

# 阈值稳定性：在每个测试年份上，val-bacc 阈值 0.475 的效果
sel_thr = best_threshold_by(val["target_dir"], vp, "balanced_acc")[0]
print(f"\nval-bacc threshold = {sel_thr}")
sub = sub.copy(); sub["pred_class"] = (sub["pred"] >= sel_thr).astype(int)
sub["year"] = sub["date"].dt.year
yr = sub.groupby("year").apply(lambda g: pd.Series({
    "n": len(g), "acc": (g["pred_class"] == g["target_dir"]).mean(),
    "up_rate": g["target_dir"].mean(), "pred_up": g["pred_class"].mean()})).reset_index()
save_df(yr, "core", "a1_threshold_by_year.csv")
print("按年准确率（0.475）：命中率高于每年上涨月占比的年份数 =",
      int((yr["acc"] > yr["up_rate"]).sum()), "/", len(yr))

# ===========================================================================
# A2. 概率集成
# ===========================================================================
# 验证集概率矩阵
vmat = pd.DataFrame({k[0] + "|" + k[1]: v for k, v in val_probs.items()}, index=val.index)
# WF 测试概率矩阵（按日期对齐）
tmat = pd.DataFrame({k[0] + "|" + k[1]: v for k, v in test_probs.items()}).sort_index()
y_val = val["target_dir"].to_numpy()
y_test = tmat.index.to_series().map(pw[pw.task == "classification"].drop_duplicates("date").set_index("date")["target_dir"]).to_numpy()
act_test = pw[pw.task == "classification"].drop_duplicates("date").set_index("date").reindex(tmat.index)

val_aucs = {c: roc_auc_score(y_val, vmat[c]) for c in vmat.columns}
ranked = sorted(val_aucs, key=val_aucs.get, reverse=True)

ens_defs = {
    "all9_mean": list(vmat.columns),
    "full3_mean": ["full|Logistic", "full|RandomForest", "full|HistGBDT"],
    "price3_mean": ["price|Logistic", "price|RandomForest", "price|HistGBDT"],
    "price_val3_mean": ["price_val|Logistic", "price_val|RandomForest", "price_val|HistGBDT"],
    "top3_valAUC_mean": ranked[:3],
    "top5_valAUC_mean": ranked[:5],
}
erows = []
for name, cols in ens_defs.items():
    vp_e = vmat[cols].mean(axis=1).to_numpy()
    tp_e = tmat[cols].mean(axis=1).to_numpy()
    t_bacc, _ = best_threshold_by(y_val, vp_e, "balanced_acc")
    t_acc, _ = best_threshold_by(y_val, vp_e, "accuracy")
    for rule, thr in [("0.5", 0.5), ("val_bacc", t_bacc), ("val_acc", t_acc)]:
        cm = eval_classification(act_test["target_dir"], tp_e, threshold=thr)
        pf = make_pred_frame(tmat.index, tp_e, act_test, "classification", threshold=thr)
        bm = bt_from_pred_series(pf, threshold=thr)
        erows.append({"ensemble": name, "n_models": len(cols), "rule": rule, "threshold": thr,
                      "val_AUC": roc_auc_score(y_val, vp_e),
                      "val_acc@rule": accuracy_score(y_val, (vp_e >= thr).astype(int)),
                      "Accuracy": cm["Accuracy"], "BalancedAccuracy": cm["BalancedAccuracy"],
                      "AUC": cm["AUC"], "PredUpRate": cm["PredUpRate"],
                      "CAGR": bm["年化收益(CAGR)"], "Sharpe": bm["Sharpe"], "MaxDD": bm["最大回撤"],
                      "exposure": bm["持仓比例"], "switches": bm["换仓次数"]})
# 多数投票（9 模型；按各自 0.5 阈值）
votes = (vmat >= 0.5).astype(float).mean(axis=1)
vt = (tmat >= 0.5).astype(float).mean(axis=1)
for rule, vv, tv in [("majority_vote", votes, vt)]:
    pred_t = (tv >= 0.5).astype(int)
    cm = clf_metrics(act_test["target_dir"], pred_t)  # 用 0/1 作 prob 仅取 accuracy；AUC 不适用
    pf = make_pred_frame(tmat.index, pred_t.astype(float), act_test, "classification", threshold=0.5)
    bm = bt_from_pred_series(pf, threshold=0.5)
    erows.append({"ensemble": rule, "n_models": 9, "rule": "0.5", "threshold": 0.5,
                  "val_AUC": np.nan, "val_acc@rule": accuracy_score(y_val, (votes >= 0.5)),
                  "Accuracy": float((pred_t == act_test["target_dir"]).mean()),
                  "BalancedAccuracy": float(balanced_accuracy_score(act_test["target_dir"], pred_t)),
                  "AUC": np.nan, "PredUpRate": float(pred_t.mean()),
                  "CAGR": bm["年化收益(CAGR)"], "Sharpe": bm["Sharpe"], "MaxDD": bm["最大回撤"],
                  "exposure": bm["持仓比例"], "switches": bm["换仓次数"]})
ens = pd.DataFrame(erows)
save_df(ens, "core", "a2_ensemble_results.csv")
print("\n=== A2 集成（验证集选阈值）===")
print(ens[ens["rule"].isin(["0.5", "val_bacc"])].round(3).to_string(index=False))

# ===========================================================================
# A3. 基率（先验）调整：用过去 60 月上涨率 vs 扩展历史上涨率
# ===========================================================================
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

td = sample["target_dir"].astype(float)
prior_recent = td.shift(1).rolling(60, min_periods=36).mean()
prior_base = td.shift(1).expanding(min_periods=60).mean()
prior_recent = prior_recent.bfill().fillna(td.mean())
prior_base = prior_base.bfill().fillna(td.mean())
delta = logit(prior_recent) - logit(prior_base)
vp = pd.Series(val_probs[(sel_fs, sel_model)], index=val.index)
tp = pd.Series(test_probs[(sel_fs, sel_model)], index=test_probs[(sel_fs, sel_model)].index)
vp_adj = pd.Series(sigmoid(logit(vp) + delta.reindex(vp.index)), index=vp.index)
tp_adj = pd.Series(sigmoid(logit(tp) + delta.reindex(tp.index)), index=tp.index)
arows = []
for name, vpp, tpp in [("raw", vp, tp), ("prior_adj", vp_adj, tp_adj)]:
    t_bacc, _ = best_threshold_by(val["target_dir"], vpp, "balanced_acc")
    for rule, thr in [("0.5", 0.5), ("val_bacc", t_bacc)]:
        cm = eval_classification(sub["target_dir"], tpp, threshold=thr)
        bm = bt_from_pred_series(pd.DataFrame({"date": tp.index, "pred": tpp.values, "pred_class": (tpp.values >= thr).astype(int),
                                               "target_log": sub["target_log"].values, "target_simple": sub["target_simple"].values,
                                               "target_dir": sub["target_dir"].values}), threshold=thr)
        arows.append({"version": name, "rule": rule, "threshold": thr,
                      "val_Brier": float(-np.mean(np.where(val["target_dir"] == 1, np.log(np.clip(vpp, 1e-6, 1)), np.log(np.clip(1 - vpp, 1e-6, 1))))),
                      "Accuracy": cm["Accuracy"], "BalancedAccuracy": cm["BalancedAccuracy"], "AUC": cm["AUC"],
                      "Brier": cm["Brier"], "CAGR": bm["年化收益(CAGR)"], "Sharpe": bm["Sharpe"], "MaxDD": bm["最大回撤"]})
prior_tab = pd.DataFrame(arows)
save_df(prior_tab, "core", "a3_prior_adjust.csv")
print("\n=== A3 基率调整 ===")
print(prior_tab.round(3).to_string(index=False))

# ===========================================================================
# B0. 简单基准：仅 ret_1m 的 Ridge / Logistic；MA(1) 预测特征
# ===========================================================================
r = np.log(feat["SP500"] / feat["SP500"].shift(1)) * 100
ma = ma1_walkforward_forecast(r)
feat2 = feat.join(ma)
rows = []
# 仅 ret_1m（静态测试 + WF）
for name, cols in [("ret_1m_only", ["ret_1m"]), ("ma1_only", ["ma1_forecast"]), ("ret_1m+ma1", ["ret_1m", "ma1_forecast"])]:
    s = feat2.loc[sample.index, cols].copy()
    s["target_log"] = sample["target_log"]; s["target_simple"] = sample["target_simple"]; s["target_dir"] = sample["target_dir"]
    tr, va, te = s.loc[train.index], s.loc[val.index], s.loc[test.index]
    # Ridge / Logistic (固定小模型)
    for task, model_cls, target in [("regression", Ridge(alpha=100.0), "target_log"), ("classification", LogisticRegression(C=0.1, max_iter=2000), "target_dir")]:
        est = clone(model_cls).fit(tr[cols], tr[target])
        if task == "regression":
            pred_va = est.predict(va[cols]); pred_te = est.predict(te[cols])
            rows.append({"基准": name, "任务": "回归", "评估": "static_test", **reg_metrics(te[target], pred_te)})
        else:
            pv = est.predict_proba(va[cols])[:, 1]; pt = est.predict_proba(te[cols])[:, 1]
            rows.append({"基准": name, "任务": "分类", "评估": "static_test", **clf_metrics(te[target], pt)})
save_df(pd.DataFrame(rows), "core", "b0_simple_benchmarks_static.csv")
print("\n=== B0 简单基准（静态测试）===")
print(pd.DataFrame(rows).round(3).to_string(index=False))
# 保存 MA 特征供后续使用
ma.to_csv("experiments/core/ma1_features_full.csv", encoding="utf-8-sig")
print("\n已完成 core 实验；结果在 experiments/core/results/")
