"""验证候选改进：full3 概率集成 + 验证集选阈值（Balanced Accuracy）。
含验证集阈值曲线、测试期分年/分区间/成本敏感性、与基线对比、block bootstrap。"""
import sys, ast, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from common import (load_base, save_df, fit_predict_val, eval_classification, bt_from_pred_series,
                    make_pred_frame, best_threshold_by, threshold_scan_with_bt, EXP)
from src.config import FEATURE_SETS, SWITCH_COST
from src.modeling import model_specs, clf_metrics
from src.backtest import build_strategy, strategy_summary, buy_hold_summary

d = load_base(); train, val, test, pw = d["train"], d["val"], d["test"], d["pw"]
TASKS = {"回归": "regression", "分类": "classification"}
bp = pd.read_csv("outputs/results/best_params.csv")
best_params = {(TASKS[r["任务"]], r["特征集"], r["模型"]): ast.literal_eval(r["参数"]) for _, r in bp.iterrows()}

cfg = d["best_cfg"]["classification"]; fs_sel, model_sel = cfg["feature_set"], cfg["model"]
# val probs: full3 & selected
vprobs = {}
pw_probs = {}
for fs in ["full"]:
    for m in ["Logistic", "RandomForest", "HistGBDT"]:
        est, vp = fit_predict_val(train, val, FEATURE_SETS[fs], "classification",
                                  clone(model_specs("classification")[m][0]).set_params(**best_params[("classification", fs, m)]))
        vprobs[(fs, m)] = pd.Series(vp, index=val.index)
        sub = pw[(pw.task == "classification") & (pw.feature_set == fs) & (pw.model == m)].sort_values("date")
        pw_probs[(fs, m)] = pd.Series(sub["pred"].to_numpy(), index=sub["date"])
        if fs == fs_sel and m == model_sel:
            v_sel, t_sel = pd.Series(vp, index=val.index), pd.Series(sub["pred"].to_numpy(), index=sub["date"])

v_full3 = pd.concat(vprobs.values(), axis=1).mean(axis=1)
t_full3 = pd.concat(pw_probs.values(), axis=1).mean(axis=1)
print("val AUC full3:", round(roc_auc_score(val["target_dir"], v_full3), 3), "| selected:", round(roc_auc_score(val["target_dir"], v_sel), 3))
print("test AUC full3:", round(roc_auc_score(pw[(pw.task=="classification")&(pw.feature_set=="full")&(pw.model=="Logistic")].sort_values("date")["target_dir"], t_full3), 3))

# 验证集阈值表（含验证集回测）
val_actual = val[["target_log", "target_simple", "target_dir"]].copy()
vtab = threshold_scan_with_bt(val["target_dir"].to_numpy(), v_full3.to_numpy(), val.index,
                              val["target_simple"].to_numpy(), val["target_log"].to_numpy(), val["target_dir"].to_numpy(),
                              grid=np.round(np.arange(0.35, 0.601, 0.025), 3))
save_df(vtab, "core", "full3_val_threshold_curve.csv")
print("\n=== full3 验证集阈值曲线 ===")
print(vtab[["threshold", "accuracy", "balanced_acc", "pred_up_rate", "CAGR", "Sharpe", "MaxDD", "exposure"]].round(3).to_string(index=False))

# 验证集准则选阈值：balanced accuracy 最大 / accuracy 最大（加 exposure>=0.6 约束避免“永远看涨”）
t_bacc = best_threshold_by(val["target_dir"], v_full3, "balanced_acc")[0]
t_acc, _ = best_threshold_by(val["target_dir"], v_full3, "accuracy")
print("val-bacc thr:", t_bacc, "| val-acc thr:", t_acc)

sub = pw[(pw.task == "classification") & (pw.feature_set == "full") & (pw.model == "Logistic")].sort_values("date").copy()
actual_t = sub[["date", "target_log", "target_simple", "target_dir"]].copy()

def eval_candidate(prob_series, thr, name):
    prob_series = prob_series.sort_index()
    a = actual_t.set_index("date").reindex(prob_series.index)
    cm = eval_classification(a["target_dir"], prob_series.to_numpy(), threshold=thr)
    pf = make_pred_frame(prob_series.index, prob_series.to_numpy(), a, "classification", threshold=thr)
    bm = bt_from_pred_series(pf, threshold=thr)
    return {"name": name, "threshold": thr, **{k: cm[k] for k in ["Accuracy", "BalancedAccuracy", "AUC", "Precision", "Recall", "F1", "Brier", "PredUpRate", "TN", "FP", "FN", "TP"]},
            **{k: bm[k] for k in ["累计收益", "年化收益(CAGR)", "年化波动", "Sharpe", "最大回撤", "Calmar", "月胜率", "持仓月胜率", "持仓比例", "换仓次数", "累计成本"]}}

cands = [
    eval_candidate(t_full3, 0.5, "full3@0.5"),
    eval_candidate(t_full3, t_bacc, f"full3@val_bacc_{t_bacc}"),
    eval_candidate(t_full3, 0.475, "full3@0.475"),
    eval_candidate(t_sel, 0.5, "selected@0.5"),
    eval_candidate(t_sel, 0.475, "selected@0.475"),
]
# 买入持有
pf_bh = make_pred_frame(t_sel.index, np.ones(len(t_sel)), actual_t.set_index("date").reindex(t_sel.index), "classification", 0.5)
bh_strat = build_strategy(pf_bh.assign(pred_class=1), cost=0.0)
bh = buy_hold_summary(bh_strat)
cands.append({"name": "买入持有", "threshold": np.nan, **{k: bh[k] for k in ["累计收益", "年化收益(CAGR)", "年化波动", "Sharpe", "最大回撤", "Calmar", "月胜率", "持仓月胜率", "持仓比例", "换仓次数", "累计成本"]}})
cand_df = pd.DataFrame(cands)
save_df(cand_df, "core", "full3_candidates_test.csv")
print("\n=== 候选策略测试期对比 ===")
show_cols = ["name", "threshold", "Accuracy", "BalancedAccuracy", "AUC", "PredUpRate", "CAGR", "Sharpe", "MaxDD", "Calmar", "exposure" if "exposure" in cand_df.columns else "持仓比例", "换仓次数"]
print(cand_df[[c for c in ["name","threshold","Accuracy","BalancedAccuracy","AUC","PredUpRate","年化收益(CAGR)","Sharpe","最大回撤","Calmar","持仓比例","换仓次数"] if c in cand_df.columns]].round(3).to_string(index=False))

# 成本敏感性 full3@thr
rows = []
for c in [0.0, 0.0005, 0.001, 0.002, 0.005]:
    a = actual_t.set_index("date").reindex(t_full3.index)
    pf = make_pred_frame(t_full3.index, t_full3.to_numpy(), a, "classification", threshold=t_bacc)
    m = bt_from_pred_series(pf, threshold=t_bacc, cost=c)
    rows.append({"cost_bp": c * 10000, "CAGR": m["年化收益(CAGR)"], "Sharpe": m["Sharpe"], "MaxDD": m["最大回撤"], "累计收益": m["累计收益"]})
cs = pd.DataFrame(rows); save_df(cs, "core", "full3_cost_sensitivity.csv")
print("\n=== full3@val_bacc 成本敏感性 ===")
print(cs.round(3).to_string(index=False))

# 分区间 & 分年
def perf(prob, thr, mask):
    a = actual_t.set_index("date").reindex(prob.index)
    a = a[mask.reindex(a.index).fillna(False)]
    p = prob[a.index]
    cm = eval_classification(a["target_dir"], p.to_numpy(), threshold=thr)
    pf = make_pred_frame(a.index, p.to_numpy(), a, "classification", threshold=thr)
    bm = bt_from_pred_series(pf, threshold=thr)
    return {"n": len(a), "Accuracy": cm["Accuracy"], "Sharpe": bm["Sharpe"], "CAGR": bm["年化收益(CAGR)"], "MaxDD": bm["最大回撤"], "exposure": bm["持仓比例"]}

rows = []
for name, s, e in [("2002–2011", "2002-02-01", "2011-12-31"), ("2012–2023", "2012-01-01", "2023-06-30"), ("full", "2002-01-01", "2023-12-31")]:
    _idx = actual_t.set_index("date").index
    mask = pd.Series((_idx >= s) & (_idx <= e), index=_idx)
    for label, prob, thr in [("full3@val_bacc", t_full3, t_bacc), ("selected@0.5", t_sel, 0.5), ("buy&hold", t_sel, -1)]:
        if label == "buy&hold":
            a = actual_t.set_index("date").reindex(t_sel.index)[mask.reindex(t_sel.index).fillna(False)]
            eq = (1 + a["target_simple"]).cumprod()
            ret = a["target_simple"].to_numpy()
            rows.append({"period": name, "strategy": label, "n": len(a), "Accuracy": np.nan,
                         "Sharpe": float(np.mean(ret) / np.std(ret, ddof=1) * np.sqrt(12)),
                         "CAGR": float(eq.iloc[-1] ** (12 / len(a)) - 1),
                         "MaxDD": float(np.min(eq / eq.cummax() - 1)), "exposure": 1.0})
        else:
            rows.append({"period": name, "strategy": label, **perf(prob, thr, mask)})
sub_tab = pd.DataFrame(rows); save_df(sub_tab, "core", "full3_subperiods.csv")
print("\n=== 分区间 ===")
print(sub_tab.round(3).to_string(index=False))

# block bootstrap: full3@t_bacc vs selected@0.5 vs buy&hold on Sharpe diff
rng = np.random.default_rng(42)
a = actual_t.set_index("date").reindex(t_sel.index)
ret_f3 = pd.Series(make_pred_frame(t_full3.index, t_full3.to_numpy(), a, "classification", t_bacc).pipe(build_strategy, SWITCH_COST)["strategy_ret"].to_numpy(), index=t_sel.index)
ret_sel = pd.Series(build_strategy(make_pred_frame(t_sel.index, t_sel.to_numpy(), a, "classification", 0.5), SWITCH_COST)["strategy_ret"].to_numpy(), index=t_sel.index)
ret_bh = a["target_simple"]

def block_boot_diff(x, y, block=12, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    x = np.asarray(x); y = np.asarray(y); n = len(x)
    nblocks = int(np.ceil(n / block)); diffs = []
    def sharpe(r): return np.mean(r) / np.std(r, ddof=1) * np.sqrt(12)
    for _ in range(B):
        starts = rng.integers(0, n - block + 1, nblocks)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        diffs.append(sharpe(x[idx]) - sharpe(y[idx]))
    d = np.array(diffs)
    return float(np.mean(d)), float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), float(np.mean(d > 0))

bs = []
for name, x, y in [("full3 - selected@0.5", ret_f3.to_numpy(), ret_sel.to_numpy()),
                   ("full3 - buy&hold", ret_f3.to_numpy(), ret_bh.to_numpy()),
                   ("selected@0.5 - buy&hold", ret_sel.to_numpy(), ret_bh.to_numpy())]:
    m, lo, hi, p = block_boot_diff(x, y)
    bs.append({"对比": name, "Sharpe差均值": m, "CI2.5": lo, "CI97.5": hi, "P(差>0)": p})
bs = pd.DataFrame(bs); save_df(bs, "core", "full3_block_bootstrap.csv")
print("\n=== Block bootstrap（12 月块 ×2000）===")
print(bs.round(3).to_string(index=False))
