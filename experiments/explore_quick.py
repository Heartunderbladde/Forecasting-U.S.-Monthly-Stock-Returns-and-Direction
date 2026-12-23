"""快速诊断：阈值、概率集成、MA(1) 时间聚合结构。只写 experiments/，不动主结果。"""
import sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, brier_score_loss, confusion_matrix
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from src.config import RES_DIR, FEATURE_SETS, SWITCH_COST
from src.data import load_raw, clean_raw, build_features, get_main_sample, split_sample
from src.backtest import build_strategy, strategy_summary, buy_hold_summary
from src.modeling import clf_metrics, reg_metrics

OUT = "experiments/results/"
raw = load_raw(); feat = build_features(clean_raw(raw)); sample = get_main_sample(feat)
train, val, test = split_sample(sample)
pw = pd.read_csv(RES_DIR / "predictions_walkforward.csv", parse_dates=["date"])
ps = pd.read_csv(RES_DIR / "predictions_static.csv", parse_dates=["date"])

def bt_metrics(pred_sub, threshold=0.5, cost=SWITCH_COST):
    g = pred_sub.sort_values("date").copy()
    g["pred_class"] = (g["pred"] >= threshold).astype(int)
    st = build_strategy(g, cost)
    m = strategy_summary(st, cost)
    return m

print("=== 1) 阈值扫描（仅诊断，最终须用验证集选阈值） ===")
all_clf = pw[pw.task == "classification"]
sel = all_clf[(all_clf.feature_set == "full") & (all_clf.model == "Logistic")].sort_values("date")
rows = []
for t in np.round(np.arange(0.30, 0.76, 0.025), 3):
    pred = (sel["pred"].to_numpy() >= t).astype(int)
    acc = accuracy_score(sel["target_dir"], pred)
    bacc = balanced_accuracy_score(sel["target_dir"], pred)
    cm = confusion_matrix(sel["target_dir"], pred, labels=[0, 1]).ravel()
    m = bt_metrics(sel, t)
    rows.append({"threshold": t, "accuracy": acc, "balanced_acc": bacc, "pred_up_rate": pred.mean(),
                 "TN": cm[0], "FP": cm[1], "FN": cm[2], "TP": cm[3], "CAGR": m["年化收益(CAGR)"],
                 "Sharpe": m["Sharpe"], "MaxDD": m["最大回撤"], "exposure": m["持仓比例"], "switches": m["换仓次数"]})
th = pd.DataFrame(rows)
th.to_csv(OUT + "threshold_scan_selected_wf.csv", index=False, encoding="utf-8-sig")
print(th.loc[th["accuracy"].idxmax()].round(3).to_dict())
print(th.loc[(th["threshold"] - 0.5).abs().idxmin()].round(3).to_dict())

# 验证集上的最优阈值（用验证集预测重新生成：train 拟合、val 预测）
print("\n=== 1b) 验证集阈值选择 ===")
from src.modeling import tune_on_validation, select_best_configs, model_specs
from sklearn.base import clone
best = json.loads((RES_DIR / "run_metadata.json").read_text(encoding="utf-8"))["best_cfg"]
tune_df = tune_on_validation(train, val)[0] if False else None
# 直接拟合验证集最优分类模型（已知参数）
model_name = best["classification"]["model"]; fs = best["classification"]["feature_set"]
params = best["classification"]["params"]
base, _ = model_specs("classification")[model_name]
est = clone(base).set_params(**params).fit(train[FEATURE_SETS[fs]], train["target_dir"])
val_prob = est.predict_proba(val[FEATURE_SETS[fs]])[:, 1]
val_rows = []
for t in np.round(np.arange(0.25, 0.76, 0.025), 3):
    pred = (val_prob >= t).astype(int)
    val_rows.append({"threshold": t, "accuracy": accuracy_score(val["target_dir"], pred),
                     "balanced_acc": balanced_accuracy_score(val["target_dir"], pred),
                     "pred_up_rate": pred.mean()})
vt = pd.DataFrame(val_rows); vt.to_csv(OUT + "threshold_scan_val.csv", index=False, encoding="utf-8-sig")
print("val acc max:", vt.loc[vt["accuracy"].idxmax()].round(3).to_dict())
print("val bacc max:", vt.loc[vt["balanced_acc"].idxmax()].round(3).to_dict())

print("\n=== 2) 概率集成（诊断；权重不调，测试仅作参考） ===")
# 基于 WF 预测，按日期对齐
piv = pw[pw.task == "classification"].pivot_table(index="date", columns=["feature_set", "model"], values="pred")
prod = pw[pw.task == "classification"].pivot_table(index="date", columns=["feature_set", "model"], values="pred_class")
y = pw[pw.task == "classification"].drop_duplicates("date").set_index("date")["target_dir"].reindex(piv.index)
ens = {}
ens["all_models_mean"] = piv.mean(axis=1)
ens["full_models_mean"] = piv["full"].mean(axis=1)
ens["price_models_mean"] = piv["price"].mean(axis=1)
ens["full_logistic_rf_hgb"] = piv["full"].mean(axis=1)
# 投票（9 个配置）
ens["all_models_vote"] = (prod.mean(axis=1) >= 0.5).astype(float)
act = pw[pw.task == "classification"].drop_duplicates("date").set_index("date")
rows = []
for name, prob in ens.items():
    pred = (prob >= 0.5).astype(int)
    m = clf_metrics(y, prob)
    a = act.reindex(prob.index)
    btm = bt_metrics(pd.DataFrame({"date": list(prob.index), "pred": prob.values, "pred_class": pred.values,
                                   "target_log": a["target_log"].values, "target_simple": a["target_simple"].values,
                                   "target_dir": a["target_dir"].values}), 0.5)
    rows.append({"ensemble": name, "AUC": m["AUC"], "Accuracy": m["Accuracy"], "BalancedAcc": m["BalancedAccuracy"],
                 "PredUpRate": m["PredUpRate"], "CAGR": btm["年化收益(CAGR)"], "Sharpe": btm["Sharpe"], "MaxDD": btm["最大回撤"]})
    # threshold sweep best accuracy on test (diagnostic only)
    best_acc = max(accuracy_score(y, (prob >= t).astype(int)) for t in np.arange(0.4, 0.72, 0.025))
    rows[-1]["max_acc_threshold_diag"] = best_acc
print(pd.DataFrame(rows).round(3).to_string(index=False))
pd.DataFrame(rows).to_csv(OUT + "ensemble_scan_wf.csv", index=False, encoding="utf-8-sig")

print("\n=== 3) MA(1) / 时间聚合结构 ===")
p = feat["SP500"]; r = np.log(p / p.shift(1)) * 100  # percent log ret
df = pd.DataFrame({"r": r}).dropna()
print("ACF:", [round(df["r"].autocorr(k), 3) for k in range(1, 7)])
# 估计 MA(1): r_t = c + eps_t + theta * eps_{t-1}
def ma1_fit(r_train):
    r = np.asarray(r_train, float)
    c = r.mean()
    best = None
    for theta in np.linspace(-0.95, 0.95, 381):
        eps = np.zeros(len(r)); e_prev = 0.0; sse = 0.0
        for i, x in enumerate(r):
            e = x - c - theta * e_prev
            eps[i] = e; sse += e * e; e_prev = e
        if best is None or sse < best[0]:
            best = (sse, theta)
    sse, theta = best
    eps = np.zeros(len(r)); e_prev = 0.0
    for i, x in enumerate(r):
        e = x - c - theta * e_prev; eps[i] = e; e_prev = e
    return c, theta, eps

c, theta, eps = ma1_fit(r.loc["1881-01-01":"1980-09-01"].dropna())
print(f"train MA(1): c={c:.4f}, theta={theta:.3f}")
# 全序列 one-step 预测（walk-forward 用截至 t-1 的 epsilon 与训练参数，避免未来）
# 用训练参数固定 theta（不逐年重估，先看上限；之后再严格 WF）
full_idx = r.dropna().index
rr = r.dropna().values
eps_all = np.zeros(len(rr)); e_prev = 0.0
for i, x in enumerate(rr):
    e = x - c - theta * e_prev; eps_all[i] = e; e_prev = e
pred_next = np.zeros(len(rr))
pred_next[1:] = c + theta * eps_all[:-1]
ma = pd.DataFrame({"r": rr, "pred": pred_next, "eps": eps_all}, index=full_idx)
for split_name, sl in [("train", train.index), ("val", val.index), ("test", test.index)]:
    sub = ma.loc[sl]
    m = reg_metrics(sub["r"].values / 100, sub["pred"].values / 100)
    print(split_name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
# MA(1) 方向 + long-cash（简单阈值：预测>0 做多）
test_ma = ma.loc[test.index].copy()
test_ma["pred_class"] = (test_ma["pred"] > 0).astype(int)
test_ma["target_simple"] = test["target_simple"].values
test_ma["target_log"] = test["target_log"].values
test_ma["target_dir"] = test["target_dir"].values
tma = test_ma.reset_index()
tma = tma.rename(columns={tma.columns[0]: "date"})
st = build_strategy(tma, SWITCH_COST)
print("MA(1) backtest:", {k: round(v, 3) for k, v in strategy_summary(st, SWITCH_COST).items() if k in ["年化收益(CAGR)", "Sharpe", "最大回撤", "持仓比例", "换仓次数"]})
# MA(1) 概率/阈值近似：直接用预测 > 阈值 做多；扫描阈值（诊断）
for t in [0.0, 0.05, 0.1, 0.15, 0.2]:
    tmp = tma.copy(); tmp["pred_class"] = (tmp["pred"] > t).astype(int)
    m = strategy_summary(build_strategy(tmp, SWITCH_COST), SWITCH_COST)
    print(f"MA(1) thr>{t}: CAGR={m['年化收益(CAGR)']:.3f} Sharpe={m['Sharpe']:.3f} MDD={m['最大回撤']:.3f} exp={m['持仓比例']:.2f} sw={m['换仓次数']}")
# 阈值表关键行
print("\nthreshold rows 0.40-0.60:")
print(th[(th.threshold>=0.40)&(th.threshold<=0.60)][["threshold","accuracy","balanced_acc","pred_up_rate","CAGR","Sharpe","MaxDD"]].round(3).to_string(index=False))
