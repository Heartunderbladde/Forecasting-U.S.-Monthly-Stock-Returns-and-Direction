"""Track B：把因果 MA(1) 预测（月均价时间聚合结构）并入特征集，比较 v1 基线。
- 特征：ma1_forecast= c + θ·ε_t（预测 r_{t+1}），ma1_innov=ε_t；通胀/利率等原有特征不变。
- 年度重估 θ；只用 t 及以前信息；标准化在 Pipeline 内。
"""
import sys, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score
from sklearn.model_selection import ParameterGrid

from common import (load_base, save_df, ma1_walkforward_forecast, eval_classification,
                    bt_from_pred_series, make_pred_frame, best_threshold_by, fit_predict_val, predict_est)
from src.config import FEATURE_SETS, FEATURE_GROUPS, SWITCH_COST
from src.modeling import (model_specs, MODEL_LABELS, TASK_LABELS, reg_metrics, clf_metrics,
                          tune_on_validation)
from src.backtest import build_strategy, strategy_summary, buy_hold_summary

t_start = time.time()
d = load_base(); feat = d["feat"]; train, val, test = d["train"], d["val"], d["test"]
r = np.log(feat["SP500"] / feat["SP500"].shift(1))  # decimal log return
ma = ma1_walkforward_forecast(r)  # forecast in decimal
print("MA1 feature index:", ma.index.min().date(), "→", ma.index.max().date(),
      "| theta mean", round(ma["ma1_theta"].mean(), 3))

# 构造 sample2（与 v1 sample 同索引）
cols_need = list(dict.fromkeys(FEATURE_SETS["full"] + ["target_log", "target_simple", "target_dir"]))
s2 = feat.loc[d["sample"].index, cols_need].join(ma[["ma1_forecast", "ma1_innov"]])
assert s2.isna().sum().sum() == 0, s2.isna().sum()[s2.isna().sum() > 0]
tr2, va2, te2 = s2.loc[train.index], s2.loc[val.index], s2.loc[test.index]

SETS = {
    "price_ma": FEATURE_SETS["price"] + ["ma1_forecast", "ma1_innov"],
    "full_ma": FEATURE_SETS["full"] + ["ma1_forecast", "ma1_innov"],
}
print({k: len(v) for k, v in SETS.items()})

TARGETS = {"regression": "target_log", "classification": "target_dir"}

# ---------- 本地调参（仅改用自定义特征集） ----------
def tune_sets(train, val, sets):
    rows, best = [], {}
    for task in ["regression", "classification"]:
        ytr, yva = train[TARGETS[task]], val[TARGETS[task]]
        for fs, cols in sets.items():
            Xtr, Xva = train[cols], val[cols]
            for mname, (base, grid) in model_specs(task).items():
                bkey, bscore, brow = None, -np.inf, None
                for params in ParameterGrid(grid):
                    est = clone(base).set_params(**params).fit(Xtr, ytr)
                    pred = predict_est(est, Xva, task)
                    m = reg_metrics(yva, pred) if task == "regression" else clf_metrics(yva, pred)
                    score = -m["RMSE"] if task == "regression" else m["AUC"]
                    row = {"任务": TASK_LABELS[task], "特征集": fs, "模型": mname, "模型中文": MODEL_LABELS[mname],
                           "参数": str(params), **m}
                    rows.append(row)
                    if score > bscore:
                        bscore, bkey, brow = score, params, row
                best[(task, fs, mname)] = bkey
                rows.append({**brow, "是否最优": True})
    df = pd.DataFrame(rows); df["是否最优"] = df.get("是否最优").fillna(False).astype(bool)
    return df, best

def run_static_sets(train, val, test, sets, best):
    fit_df = pd.concat([train, val]); parts = []
    for task in ["regression", "classification"]:
        for fs, cols in sets.items():
            for mname, (base, _) in model_specs(task).items():
                est = clone(base).set_params(**best[(task, fs, mname)]).fit(fit_df[cols], fit_df[TARGETS[task]])
                pred = predict_est(est, test[cols], task)
                pc = (pred > 0).astype(int) if task == "regression" else (pred >= 0.5).astype(int)
                parts.append(pd.DataFrame({"task": task, "feature_set": fs, "model": mname, "date": test.index,
                                           "pred": pred, "pred_class": pc}))
    return pd.concat(parts, ignore_index=True)

def run_wf_sets(sample, test, sets, best):
    parts = []
    for year in sorted(test.index.year.unique()):
        ty = test[test.index.year == year]; first = ty.index.min()
        fit_df = sample.loc[: first - pd.DateOffset(months=1)]
        for task in ["regression", "classification"]:
            for fs, cols in sets.items():
                for mname, (base, _) in model_specs(task).items():
                    est = clone(base).set_params(**best[(task, fs, mname)]).fit(fit_df[cols], fit_df[TARGETS[task]])
                    pred = predict_est(est, ty[cols], task)
                    pc = (pred > 0).astype(int) if task == "regression" else (pred >= 0.5).astype(int)
                    parts.append(pd.DataFrame({"task": task, "feature_set": fs, "model": mname, "date": ty.index,
                                               "pred": pred, "pred_class": pc}))
    return pd.concat(parts, ignore_index=True)

def attach(preds, sample):
    out = preds.copy()
    out["target_log"] = sample.loc[out["date"], "target_log"].to_numpy()
    out["target_simple"] = sample.loc[out["date"], "target_simple"].to_numpy()
    out["target_dir"] = sample.loc[out["date"], "target_dir"].to_numpy().astype(int)
    return out

def evaluate(preds, task):
    rows = []
    sub = preds[preds.task == task]
    for (fs, m), g in sub.groupby(["feature_set", "model"], sort=False):
        g = g.sort_values("date")
        row = {"任务": TASK_LABELS[task], "特征集": fs, "模型": m, "模型中文": MODEL_LABELS[m], "样本月数": len(g)}
        row.update(reg_metrics(g["target_log"], g["pred"]) if task == "regression" else clf_metrics(g["target_dir"], g["pred"]))
        rows.append(row)
    return pd.DataFrame(rows)

t0 = time.time(); tune_df, best = tune_sets(tr2, va2, SETS); print("tune", round(time.time() - t0, 1), "s")
save_df(tune_df, "ma", "ma_tuning_results.csv")
val_best = tune_df[tune_df["是否最优"]].copy(); save_df(val_best, "ma", "ma_best_params.csv")

t0 = time.time(); ps = attach(run_static_sets(tr2, va2, te2, SETS, best), s2); print("static", round(time.time() - t0, 1), "s")
t0 = time.time(); pw = attach(run_wf_sets(s2, te2, SETS, best), s2); print("wf", round(time.time() - t0, 1), "s")
save_df(ps, "ma", "ma_predictions_static.csv"); save_df(pw, "ma", "ma_predictions_wf.csv")
st_clf, st_reg = evaluate(ps, "classification"), evaluate(ps, "regression")
wf_clf, wf_reg = evaluate(pw, "classification"), evaluate(pw, "regression")
save_df(st_clf, "ma", "ma_static_clf.csv"); save_df(st_reg, "ma", "ma_static_reg.csv")
save_df(wf_clf, "ma", "ma_wf_clf.csv"); save_df(wf_reg, "ma", "ma_wf_reg.csv")

print("\n=== val 最优 ===")
print(val_best[["任务", "特征集", "模型", "参数", "RMSE", "AUC", "DA", "Accuracy"]].round(3).to_string(index=False))
print("\n=== WF 分类 ===")
print(wf_clf[["特征集", "模型", "Accuracy", "BalancedAccuracy", "AUC", "PredUpRate", "F1"]].round(3).to_string(index=False))
print("\n=== WF 回归 ===")
print(wf_reg[["特征集", "模型", "RMSE", "R2", "IC_Pearson", "IC_Spearman", "DA"]].round(3).to_string(index=False))

# ---------- 验证集最优阈值 + 回测（每个特征集选一个验证集 AUC 最优分类器） ----------
rows = []
for fs in SETS:
    cand = val_best[(val_best["任务"] == "分类") & (val_best["特征集"] == fs)].sort_values("AUC", ascending=False)
    mname = cand.iloc[0]["模型"]
    est = clone(model_specs("classification")[mname][0]).set_params(**best[("classification", fs, mname)]).fit(tr2[SETS[fs]], tr2["target_dir"])
    vp = est.predict_proba(va2[SETS[fs]])[:, 1]
    thr_bacc, _ = best_threshold_by(va2["target_dir"], vp, "balanced_acc")
    sub = pw[(pw.task == "classification") & (pw.feature_set == fs) & (pw.model == mname)].sort_values("date")
    for rule, thr in [("0.5", 0.5), ("val_bacc", thr_bacc)]:
        cm = eval_classification(sub["target_dir"], sub["pred"], threshold=thr)
        bm = bt_from_pred_series(sub, threshold=thr)
        rows.append({"特征集": fs, "模型": mname, "规则": rule, "threshold": thr,
                     **{k: cm[k] for k in ["Accuracy", "BalancedAccuracy", "AUC", "PredUpRate"]},
                     **{k: bm[k] for k in ["年化收益(CAGR)", "Sharpe", "最大回撤", "持仓比例", "换仓次数"]}})
# 基线对照（来自 v1）
v1 = pd.read_csv("outputs/results/backtest_summary.csv")
rows.append({"特征集": "v1_full", "模型": "Logistic", "规则": "0.5", "threshold": 0.5,
             "Accuracy": 0.630, "BalancedAccuracy": 0.546, "AUC": 0.587, "PredUpRate": 0.790,
             "年化收益(CAGR)": 0.076, "Sharpe": 0.779, "最大回撤": -0.201, "持仓比例": 0.790, "换仓次数": 71})
bt_tab = pd.DataFrame(rows); save_df(bt_tab, "ma", "ma_strategy_summary.csv")
print("\n=== MA 特征策略对比 ===")
print(bt_tab.round(3).to_string(index=False))

# ---------- 简单基准：MA1 单独 / ret_1m + MA1（静态 & WF） ----------
min_rows = []
for name, cols in [("ma1_forecast_only", ["ma1_forecast"]), ("ma1_forecast+innov", ["ma1_forecast", "ma1_innov"]),
                   ("ret1m+ma1", ["ret_1m", "ma1_forecast"])]:
    s = s2[cols + ["target_log", "target_dir"]]
    tr, va, te = s.loc[tr2.index], s.loc[va2.index], s.loc[te2.index]
    from sklearn.linear_model import Ridge, LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    for task, model, tgt in [("reg", Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=1.0))]), "target_log"),
                             ("clf", Pipeline([("s", StandardScaler()), ("m", LogisticRegression(C=1.0, max_iter=2000))]), "target_dir")]:
        est = clone(model).fit(tr[cols], tr[tgt])
        if task == "reg":
            m = reg_metrics(te[tgt], est.predict(te[cols]))
        else:
            p = est.predict_proba(te[cols])[:, 1]
            m = clf_metrics(te[tgt], p)
        min_rows.append({"基准": name, "任务": task, "评估": "static_test", **m})
save_df(pd.DataFrame(min_rows), "ma", "ma_simple_benchmarks.csv")
print("\n=== 简单基准（静态测试）===")
print(pd.DataFrame(min_rows).round(3).to_string(index=False))
print("\n总用时", round(time.time() - t_start, 1), "s")
