"""超参数网格细化：Logistic C 与 Ridge alpha 更宽网格（验证集选择，WF 测试报告）。"""
import sys, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from common import (load_base, save_df, wf_predict, fit_predict_val, eval_classification,
                    eval_regression, bt_from_pred_series, make_pred_frame, best_threshold_by)
from src.config import FEATURE_SETS

d = load_base(); train, val, test, sample = d["train"], d["val"], d["test"], d["sample"]
rows = []
t0 = time.time()
for fs in ["price", "price_val", "full"]:
    cols = FEATURE_SETS[fs]
    # ---- Logistic C ----
    for C in [0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.2, 0.5, 1.0, 10.0]:
        est = Pipeline([("s", StandardScaler()), ("m", LogisticRegression(C=C, max_iter=3000, solver="lbfgs", random_state=42))])
        est.fit(train[cols], train["target_dir"])
        vp = est.predict_proba(val[cols])[:, 1]
        rows.append({"任务": "分类", "特征集": fs, "参数": f"C={C}", "val_AUC": roc_auc_score(val["target_dir"], vp),
                     "val_Acc": accuracy_score(val["target_dir"], vp >= 0.5),
                     "val_BAcc": balanced_accuracy_score(val["target_dir"], vp >= 0.5)})
    # ---- Ridge alpha ----
    for a in [0.01, 0.1, 1, 10, 30, 100, 300, 1000, 3000]:
        est = Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=a))])
        est.fit(train[cols], train["target_log"])
        vp = est.predict(val[cols])
        m = eval_regression(val["target_log"], vp)
        rows.append({"任务": "回归", "特征集": fs, "参数": f"alpha={a}", "val_RMSE": m["RMSE"], "val_R2": m["R2"],
                     "val_IC_Pearson": m["IC_Pearson"], "val_IC_Spearman": m["IC_Spearman"], "val_DA": m["DA"]})
grid = pd.DataFrame(rows); save_df(grid, "core", "hyper_grid_val.csv")
print(grid.round(4).to_string(index=False))

# WF 测试：每个特征集选取 val AUC 最优 C、val Acc 最优 C、val RMSE 最优 alpha
wf_rows = []
for fs in ["price", "price_val", "full"]:
    sub_c = grid[(grid["任务"] == "分类") & (grid["特征集"] == fs)]
    chosen = {
        "val_AUC_best": sub_c.sort_values("val_AUC", ascending=False).iloc[0]["参数"],
        "val_Acc_best": sub_c.sort_values("val_Acc", ascending=False).iloc[0]["参数"],
        "v1_C=0.1": "C=0.1",
    }
    for tag, pstr in chosen.items():
        C = float(pstr.split("=")[1])
        est = Pipeline([("s", StandardScaler()), ("m", LogisticRegression(C=C, max_iter=3000, solver="lbfgs", random_state=42))])
        # validation threshold using train-fitted model
        est.fit(train[FEATURE_SETS[fs]], train["target_dir"])
        vp = est.predict_proba(val[FEATURE_SETS[fs]])[:, 1]
        t_bacc, _ = best_threshold_by(val["target_dir"], vp, "balanced_acc")
        wf = wf_predict(sample, test, FEATURE_SETS[fs], "classification", clone(est))
        for rule, thr in [("0.5", 0.5), ("val_bacc", t_bacc)]:
            cm = eval_classification(wf["target_dir"], wf["pred"], threshold=thr)
            bm = bt_from_pred_series(wf, threshold=thr)
            wf_rows.append({"特征集": fs, "类别": "分类", "选择": tag, "参数": pstr, "规则": rule, "threshold": thr,
                            "Accuracy": cm["Accuracy"], "BalancedAccuracy": cm["BalancedAccuracy"], "AUC": cm["AUC"],
                            "Sharpe": bm["Sharpe"], "CAGR": bm["年化收益(CAGR)"], "MaxDD": bm["最大回撤"], "switches": bm["换仓次数"]})
    sub_r = grid[(grid["任务"] == "回归") & (grid["特征集"] == fs)]
    chosen_r = {"val_RMSE_best": sub_r.sort_values("val_RMSE").iloc[0]["参数"], "v1_alpha=100": "alpha=100"}
    for tag, pstr in chosen_r.items():
        a = float(pstr.split("=")[1])
        est = Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=a))])
        wf = wf_predict(sample, test, FEATURE_SETS[fs], "regression", clone(est))
        m = eval_regression(wf["target_log"], wf["pred"])
        wf_rows.append({"特征集": fs, "类别": "回归", "选择": tag, "参数": pstr, "规则": "", "threshold": np.nan, **m})
wdf = pd.DataFrame(wf_rows); save_df(wdf, "core", "hyper_wf_test.csv")
print("\n=== WF 测试 ===")
print(wdf.round(3).to_string(index=False))
print("用时", round(time.time() - t0, 1), "s")
