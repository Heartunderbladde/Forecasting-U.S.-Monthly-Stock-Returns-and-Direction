"""多期限扩展：3 个月 / 6 个月未来收益与方向（重叠样本，仅作扩展）。
严格 purge：训练样本标签必须在预测时点已实现（s + h <= t）。"""
import sys, warnings, time
warnings.filterwarnings("ignore")
sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from common import load_base, save_df, eval_regression, eval_classification, bt_from_pred_series
from src.config import FEATURE_SETS, SWITCH_COST
from src.modeling import reg_metrics, clf_metrics
from src.backtest import build_strategy, strategy_summary

d = load_base(); feat = d["feat"]; sample0 = d["sample"]
P = feat["SP500"]
def make_sample(h):
    s = sample0.copy()
    s["target_log"] = np.log(P.shift(-h) / P).loc[s.index]
    s["target_simple"] = (P.shift(-h) / P - 1).loc[s.index]
    s["target_dir"] = (s["target_log"] > 0).astype(int)
    return s.dropna()

def ts_split(s, h):
    n = len(s); tr_end = int(n * 0.70); va_end = int(n * 0.85)
    train = s.iloc[:tr_end - (h - 1)] if h > 1 else s.iloc[:tr_end]
    val = s.iloc[tr_end: va_end - (h - 1)] if h > 1 else s.iloc[tr_end: va_end]
    test = s.iloc[va_end:]
    return train, val, test

def models():
    return {
        "Ridge": Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=100.0))]),
        "Logistic": Pipeline([("s", StandardScaler()), ("m", LogisticRegression(C=0.1, max_iter=3000))]),
        "HistGBDT": HistGradientBoostingRegressor(learning_rate=0.03, max_depth=2, max_iter=100, min_samples_leaf=20, early_stopping=False, random_state=42),
        "HistGBDT_clf": HistGradientBoostingClassifier(learning_rate=0.03, max_depth=2, max_iter=100, min_samples_leaf=20, early_stopping=False, random_state=42),
    }

rows = []
t0 = time.time()
for h in [1, 3, 6]:
    s = make_sample(h)
    train, val, test = ts_split(s, h)
    for fs in ["price", "full"]:
        cols = FEATURE_SETS[fs]
        for task, names in [("regression", ["Ridge", "HistGBDT"]), ("classification", ["Logistic", "HistGBDT_clf"])]:
            for name in names:
                est = models()[name]
                # static
                est_st = clone(est).fit(pd.concat([train, val])[cols], pd.concat([train, val])["target_"+("log" if task == "regression" else "dir")])
                if task == "regression":
                    pred = est_st.predict(test[cols])
                    m = reg_metrics(test["target_log"], pred)
                else:
                    prob = est_st.predict_proba(test[cols])[:, 1]
                    m = clf_metrics(test["target_dir"], prob)
                rows.append({"h": h, "特征集": fs, "任务": task, "模型": name, "评估": "static", "n_train": len(train), "n_test": len(test), **m})
                # walk-forward：预测 Y 年时训练到首个测试月前 h 个月
                parts = []
                for year in sorted(test.index.year.unique()):
                    ty = test[test.index.year == year]; first = ty.index.min()
                    cutoff = first - pd.DateOffset(months=h)
                    fit = s.loc[:cutoff]
                    est_w = clone(est).fit(fit[cols], fit["target_" + ("log" if task == "regression" else "dir")])
                    if task == "regression":
                        parts.append(pd.DataFrame({"date": ty.index, "pred": est_w.predict(ty[cols]), "target_log": ty["target_log"]}))
                    else:
                        parts.append(pd.DataFrame({"date": ty.index, "pred": est_w.predict_proba(ty[cols])[:, 1], "target_dir": ty["target_dir"]}))
                wf = pd.concat(parts, ignore_index=True)
                if task == "regression":
                    m = reg_metrics(wf["target_log"], wf["pred"])
                else:
                    m = clf_metrics(wf["target_dir"], wf["pred"])
                rows.append({"h": h, "特征集": fs, "任务": task, "模型": name, "评估": "wf", "n_train": np.nan, "n_test": len(wf), **m})
res = pd.DataFrame(rows)
save_df(res, "core", "horizon_extension_results.csv")
print(res[["h", "特征集", "任务", "模型", "评估", "RMSE", "R2", "IC_Pearson", "IC_Spearman", "DA", "Accuracy", "BalancedAccuracy", "AUC"]].round(3).to_string(index=False))
print("用时", round(time.time() - t0, 1), "s")
