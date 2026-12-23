"""组合实验：price_macro·Ridge + Huber 稳健回归；full3 集成 + 分档仓位（探索）。"""
import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "."); sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/d_features")
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, HuberRegressor
from common import load_base, save_df, wf_predict, eval_regression, eval_classification, bt_from_pred_series, make_pred_frame, fit_predict_val, best_threshold_by
from features import build_extended_features
from src.config import FEATURE_SETS, SWITCH_COST
from src.modeling import model_specs
from src.backtest import build_strategy, strategy_summary

d = load_base(); feat, sample, train, test, pw = d["feat"], d["sample"], d["train"], d["test"], d["pw"]
ext = build_extended_features(feat)
df = ext.loc[sample.index].copy()  # 限制在主样本窗口；已含 target_* 列
cols_pm = FEATURE_SETS["price"] + ["long_rate_rz", "cpi_rz", "ret1_x_vol12"]
cols_full = FEATURE_SETS["full"]
assert df.loc[sample.index, cols_pm + cols_full + ["target_log"]].isna().sum().sum() == 0

def fit_val_test(name, est, cols):
    tr_df = df.loc[train.index]
    est_v = clone(est).fit(tr_df[cols], tr_df["target_log"])
    vp = est_v.predict(df.loc[d["val"].index, cols])
    wf = wf_predict(df, df.loc[test.index], cols, "regression", clone(est))
    vm, tm = eval_regression(df.loc[d["val"].index, "target_log"], vp), eval_regression(wf["target_log"], wf["pred"])
    out = {"name": name, "val_RMSE": vm["RMSE"], "val_R2": vm["R2"], "val_IC_S": vm["IC_Spearman"], "wf_RMSE": tm["RMSE"], "wf_R2": tm["R2"], "wf_IC_P": tm["IC_Pearson"], "wf_IC_S": tm["IC_Spearman"], "wf_DA": tm["DA"]}
    return out, pd.Series(vp, index=d["val"].index), pd.Series(wf["pred"].to_numpy(), index=wf["date"])

rows = []; val_pred = {}; test_pred = {}
for name, est, cols in [
    ("price_macro_Ridge100", Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=100))]), cols_pm),
    ("full_Huber10000_135", Pipeline([("s", StandardScaler()), ("m", HuberRegressor(alpha=10000, epsilon=1.35, max_iter=1000))]), cols_full),
    ("price_Huber1000_135", Pipeline([("s", StandardScaler()), ("m", HuberRegressor(alpha=1000, epsilon=1.35, max_iter=1000))]), FEATURE_SETS["price"]),
    ("pm_Huber1000_135", Pipeline([("s", StandardScaler()), ("m", HuberRegressor(alpha=1000, epsilon=1.35, max_iter=1000))]), cols_pm),
    ("pm_Huber10000_135", Pipeline([("s", StandardScaler()), ("m", HuberRegressor(alpha=10000, epsilon=1.35, max_iter=1000))]), cols_pm),
]:
    r, vp, tp = fit_val_test(name, est, cols); rows.append(r); val_pred[name] = vp; test_pred[name] = tp
tab = pd.DataFrame(rows); save_df(tab, "combo", "regression_models_val_wf.csv")
print("=== 回归单模型 ==="); print(tab.round(4).to_string(index=False))

# 两两/三模型简单平均（权重仅用验证集 RMSE 选，等权与 0.5/0.75 网格）
base_names = ["price_macro_Ridge100", "full_Huber10000_135"]
val_actual = df.loc[d["val"].index, "target_log"]
best_w = None
for w in np.round(np.arange(0, 1.01, 0.1), 2):
    vp = w * val_pred[base_names[0]] + (1 - w) * val_pred[base_names[1]]
    rm = eval_regression(val_actual, vp)["RMSE"]
    if best_w is None or rm < best_w[0]: best_w = (rm, w)
print("blend val best w (price_macro Ridge weight):", best_w)
for tag, w in [("blend_0.5", 0.5), ("blend_val_best", best_w[1])]:
    vp = w * val_pred[base_names[0]] + (1 - w) * val_pred[base_names[1]]
    tp = w * test_pred[base_names[0]] + (1 - w) * test_pred[base_names[1]]
    a = df.loc[tp.index, "target_log"]
    vm, tm = eval_regression(val_actual, vp), eval_regression(a, tp)
    r = {"name": tag, "val_RMSE": vm["RMSE"], "val_R2": vm["R2"], "val_IC_S": vm["IC_Spearman"], "wf_RMSE": tm["RMSE"], "wf_R2": tm["R2"], "wf_IC_P": tm["IC_Pearson"], "wf_IC_S": tm["IC_Spearman"], "wf_DA": tm["DA"]}
    rows.append(r); print(r)
    # save predictions
    pd.DataFrame({"date": tp.index, "pred": tp.values, "target_log": a.values}).to_csv(f"experiments/combo/results/pred_{tag}.csv", index=False, encoding="utf-8-sig")
tab2 = pd.DataFrame(rows); save_df(tab2, "combo", "regression_models_and_blends.csv")

# ---- 分类：full3 集成 + tier 分档（探索；规则沿用 f_backtest 的 valST 选档） ----
# 直接使用 v1 full3 平均概率（与 core 同法）
vps = []; tps = []
for m in ["Logistic", "RandomForest", "HistGBDT"]:
    sub = pw[(pw.task == "classification") & (pw.feature_set == "full") & (pw.model == m)].sort_values("date")
    tps.append(pd.Series(sub["pred"].to_numpy(), index=sub["date"]))
    import ast as _ast
    _bp = pd.read_csv("outputs/results/best_params.csv")
    _row = _bp[(_bp["任务"] == "分类") & (_bp["特征集"] == "full") & (_bp["模型"] == m)].iloc[0]
    _params = _ast.literal_eval(_row["参数"])
    est, vp = fit_predict_val(train, d["val"], FEATURE_SETS["full"], "classification", clone(model_specs("classification")[m][0]).set_params(**_params))
    vps.append(pd.Series(vp, index=d["val"].index))
# 注意：RF/HGB 参数需从 best_params.csv 取；为简便从 v1 保存的 val 概率无法获得，改用 WF 测试概率与验证集阈值来自 core 结果
print("\n(full3 分档组合仅用 v1 已缓存的 full3 测试概率；阈值/档位取自 core/f_backtest 预注册结果)")
tp = pd.concat(tps, axis=1).mean(axis=1).sort_index()
act = pw[pw.task == "classification"].drop_duplicates("date").set_index("date").reindex(tp.index)
rows = []
for tag, pos_fn in [
    ("binary@0.45", lambda p: (p >= 0.45).astype(float)),
    ("tier_0.475_0.60_0.75", lambda p: np.where(p < 0.475, 0.0, np.where(p < 0.60, 0.75, 1.0))),
    ("tier_0.475_0.60_0.50", lambda p: np.where(p < 0.475, 0.0, np.where(p < 0.60, 0.50, 1.0))),
    ("tier_0.475_0.525_0.50", lambda p: np.where(p < 0.475, 0.0, np.where(p < 0.525, 0.50, 1.0))),
]:
    pos = pd.Series(pos_fn(tp.to_numpy()), index=tp.index)
    g = pd.DataFrame({"date": tp.index, "pred_class": (pos > 0).astype(int), "position": pos.values,
                      "target_simple": act["target_simple"].values, "target_log": act["target_log"].values, "target_dir": act["target_dir"].values})
    # custom position backtest
    prev = np.concatenate([[0.0], pos.values[:-1]])
    sw = np.abs(pos.values - prev)
    ret = pos.values * g["target_simple"].values - SWITCH_COST * sw
    eq = np.cumprod(1 + ret); n = len(ret)
    rows.append({"rule": tag, "CAGR": eq[-1] ** (12 / n) - 1, "Vol": np.std(ret, ddof=1) * np.sqrt(12),
                 "Sharpe": np.mean(ret) / np.std(ret, ddof=1) * np.sqrt(12), "MaxDD": np.min(eq / np.maximum.accumulate(eq) - 1),
                 "exposure": pos.mean(), "turnover": sw.sum()})
bt = pd.DataFrame(rows); save_df(bt, "combo", "full3_tier_exploratory.csv")
print("\n=== full3 集成 + 分档（探索，档位来自 v1 静态验证，测试仅报告）==="); print(bt.round(3).to_string(index=False))
