"""v2 扩展建模与评估：full3 集成 + 验证集阈值、price_macro/Huber 回归、
双口径回测、子区间、块 bootstrap 与拒绝项检查。

v1 基线管线与结果保持不变；本模块只追加 v2 challenger。
"""
from __future__ import annotations

import ast
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_SETS, RES_DIR, SWITCH_COST
from src.modeling import (
    TARGETS, clf_metrics, model_specs, reg_metrics,
)
from src.v2_features import (
    V2_FEATURE_SETS, V2_LABELS, get_price_macro_sample, ma1_walkforward_forecast,
)

warnings.filterwarnings("ignore")

THRESHOLD_GRID = np.round(np.arange(0.30, 0.701, 0.025), 3)


# ===========================================================================
# 通用
# ===========================================================================
def load_v1_outputs():
    """读取 v1 已落盘的选择结果与预测（只读）。"""
    bp = pd.read_csv(RES_DIR / "best_params.csv")
    TASKS = {"回归": "regression", "分类": "classification"}
    best_params = {(TASKS[r["任务"]], r["特征集"], r["模型"]): ast.literal_eval(r["参数"]) for _, r in bp.iterrows()}
    out = {
        "best_params": best_params,
        "pred_wf": pd.read_csv(RES_DIR / "predictions_walkforward.csv", parse_dates=["date"]),
        "pred_static": pd.read_csv(RES_DIR / "predictions_static.csv", parse_dates=["date"]),
        "wf_reg": pd.read_csv(RES_DIR / "metrics_wf_regression.csv"),
        "static_reg": pd.read_csv(RES_DIR / "metrics_static_regression.csv"),
        "val_metrics": pd.read_csv(RES_DIR / "metrics_validation.csv"),
        "wf_clf": pd.read_csv(RES_DIR / "metrics_wf_classification.csv"),
        "static_clf": pd.read_csv(RES_DIR / "metrics_static_classification.csv"),
    }
    meta = json.loads((RES_DIR / "run_metadata.json").read_text(encoding="utf-8"))
    out["best_cfg"] = meta["best_cfg"]
    return out


def _save_csv(df: pd.DataFrame, name: str):
    df.to_csv(RES_DIR / name, index=False, encoding="utf-8-sig")


def _save_json(obj, name: str):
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
        if isinstance(o, pd.Timestamp):
            return o.strftime("%Y-%m-%d")
        return o
    (RES_DIR / name).write_text(json.dumps(native(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def perf_from_returns(ret: np.ndarray):
    ret = np.asarray(ret, dtype=float)
    n = len(ret)
    eq = np.cumprod(1.0 + ret)
    years = n / 12.0
    cagr = eq[-1] ** (1.0 / years) - 1.0 if n else np.nan
    vol = np.std(ret, ddof=1) * np.sqrt(12) if n > 1 else np.nan
    sharpe = np.mean(ret) / np.std(ret, ddof=1) * np.sqrt(12) if (n > 1 and np.std(ret, ddof=1) > 0) else np.nan
    mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0)) if n else np.nan
    return {
        "月数": n, "累计收益": float(eq[-1] - 1), "年化收益(CAGR)": float(cagr),
        "年化波动": float(vol), "Sharpe": float(sharpe), "最大回撤": mdd,
        "Calmar": float(cagr / abs(mdd)) if mdd < 0 else np.nan,
        "月胜率": float(np.mean(ret > 0)),
    }


def strategy_returns(pos, r, rf=None, cost=SWITCH_COST, use_rf=False):
    pos = np.asarray(pos, dtype=float)
    r = np.asarray(r, dtype=float)
    prev = np.concatenate([[0.0], pos[:-1]])
    sw = np.abs(pos - prev)
    if use_rf and rf is not None:
        base = np.asarray(rf) + pos * (r - np.asarray(rf))
    else:
        base = pos * r
    return base - cost * sw, sw


def positions_binary(prob, thr):
    return (np.asarray(prob) >= thr).astype(float)


def positions_tier(prob, a, b, mid):
    p = np.asarray(prob)
    return np.where(p < a, 0.0, np.where(p < b, mid, 1.0))


# ===========================================================================
# A. 回归：price_macro / Huber 候选
# ===========================================================================
def regression_specs() -> dict:
    """v2 预注册回归候选（价格核心 + 稳健损失）。"""
    return {
        "price_macro_Ridge": {
            "name": "price_macro·Ridge", "feature_set": "price_macro", "model": "Ridge",
            "estimator": Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
            "grid": {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]},
        },
        "price_Huber": {
            "name": "仅价格·Huber", "feature_set": "price", "model": "Huber",
            "estimator": Pipeline([("scaler", StandardScaler()), ("model", HuberRegressor(max_iter=2000))]),
            "grid": {"model__alpha": [0.1, 1, 10, 100, 300, 1000, 3000, 10000, 30000],
                     "model__epsilon": [1.35, 1.5]},
        },
        "full_Huber": {
            "name": "全量·Huber", "feature_set": "full", "model": "Huber",
            "estimator": Pipeline([("scaler", StandardScaler()), ("model", HuberRegressor(max_iter=2000))]),
            "grid": {"model__alpha": [0.1, 1, 10, 100, 300, 1000, 3000, 10000, 30000],
                     "model__epsilon": [1.35, 1.5]},
        },
        "price_macro_Huber": {
            "name": "price_macro·Huber", "feature_set": "price_macro", "model": "Huber",
            "estimator": Pipeline([("scaler", StandardScaler()), ("model", HuberRegressor(max_iter=2000))]),
            "grid": {"model__alpha": [0.1, 1, 10, 100, 300, 1000, 3000, 10000, 30000],
                     "model__epsilon": [1.35, 1.5]},
        },
    }


def _fit_pred(data, cols, estimator, target):
    X = data[cols]
    y = data[target]
    est = clone(estimator).fit(X, y)
    return est, est.predict(X)


def _wf_predict_reg(sample, target_df, cols, estimator, target="target_log"):
    """年度扩展窗口（预测 Y 年时训练至该年首月前一月）。"""
    parts = []
    for year in sorted(target_df.index.year.unique()):
        ty = target_df[target_df.index.year == year]
        first = ty.index.min()
        fit = sample.loc[: first - pd.DateOffset(months=1)]
        est = clone(estimator).fit(fit[cols], fit[target])
        parts.append(pd.DataFrame({
            "date": ty.index, "pred": est.predict(ty[cols]),
            "target_log": ty["target_log"].to_numpy(),
            "target_simple": ty["target_simple"].to_numpy(),
            "target_dir": ty["target_dir"].to_numpy().astype(int),
        }))
    return pd.concat(parts, ignore_index=True)


def tune_v2_regression(sample_v2, train, val):
    from sklearn.model_selection import ParameterGrid

    specs = regression_specs()
    rows, best = [], {}
    for key, sp in specs.items():
        cols = V2_FEATURE_SETS[sp["feature_set"]]
        best_score, best_params_, best_metrics, best_row = np.inf, None, None, None
        tr_df = sample_v2.loc[train.index]
        va_df = sample_v2.loc[val.index]
        for params in ParameterGrid(sp["grid"]):
            est = clone(sp["estimator"]).set_params(**params).fit(tr_df[cols], tr_df["target_log"])
            pred = est.predict(va_df[cols])
            m = reg_metrics(val["target_log"], pred)
            row = {"候选": key, "名称": sp["name"], "特征集": sp["feature_set"], "模型": sp["model"],
                   "参数": str(params), "选择指标": "RMSE(越小越好)", **m}
            rows.append(row)
            if m["RMSE"] < best_score:
                best_score, best_params_, best_metrics, best_row = m["RMSE"], params, m, row
        best[key] = {"params": best_params_, "val": best_metrics, "spec": sp, "row": best_row}
    tune_df = pd.DataFrame(rows)
    _save_csv(tune_df, "v2_tuning_results.csv")
    _save_csv(pd.DataFrame([{**{"候选": k}, **{"参数": str(v["params"])}, **{f"val_{m}": v["val"][m] for m in ["RMSE", "MAE", "R2", "IC_Pearson", "IC_Spearman", "DA"]}} for k, v in best.items()]),
          "v2_best_params.csv")
    return tune_df, best


def run_v2_regression(sample, sample_v2, feat_v2, train, val, test, best, v1):
    """计算 v2 回归候选的 val / val-WF / static / WF 指标；并附 v1 基线与 MA(1) 基准。"""
    specs = regression_specs()
    out_rows = []
    pred_wf_parts, pred_st_parts = [], []
    trainval_v2 = pd.concat([sample_v2.loc[train.index], sample_v2.loc[val.index]])
    for key, sp in specs.items():
        cols = V2_FEATURE_SETS[sp["feature_set"]]
        params = best[key]["params"]
        est0 = clone(sp["estimator"]).set_params(**params)
        # val static
        est_v = clone(est0).fit(sample_v2.loc[train.index][cols], sample_v2.loc[train.index]["target_log"])
        val_pred = est_v.predict(sample_v2.loc[val.index][cols])
        vm = reg_metrics(sample_v2.loc[val.index, "target_log"], val_pred)
        # val WF
        vwf = _wf_predict_reg(sample_v2, sample_v2.loc[val.index], cols, est0)
        vmw = reg_metrics(vwf["target_log"], vwf["pred"])
        # static test
        est_st = clone(est0).fit(trainval_v2[cols], trainval_v2["target_log"])
        st_pred = est_st.predict(sample_v2.loc[test.index][cols])
        sm = reg_metrics(sample_v2.loc[test.index, "target_log"], st_pred)
        # WF test
        wf = _wf_predict_reg(sample_v2, sample_v2.loc[test.index], cols, est0)
        wm = reg_metrics(wf["target_log"], wf["pred"])
        out_rows.append({
            "候选": key, "名称": sp["name"], "来源": "v2候选", "特征集": sp["feature_set"], "模型": sp["model"],
            "参数": str(params),
            "val_RMSE": vm["RMSE"], "val_R2": vm["R2"], "val_IC_Pearson": vm["IC_Pearson"], "val_IC_Spearman": vm["IC_Spearman"], "val_DA": vm["DA"],
            "valWF_RMSE": vmw["RMSE"], "valWF_R2": vmw["R2"], "valWF_IC_Spearman": vmw["IC_Spearman"], "valWF_DA": vmw["DA"],
            "static_test_RMSE": sm["RMSE"], "static_test_R2": sm["R2"], "static_test_IC_Spearman": sm["IC_Spearman"],
            "wf_test_RMSE": wm["RMSE"], "wf_test_R2": wm["R2"], "wf_test_IC_Pearson": wm["IC_Pearson"],
            "wf_test_IC_Spearman": wm["IC_Spearman"], "wf_test_DA": wm["DA"],
        })
        pred_wf_parts.append(wf.assign(候选=key))
        pred_st_parts.append(pd.DataFrame({"date": test.index, "pred": st_pred, "候选": key}))

    # v1 baselines
    def v1_row(task_label, fs, model, name, key):
        valr = v1["val_metrics"][(v1["val_metrics"]["任务"] == "回归") & (v1["val_metrics"]["特征集"] == fs) & (v1["val_metrics"]["模型"] == model)].iloc[0]
        str_ = v1["static_reg"][(v1["static_reg"]["特征集"] == fs) & (v1["static_reg"]["模型"] == model)].iloc[0]
        wfr = v1["wf_reg"][(v1["wf_reg"]["特征集"] == fs) & (v1["wf_reg"]["模型"] == model)].iloc[0]
        return {
            "候选": key, "名称": name, "来源": "v1基线", "特征集": fs, "模型": model,
            "参数": str(v1["best_params"].get(("regression", fs, model), "—")),
            "val_RMSE": valr.get("RMSE", np.nan), "val_R2": valr.get("R2", np.nan),
            "val_IC_Pearson": valr.get("IC_Pearson", np.nan), "val_IC_Spearman": valr.get("IC_Spearman", np.nan),
            "val_DA": valr.get("DA", np.nan),
            "valWF_RMSE": np.nan, "valWF_R2": np.nan, "valWF_IC_Spearman": np.nan, "valWF_DA": np.nan,
            "static_test_RMSE": str_["RMSE"], "static_test_R2": str_["R2"], "static_test_IC_Spearman": str_["IC_Spearman"],
            "wf_test_RMSE": wfr["RMSE"], "wf_test_R2": wfr["R2"], "wf_test_IC_Pearson": wfr["IC_Pearson"],
            "wf_test_IC_Spearman": wfr["IC_Spearman"], "wf_test_DA": wfr["DA"],
        }

    out_rows.append(v1_row("回归", "price", "Ridge", "v1·仅价格·Ridge（v1 WF 最优）", "v1_price_Ridge"))
    out_rows.append(v1_row("回归", "full", "Ridge", "v1·全量·Ridge", "v1_full_Ridge"))
    out_rows.append(v1_row("回归", "price", "HistGBDT", "v1·仅价格·HistGBDT（v1 val 最优）", "v1_price_HistGBDT"))

    # MA(1) 基准
    logret = np.log(feat_v2["SP500"] / feat_v2["SP500"].shift(1))
    ma = ma1_walkforward_forecast(logret)
    ma_rows = []
    for nm, ix in [("val", val.index), ("test", test.index)]:
        m = reg_metrics(sample.loc[ix, "target_log"], ma.loc[ix, "ma1_forecast"])
        ma_rows.append((nm, m))
    mv, mt = ma_rows[0][1], ma_rows[1][1]
    out_rows.append({
        "候选": "MA1_benchmark", "名称": "MA(1) 月均价基准（无拟合）", "来源": "理论基准",
        "特征集": "—", "模型": "MA(1)", "参数": "θ 逐年重估≈0.31",
        "val_RMSE": mv["RMSE"], "val_R2": mv["R2"], "val_IC_Pearson": mv["IC_Pearson"], "val_IC_Spearman": mv["IC_Spearman"], "val_DA": mv["DA"],
        "valWF_RMSE": mv["RMSE"], "valWF_R2": mv["R2"], "valWF_IC_Spearman": mv["IC_Spearman"], "valWF_DA": mv["DA"],
        "static_test_RMSE": mt["RMSE"], "static_test_R2": mt["R2"], "static_test_IC_Spearman": mt["IC_Spearman"],
        "wf_test_RMSE": mt["RMSE"], "wf_test_R2": mt["R2"], "wf_test_IC_Pearson": mt["IC_Pearson"],
        "wf_test_IC_Spearman": mt["IC_Spearman"], "wf_test_DA": mt["DA"],
    })

    reg_tab = pd.DataFrame(out_rows)
    _save_csv(reg_tab, "v2_regression_metrics.csv")
    pw = pd.concat(pred_wf_parts, ignore_index=True)
    _save_csv(pw, "v2_regression_predictions_wf.csv")
    _save_csv(pd.concat(pred_st_parts, ignore_index=True), "v2_regression_predictions_static.csv")

    # v2 回归推荐候选：v2 候选池内按验证 RMSE 最小
    v2_only = reg_tab[reg_tab["来源"] == "v2候选"]
    primary = v2_only.sort_values("val_RMSE").iloc[0]
    # price_macro Ridge 标准化系数（训练集）
    sp = regression_specs()["price_macro_Ridge"]
    cols = V2_FEATURE_SETS["price_macro"]
    est_coef = clone(sp["estimator"]).set_params(**best["price_macro_Ridge"]["params"]).fit(train[cols] if "price_macro" in train.columns else sample_v2.loc[train.index][cols], sample_v2.loc[train.index]["target_log"])
    coefs = pd.DataFrame({"特征": cols, "系数": est_coef.named_steps["model"].coef_})
    coefs["中文名"] = coefs["特征"].map({**{c: c for c in FEATURE_SETS["price"]}, **V2_LABELS})
    _save_csv(coefs.sort_values("系数", key=np.abs, ascending=False), "v2_price_macro_coefficients.csv")

    return {"metrics": reg_tab, "pred_wf": pw, "primary": primary.to_dict(), "ma": ma}


# ===========================================================================
# B. 分类：full3 集成 + 验证集阈值
# ===========================================================================
def _val_wf_probs(sample, val, model_name, params, cols):
    parts = []
    for year in sorted(val.index.year.unique()):
        vy = val[val.index.year == year]
        first = vy.index.min()
        fit = sample.loc[: first - pd.DateOffset(months=1)]
        est = clone(model_specs("classification")[model_name][0]).set_params(**params).fit(fit[cols], fit["target_dir"])
        parts.append(pd.Series(est.predict_proba(vy[cols])[:, 1], index=vy.index))
    return pd.concat(parts)


def build_full3_ensemble(sample, train, val, test, v1):
    """全量特征 Logistic/RF/HistGBDT 等权平均（val static / val-WF / static test / WF test）。"""
    cols = FEATURE_SETS["full"]
    models = ["Logistic", "RandomForest", "HistGBDT"]
    vp_static, vp_valwf = {}, {}
    for m in models:
        params = v1["best_params"][("classification", "full", m)]
        est = clone(model_specs("classification")[m][0]).set_params(**params).fit(train[cols], train["target_dir"])
        vp_static[m] = pd.Series(est.predict_proba(val[cols])[:, 1], index=val.index)
        vp_valwf[m] = _val_wf_probs(sample, val, m, params, cols)
    val_static = pd.concat(vp_static.values(), axis=1).mean(axis=1)
    val_wf = pd.concat(vp_valwf.values(), axis=1).mean(axis=1)

    # 测试集：静态取 v1 predictions_static，WF 取 v1 predictions_walkforward
    ps = v1["pred_static"]; pw = v1["pred_wf"]
    st_piv = ps[(ps.task == "classification") & (ps.feature_set == "full")].pivot_table(index="date", columns="model", values="pred")
    wf_piv = pw[(pw.task == "classification") & (pw.feature_set == "full")].pivot_table(index="date", columns="model", values="pred")
    test_static = st_piv[models].mean(axis=1).sort_index()
    test_wf = wf_piv[models].mean(axis=1).sort_index()
    actual = pw[pw.task == "classification"].drop_duplicates("date").set_index("date").reindex(test_wf.index)
    return {
        "val_static": val_static, "val_wf": val_wf,
        "test_static": test_static, "test_wf": test_wf,
        "actual_test": actual, "models": models,
    }


def _threshold_val_table(prob, y, name):
    rows = []
    for t in THRESHOLD_GRID:
        pred = (np.asarray(prob) >= t).astype(int)
        rows.append({
            "protocol": name, "threshold": float(t),
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "pred_up_rate": float(pred.mean()),
        })
    return pd.DataFrame(rows)


def select_threshold(table, criterion="balanced_accuracy"):
    col = {"balanced_acc": "balanced_accuracy", "accuracy": "accuracy", "bacc": "balanced_accuracy"}.get(criterion, criterion)
    r = table.loc[table[col].idxmax()]
    return float(r["threshold"])


def threshold_eval_table(ens, v2_test_actual):
    """验证集阈值曲线 + 测试期阈值敏感性（含 0.45/0.475/0.5/0.525 与验证选择结果）。"""
    vt_s = _threshold_val_table(ens["val_static"], ens["val_target"], "static_val")
    vt_w = _threshold_val_table(ens["val_wf"], ens["val_target"], "val_wf")
    vt = pd.concat([vt_s, vt_w], ignore_index=True)
    _save_csv(vt, "v2_ensemble_threshold_validation.csv")
    choices = {
        "static_val_bacc": select_threshold(vt_s, "balanced_accuracy"),
        "static_val_acc": select_threshold(vt_s, "accuracy"),
        "val_wf_bacc": select_threshold(vt_w, "balanced_accuracy"),
        "val_wf_acc": select_threshold(vt_w, "accuracy"),
    }
    # 测试敏感性
    actual = v2_test_actual
    rows = []
    thresholds = sorted(set([0.45, 0.475, 0.5, 0.525] + list(choices.values())))
    for t in thresholds:
        tp = ens["test_wf"]
        cm = clf_metrics(actual["target_dir"], tp, threshold=t)
        ret, sw = strategy_returns(positions_binary(tp, t), actual["target_simple"], cost=SWITCH_COST)
        pm = perf_from_returns(ret)
        rows.append({"threshold": float(t), "Accuracy": cm["Accuracy"], "BalancedAccuracy": cm["BalancedAccuracy"],
                     "AUC": cm["AUC"], "PredUpRate": cm["PredUpRate"],
                     "CAGR": pm["年化收益(CAGR)"], "Sharpe": pm["Sharpe"], "MaxDD": pm["最大回撤"],
                     "exposure": float(np.mean(positions_binary(tp, t))), "switches": float(sw.sum())})
    tt = pd.DataFrame(rows)
    tt["selected_by"] = tt["threshold"].map({v: k for k, v in choices.items()}).fillna("")
    _save_csv(tt, "v2_ensemble_threshold_test.csv")
    return choices, vt, tt


# ===========================================================================
# C. 回测：双口径、成本、子区间、bootstrap、tier 拒绝项
# ===========================================================================
def _block_bootstrap_diff(x, y, block=12, B=2000, seed=42):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))

    def sh(r):
        return np.mean(r) / np.std(r, ddof=1) * np.sqrt(12)

    def cagr(r):
        return np.prod(1 + r) ** (12 / len(r)) - 1

    ds, dc = [], []
    for _ in range(B):
        starts = rng.integers(0, n - block + 1, nb)
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        ds.append(sh(x[idx]) - sh(y[idx]))
        dc.append(cagr(x[idx]) - cagr(y[idx]))
    ds = np.array(ds); dc = np.array(dc)
    return {
        "dSharpe": float(ds.mean()),
        "CI_S_low": float(np.quantile(ds, 0.025)), "CI_S_high": float(np.quantile(ds, 0.975)),
        "p_S": float(2 * min((ds <= 0).mean(), (ds >= 0).mean())),
        "dCAGR": float(dc.mean()),
        "CI_C_low": float(np.quantile(dc, 0.025)), "CI_C_high": float(np.quantile(dc, 0.975)),
        "p_C": float(2 * min((dc <= 0).mean(), (dc >= 0).mean())),
    }


def run_v2_backtest(sample, feat_v2, ens, choices, v1, train, val, test):
    actual = ens["actual_test"].copy()
    dates = actual.index
    tp = ens["test_wf"].reindex(dates)
    # v1 selected Logistic
    selected = v1["pred_wf"]
    cfg = v1["best_cfg"]["classification"]
    v1_sub = selected[(selected.task == "classification") & (selected.feature_set == cfg["feature_set"]) & (selected.model == cfg["model"])].sort_values("date").set_index("date").reindex(dates)
    v1_prob = v1_sub["pred"]
    v1_pred05 = (v1_prob >= 0.5).astype(int)
    # target returns
    P = feat_v2["SP500"].astype(float)
    div = feat_v2["Dividend"].astype(float)
    r_total = ((P.shift(-1) + div / 12.0) / P - 1.0).reindex(dates)
    r_price = actual["target_simple"].astype(float)
    rf = (feat_v2["Long Interest Rate"].astype(float) / 1200.0).reindex(dates)
    assert r_total.notna().all(), "total return missing"

    # --- 阈值选择 ---
    ens["val_target"] = sample.loc[ens["val_static"].index, "target_dir"].astype(int).to_numpy()
    # run threshold eval (needs val_target set)
    choices2, vt, tt = threshold_eval_table(ens, actual)
    primary_thr = choices2["static_val_bacc"]
    valwf_thr = choices2["val_wf_bacc"]
    valacc_thr = choices2["val_wf_acc"]

    # --- 回测汇总（price/cash0, 10bp）---
    strategies = {
        "买入持有": {"pos": np.ones(len(dates)), "prob": None, "note": "SP500 价格收益，无成本"},
        "v1 基线：全量·Logistic@0.5": {"pos": v1_pred05.to_numpy(dtype=float), "prob": v1_prob.to_numpy(), "note": "v1 选中配置，0.5 阈值"},
        "v1 仅改阈值@0.475": {"pos": positions_binary(v1_prob.to_numpy(), 0.475), "prob": v1_prob.to_numpy(), "note": "v1 模型，验证 BalancedAcc 阈值 0.475"},
        f"v2 主策略：full3@{primary_thr:.3f}": {"pos": positions_binary(tp.to_numpy(), primary_thr), "prob": tp.to_numpy(), "note": "full3 集成，静态验证 BalancedAcc 阈值"},
        "v2 稳健下限：full3@0.5": {"pos": positions_binary(tp.to_numpy(), 0.5), "prob": tp.to_numpy(), "note": "full3 集成，固定 0.5 阈值"},
        f"v2 阈值敏感性：full3@{valwf_thr:.3f}": {"pos": positions_binary(tp.to_numpy(), valwf_thr), "prob": tp.to_numpy(), "note": "full3 集成，val-WF BalancedAcc 阈值"},
    }
    rows = []
    for name, sd in strategies.items():
        pos = sd["pos"]
        if name == "买入持有":
            ret = r_price.to_numpy(); sw = np.zeros_like(ret)
            pm = perf_from_returns(ret)
        else:
            ret, sw = strategy_returns(pos, r_price.to_numpy(), cost=SWITCH_COST)
            pm = perf_from_returns(ret)
            cm = clf_metrics(actual["target_dir"], sd["prob"], threshold=float(primary_thr if "主策略" in name else (valwf_thr if "敏感性" in name else (0.5 if ("0.5" in name) else 0.475))))
            pm.update({k: cm[k] for k in ["Accuracy", "BalancedAccuracy", "AUC", "PredUpRate"]})
        pm.update({"策略": name, "说明": sd["note"], "持仓比例": float(np.mean(pos)),
                   "换仓次数": int(np.sum(sw > 1e-9)), "累计成本": float(SWITCH_COST * np.sum(sw))})
        rows.append(pm)
    bt = pd.DataFrame(rows)
    _save_csv(bt, "v2_backtest_summary.csv")

    # --- 双口径 ---
    conv_rows = []
    for name in ["买入持有", "v1 基线：全量·Logistic@0.5", f"v2 主策略：full3@{primary_thr:.3f}", "v2 稳健下限：full3@0.5"]:
        pos = strategies[name]["pos"]
        for basis, r in [("price", r_price), ("total", r_total)]:
            for cash in ["0", "rf"]:
                if name == "买入持有" and cash == "rf":
                    continue
                if name == "买入持有":
                    pm = perf_from_returns(r.to_numpy())
                else:
                    ret, _ = strategy_returns(pos, r.to_numpy(), rf=rf.to_numpy(), cost=SWITCH_COST, use_rf=(cash == "rf"))
                    pm = perf_from_returns(ret)
                conv_rows.append({"策略": name, "收益口径": basis, "现金口径": cash, **{k: pm[k] for k in ["年化收益(CAGR)", "年化波动", "Sharpe", "最大回撤", "Calmar"]}})
    conv = pd.DataFrame(conv_rows)
    _save_csv(conv, "v2_backtest_conventions.csv")

    # --- 成本敏感性 ---
    cost_rows = []
    for c in [0.0, 0.0005, 0.001, 0.002, 0.005]:
        for name, pos in [("v1 基线：全量·Logistic@0.5", strategies["v1 基线：全量·Logistic@0.5"]["pos"]),
                          (f"v2 主策略：full3@{primary_thr:.3f}", strategies[f"v2 主策略：full3@{primary_thr:.3f}"]["pos"]),
                          ("v2 稳健下限：full3@0.5", strategies["v2 稳健下限：full3@0.5"]["pos"])]:
            ret, _ = strategy_returns(pos, r_price.to_numpy(), cost=c)
            pm = perf_from_returns(ret)
            cost_rows.append({"策略": name, "成本(bp)": c * 1e4, "CAGR": pm["年化收益(CAGR)"], "Sharpe": pm["Sharpe"], "MaxDD": pm["最大回撤"], "累计收益": pm["累计收益"]})
    cs = pd.DataFrame(cost_rows)
    _save_csv(cs, "v2_cost_sensitivity.csv")

    # --- 子区间 ---
    idx = pd.DatetimeIndex(dates)
    masks = [("2002–2012", (idx >= "2002-02-01") & (idx <= "2012-12-31")),
             ("2013–2023", (idx >= "2013-01-01") & (idx <= "2023-06-30")),
             ("全期", np.ones(len(idx), dtype=bool))]
    sub_rows = []
    for pname, m in masks:
        for name in ["买入持有", "v1 基线：全量·Logistic@0.5", f"v2 主策略：full3@{primary_thr:.3f}", "v2 稳健下限：full3@0.5"]:
            pos = strategies[name]["pos"]
            if name == "买入持有":
                pm = perf_from_returns(r_price.to_numpy()[m])
            else:
                ret, _ = strategy_returns(pos[m], r_price.to_numpy()[m], cost=SWITCH_COST)
                pm = perf_from_returns(ret)
            sub_rows.append({"区间": pname, "策略": name, **{k: pm[k] for k in ["年化收益(CAGR)", "年化波动", "Sharpe", "最大回撤", "Calmar"]}})
    sub = pd.DataFrame(sub_rows)
    _save_csv(sub, "v2_subperiods.csv")

    # --- bootstrap ---
    ret_v1, _ = strategy_returns(strategies["v1 基线：全量·Logistic@0.5"]["pos"], r_price.to_numpy(), cost=SWITCH_COST)
    ret_v2, _ = strategy_returns(strategies[f"v2 主策略：full3@{primary_thr:.3f}"]["pos"], r_price.to_numpy(), cost=SWITCH_COST)
    ret_v2f, _ = strategy_returns(strategies["v2 稳健下限：full3@0.5"]["pos"], r_price.to_numpy(), cost=SWITCH_COST)
    bs_rows = []
    for nm, x, y in [
        ("v2 主策略 − v1 基线", ret_v2, ret_v1),
        ("v2 主策略 − 买入持有", ret_v2, r_price.to_numpy()),
        ("v2 稳健下限@0.5 − v1 基线", ret_v2f, ret_v1),
    ]:
        bs_rows.append({"对比": nm, **_block_bootstrap_diff(x, y)})
    bs = pd.DataFrame(bs_rows)
    _save_csv(bs, "v2_bootstrap.csv")

    # --- tier 拒绝项检查（full3 概率上重选；valS 与 valW 两种口径） ---
    val_actual = sample.loc[ens["val_static"].index, ["target_simple"]]
    tier_rows = []
    for a in [0.40, 0.425, 0.45, 0.475, 0.50]:
        for b in [0.55, 0.575, 0.60, 0.625, 0.65]:
            if b - a < 0.05:
                continue
            for mid in [0.5, 0.75]:
                def _sh(prob, dates_v, r_v):
                    pos = positions_tier(prob, a, b, mid)
                    ret, _ = strategy_returns(pos, r_v, cost=SWITCH_COST)
                    return perf_from_returns(ret)["Sharpe"]
                vs = _sh(ens["val_static"].to_numpy(), None, val_actual["target_simple"].to_numpy())
                vw = _sh(ens["val_wf"].to_numpy(), None, val_actual["target_simple"].to_numpy())
                pos_t = positions_tier(tp.to_numpy(), a, b, mid)
                ret_t, sw_t = strategy_returns(pos_t, r_price.to_numpy(), cost=SWITCH_COST)
                pm_t = perf_from_returns(ret_t)
                tier_rows.append({"a": a, "b": b, "mid": mid, "valS_Sharpe": vs, "valW_Sharpe": vw,
                                  "test_Sharpe": pm_t["Sharpe"], "test_CAGR": pm_t["年化收益(CAGR)"],
                                  "test_MaxDD": pm_t["最大回撤"], "test_exposure": float(np.mean(pos_t)), "test_turnover": float(sw_t.sum())})
    tier = pd.DataFrame(tier_rows)
    for col, tag in [("valS_Sharpe", "valS_selected"), ("valW_Sharpe", "valW_selected")]:
        i = tier[col].idxmax(); tier.loc[i, tag] = True
    _save_csv(tier, "v2_tier_check.csv")

    return {
        "thresholds": choices2, "threshold_val": vt, "threshold_test": tt,
        "summary": bt, "conventions": conv, "cost": cs, "subperiods": sub,
        "bootstrap": bs, "tier": tier, "primary_threshold": primary_thr,
        "strategies": strategies, "ret_v1": ret_v1, "ret_v2": ret_v2,
        "r_price": r_price, "r_total": r_total, "rf": rf, "dates": dates,
    }
