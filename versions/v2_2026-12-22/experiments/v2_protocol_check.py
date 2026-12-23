"""v2 协议确认：full3 val-WF 阈值、tier 重选、双口径、bootstrap、子区间。"""
import sys, ast, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from common import load_base, eval_classification, bt_from_pred_series, make_pred_frame, best_threshold_by, fit_predict_val, save_df
from src.config import FEATURE_SETS, SWITCH_COST
from src.modeling import model_specs, clf_metrics
from src.backtest import build_strategy, strategy_summary, buy_hold_summary

d = load_base(); train, val, test, pw, feat = d["train"], d["val"], d["test"], d["pw"], d["feat"]
bp = pd.read_csv("outputs/results/best_params.csv"); TASKS = {"回归": "regression", "分类": "classification"}
best_params = {(TASKS[r["任务"]], r["特征集"], r["模型"]): ast.literal_eval(r["参数"]) for _, r in bp.iterrows()}
models = ["Logistic", "RandomForest", "HistGBDT"]

def wf_val_probs(model_name):
    """验证期 (1980-10–2002-01) 年度 walk-forward 概率，训练截止首个验证月前一月。"""
    parts = []
    for year in sorted(val.index.year.unique()):
        vy = val[val.index.year == year]; first = vy.index.min()
        fit = d["sample"].loc[: first - pd.DateOffset(months=1)]
        est = clone(model_specs("classification")[model_name][0]).set_params(**best_params[("classification", "full", model_name)]).fit(fit[FEATURE_SETS["full"]], fit["target_dir"])
        parts.append(pd.Series(est.predict_proba(vy[FEATURE_SETS["full"]])[:, 1], index=vy.index))
    return pd.concat(parts)

vp_static = {}
vp_valwf = {}
for m in models:
    est, vp = fit_predict_val(train, val, FEATURE_SETS["full"], "classification", clone(model_specs("classification")[m][0]).set_params(**best_params[("classification", "full", m)]))
    vp_static[m] = pd.Series(vp, index=val.index)
    vp_valwf[m] = wf_val_probs(m)
vp_s = pd.concat(vp_static.values(), axis=1).mean(axis=1)
vp_w = pd.concat(vp_valwf.values(), axis=1).mean(axis=1)
tps = {}
for m in models:
    sub = pw[(pw.task == "classification") & (pw.feature_set == "full") & (pw.model == m)].sort_values("date")
    tps[m] = pd.Series(sub["pred"].to_numpy(), index=sub["date"])
tp = pd.concat(tps.values(), axis=1).mean(axis=1).sort_index()
act = pw[pw.task == "classification"].drop_duplicates("date").set_index("date").reindex(tp.index)

print("=== 阈值选择：static val vs val-WF vs test 曲线 ===")
rows = []
for t in np.round(np.arange(0.35, 0.601, 0.025), 3):
    rows.append({"thr": t,
                 "valS_acc": accuracy_score(val["target_dir"], vp_s >= t), "valS_bacc": balanced_accuracy_score(val["target_dir"], vp_s >= t),
                 "valW_acc": accuracy_score(val["target_dir"], vp_w >= t), "valW_bacc": balanced_accuracy_score(val["target_dir"], vp_w >= t),
                 "test_acc": accuracy_score(act["target_dir"], tp >= t), "test_bacc": balanced_accuracy_score(act["target_dir"], tp >= t),
                 "test_up": (tp >= t).mean()})
th = pd.DataFrame(rows); save_df(th, "core", "v2_threshold_static_val_vs_valwf.csv")
print(th.round(3).to_string(index=False))
for name, p in [("static_val", vp_s), ("val_wf", vp_w)]:
    tb, _ = best_threshold_by(val["target_dir"], p, "balanced_acc"); ta, _ = best_threshold_by(val["target_dir"], p, "accuracy")
    print(name, "bacc thr", tb, "| acc thr", ta)

# tier 网格在 full3 概率上的验证选择（分别用 valS 与 valW）
val_actual = val[["target_log", "target_simple", "target_dir"]]
def bt_with_prob(prob, a, b, mid, cost=SWITCH_COST):
    p = np.asarray(prob); pos = np.where(p < a, 0.0, np.where(p < b, mid, 1.0))
    prev = np.concatenate([[0.0], pos[:-1]]); sw = np.abs(pos - prev)
    ret = pos * val_actual["target_simple"].to_numpy() - cost * sw
    eq = np.cumprod(1 + ret); n = len(ret)
    return {"Sharpe": np.mean(ret) / np.std(ret, ddof=1) * np.sqrt(12), "CAGR": eq[-1] ** (12 / n) - 1, "MDD": np.min(eq / np.maximum.accumulate(eq) - 1), "exposure": pos.mean(), "turnover": sw.sum()}

def bt_test_with_prob(prob, a, b, mid, cost=SWITCH_COST):
    p = np.asarray(prob); pos = np.where(p < a, 0.0, np.where(p < b, mid, 1.0))
    prev = np.concatenate([[0.0], pos[:-1]]); sw = np.abs(pos - prev)
    ret = pos * act["target_simple"].to_numpy() - cost * sw
    eq = np.cumprod(1 + ret); n = len(ret)
    return {"Sharpe": np.mean(ret) / np.std(ret, ddof=1) * np.sqrt(12), "CAGR": eq[-1] ** (12 / n) - 1, "MDD": np.min(eq / np.maximum.accumulate(eq) - 1), "exposure": pos.mean(), "turnover": sw.sum()}

trows = []
for a in [0.40, 0.425, 0.45, 0.475, 0.50]:
    for b in [0.55, 0.575, 0.60, 0.625, 0.65]:
        if b - a < 0.05: continue
        for mid in [0.5, 0.75]:
            vs = bt_with_prob(vp_s, a, b, mid); vw = bt_with_prob(vp_w, a, b, mid); ts = bt_test_with_prob(tp, a, b, mid)
            trows.append({"a": a, "b": b, "mid": mid,
                          "valS_Sharpe": vs["Sharpe"], "valW_Sharpe": vw["Sharpe"], "valS_CAGR": vs["CAGR"], "valW_CAGR": vw["CAGR"],
                          "test_Sharpe": ts["Sharpe"], "test_CAGR": ts["CAGR"], "test_MDD": ts["MDD"], "test_exp": ts["exposure"], "test_TO": ts["turnover"]})
tier = pd.DataFrame(trows); save_df(tier, "core", "v2_full3_tier_grid_val_test.csv")
for col in ["valS_Sharpe", "valW_Sharpe"]:
    r = tier.sort_values(col, ascending=False).iloc[0]
    print(f"tier selected by {col}:", r[["a", "b", "mid", "valS_Sharpe", "valW_Sharpe", "test_Sharpe", "test_CAGR", "test_MDD", "test_exp", "test_TO"]].round(3).to_dict())
print("tier family mean test Sharpe:", tier["test_Sharpe"].mean().round(3), "| binary@0.45 test Sharpe:", bt_test_with_prob(tp, 0.45, 0.45, 1.0, 0.0)["Sharpe"].round(3))
# binary thresholds for valS/valW selected bacc
for nm, p in [("valS", vp_s), ("valW", vp_w)]:
    tb, _ = best_threshold_by(val["target_dir"], p, "balanced_acc")
    print(nm, "bacc thr", tb, "test:", bt_test_with_prob(tp, tb, tb, 1.0))
# 0.45 binary exact test summary via build_strategy
sub = pw[(pw.task == "classification") & (pw.feature_set == "full") & (pw.model == "Logistic")].sort_values("date")
a = act
pf = make_pred_frame(tp.index, tp.to_numpy(), a, "classification", 0.45)
print("full3@0.45 summary:", {k: round(v, 3) for k, v in bt_from_pred_series(pf, threshold=0.45).items() if k in ["年化收益(CAGR)", "Sharpe", "最大回撤", "持仓比例", "换仓次数"]})

# 双口径：价格/总收益 × 现金0/长利率计息（full3@0.45, tier valW-best, v1@0.5）
div = feat.loc[act.index, "Dividend"] if "Dividend" in feat.columns else None
# feat built from cleaned raw keeps raw columns? build_features starts from cleaned copy -> yes has Dividend, Long Interest Rate, SP500
P = feat["SP500"]
r_total = (P.shift(-1) + feat["Dividend"] / 12.0) / P - 1.0
r_total = r_total.loc[act.index].to_numpy()
rf = (feat.loc[act.index, "Long Interest Rate"] / 1200.0).to_numpy()
r_price = act["target_simple"].to_numpy()
def strat_multi(pos, r, rf, cost=SWITCH_COST, cash_rf=False):
    prev = np.concatenate([[0.0], pos[:-1]]); sw = np.abs(pos - prev)
    base = rf + pos * (r - rf) if cash_rf else pos * r
    ret = base - cost * sw
    eq = np.cumprod(1 + ret); n = len(ret)
    return {"Sharpe": np.mean(ret) / np.std(ret, ddof=1) * np.sqrt(12), "CAGR": eq[-1] ** (12 / n) - 1, "MDD": np.min(eq / np.maximum.accumulate(eq) - 1)}
def pos_binary(prob, t): return (np.asarray(prob) >= t).astype(float)
def pos_tier(prob, a, b, mid): p = np.asarray(prob); return np.where(p < a, 0.0, np.where(p < b, mid, 1.0))
# choose valW-best tier rule
rbest = tier.sort_values("valW_Sharpe", ascending=False).iloc[0]; a_, b_, mid_ = rbest["a"], rbest["b"], rbest["mid"]
configs = {
    "B&H": np.ones(len(act)),
    "v1_selected@0.5": pos_binary(sub["pred"].to_numpy(), 0.5),
    "full3@0.45": pos_binary(tp.to_numpy(), 0.45),
    f"full3_tier({a_}/{b_}/{mid_})": pos_tier(tp.to_numpy(), a_, b_, mid_),
}
conv_rows = []
for name, pos in configs.items():
    for basis, r in [("price", r_price), ("total", r_total)]:
        for cash_rf in [False, True]:
            if name == "B&H":
                m = {"Sharpe": np.mean(r) / np.std(r, ddof=1) * np.sqrt(12), "CAGR": np.prod(1 + r) ** (12 / len(r)) - 1, "MDD": np.min(np.cumprod(1 + r) / np.maximum.accumulate(np.cumprod(1 + r)) - 1)}
                if cash_rf: continue
            else:
                m = strat_multi(pos, r, rf, SWITCH_COST, cash_rf)
            conv_rows.append({"strategy": name, "basis": basis, "cash": "rf" if cash_rf else "0", **m})
conv = pd.DataFrame(conv_rows); save_df(conv, "core", "v2_conventions_full3.csv")
print("\n=== 双口径（10bp）==="); print(conv.round(3).to_string(index=False))

# 子区间 + bootstrap (price/cash0, 10bp)
dts = tp.index
r_v1 = build_strategy(pd.DataFrame({"date": dts, "pred": sub["pred"].to_numpy(), "pred_class": (sub["pred"].to_numpy() >= 0.5).astype(int),
                                    "target_simple": r_price, "target_log": act["target_log"].to_numpy(), "target_dir": act["target_dir"].to_numpy()}), SWITCH_COST)["strategy_ret"].to_numpy()
r_f3 = build_strategy(make_pred_frame(dts, tp.to_numpy(), act, "classification", 0.45), SWITCH_COST)["strategy_ret"].to_numpy()
r_tier = strat_multi(pos_tier(tp.to_numpy(), a_, b_, mid_), r_price, rf, SWITCH_COST, False)  # only metrics; for bootstrap need returns
# compute returns for tier
pos = pos_tier(tp.to_numpy(), a_, b_, mid_); prev = np.concatenate([[0.0], pos[:-1]]); sw = np.abs(pos - prev)
r_tier = pos * r_price - SWITCH_COST * sw
def bboot(x, y, block=12, B=2000, seed=42):
    rng = np.random.default_rng(seed); x = np.asarray(x); y = np.asarray(y); n = len(x); nb = int(np.ceil(n / block))
    sh = lambda r: np.mean(r) / np.std(r, ddof=1) * np.sqrt(12)
    ds, dc = [], []
    def cagr(r): return np.prod(1 + r) ** (12 / len(r)) - 1
    for _ in range(B):
        starts = rng.integers(0, n - block + 1, nb); idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        ds.append(sh(x[idx]) - sh(y[idx])); dc.append(cagr(x[idx]) - cagr(y[idx]))
    ds = np.array(ds); dc = np.array(dc)
    return {"dSharpe": float(np.mean(ds)), "CI_S": [float(np.quantile(ds, .025)), float(np.quantile(ds, .975))], "p_S": float(2 * min((ds <= 0).mean(), (ds >= 0).mean())),
            "dCAGR": float(np.mean(dc)), "CI_C": [float(np.quantile(dc, .025)), float(np.quantile(dc, .975))]}
bs = []
for nm, x, y in [("full3@0.45 - v1@0.5", r_f3, r_v1), ("full3@0.45 - B&H", r_f3, r_price), (f"tier - v1@0.5", r_tier, r_v1)]:
    bs.append({"pair": nm, **bboot(x, y)})
bsdf = pd.DataFrame(bs); save_df(bsdf, "core", "v2_bootstrap_full3.csv")
print("\n=== bootstrap ==="); print(bsdf.round(3).to_string(index=False))
# subperiods
def sm(x, mask): r = x[mask]; return {"Sharpe": np.mean(r)/np.std(r,ddof=1)*np.sqrt(12), "CAGR": np.prod(1+r)**(12/len(r))-1, "MDD": np.min(np.cumprod(1+r)/np.maximum.accumulate(np.cumprod(1+r))-1)}
idx = pd.DatetimeIndex(dts)
subrows = []
for pname, m in [("P1_2002-2012", (idx >= "2002-02-01") & (idx <= "2012-12-31")), ("P2_2013-2023", (idx >= "2013-01-01") & (idx <= "2023-06-30")), ("full", np.ones(len(idx), dtype=bool))]:
    for nm, r in [("B&H", r_price), ("v1@0.5", r_v1), ("full3@0.45", r_f3), ("tier", r_tier)]:
        subrows.append({"period": pname, "strategy": nm, **sm(r, m)})
sp = pd.DataFrame(subrows); save_df(sp, "core", "v2_subperiods_full3.csv"); print("\n=== subperiods ==="); print(sp.round(3).to_string(index=False))
