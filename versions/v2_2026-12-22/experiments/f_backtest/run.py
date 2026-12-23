"""Track f_backtest：回测策略规则、子区间稳健性与数据口径变体。

运行（项目根目录）：
    python experiments/f_backtest/run.py

严格防泄露约定
--------------
* 规则/参数只在验证集上选择，提供两种验证口径：
    - val_WF   : 1980-10–2002-01 年度扩展重训（与测试期 walk-forward 部署方式一致，主口径）
    - val_ST   : 训练集拟合一次后预测验证集（v1 项目惯例，敏感性口径）
  测试集 2002-02–2023-06 只用于报告最终效果；测试列仅用于事后诊断，
  任何按测试集排序挑规则的做法都不可直接采纳。
* 所有特征/过滤变量只用截至 t 的信息；扩展统计量（vol 的扩展中位数/分位数）只回溯历史。
* 仅写入 experiments/f_backtest/ 下文件；不修改 src/、outputs/、versions/ 与原始 CSV。

实验内容
--------
B1 概率比例/分档仓位（v1 全量·Logistic 的 WF 概率 p）
B2 趋势/波动率叠加与波动率目标（匹配暴露诊断）
B3 子区间稳健性（2002-02–2012-12 vs 2013-01–2023-06，另含切分敏感性）与成本敏感性 0–50bp
B4 数据口径变体：a) 总收益近似；b) 超额收益目标/现金计息；c) 简单 vs 对数收益；
   d) 价格扩展段 2023-07–2026-07（37 月，price-only）；e) 3 个月期限（重叠样本观察）
B5 12 个月块 bootstrap（2000 次）估计 Sharpe/CAGR 差的 95% 区间
"""
from __future__ import annotations

import sys
import time
import json
import ast
import platform
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
sys.path.insert(0, ".")
sys.path.insert(0, "experiments")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone

from common import (
    load_base, save_df, save_json, wf_predict, fit_predict_val,
    eval_classification, eval_regression, bt_from_pred_series, bt_from_positions,
)
from src.config import (
    FEATURE_SETS, FEATURE_GROUPS, SEED, SWITCH_COST, RES_DIR, COST_GRID, ROOT,
)
from src.modeling import model_specs
from src.data import get_price_frame

TRACK = "f_backtest"
COSTS = [0.0, 0.0005, 0.001, 0.002, 0.005]
COST_BP = [0, 5, 10, 20, 50]
N_BOOT = 2000
BLOCK_LEN = 12
SEL_CRITERIA = ["Sharpe", "Calmar"]

T0_ALL = time.time()
SECTION_TIMES = {}
META_NOTES = []


def log(msg: str):
    print(msg, flush=True)


# ===========================================================================
# 通用工具
# ===========================================================================
def load_best_params() -> dict:
    """从 v1 输出读取验证集最优参数。"""
    bp = pd.read_csv(RES_DIR / "best_params.csv")
    task_map = {"回归": "regression", "分类": "classification"}
    out = {}
    for _, r in bp.iterrows():
        out[(task_map[r["任务"]], r["特征集"], r["模型"])] = ast.literal_eval(r["参数"])
    return out


def eval_frame(frame: pd.DataFrame, w, cost: float = SWITCH_COST) -> dict:
    """用 common.bt_from_positions 评估自定义仓位（价格收益、现金 0 的标准口径）。"""
    w = np.asarray(w, dtype=float)
    m = bt_from_positions(frame, pd.Series(w, index=frame["date"]), cost=cost)
    turn = float(np.sum(np.abs(np.diff(np.concatenate([[0.0], w])))))
    return {
        "CAGR": m["年化收益(CAGR)"], "Vol": m["年化波动"], "Sharpe": m["Sharpe"],
        "MDD": m["最大回撤"], "Calmar": m["Calmar"], "Exposure": m["持仓比例"],
        "Turnover": turn, "SwitchMonths": int(m["换仓次数"]),
        "CumCost": m["累计成本"], "Months": len(w),
    }


def variant_metrics(frame: pd.DataFrame, w, cost: float = SWITCH_COST,
                    ret_col: str = "target_simple", rf_col: str | None = None) -> dict:
    """口径变体回测：可选收益列（price/total）与现金计息（rf）。

    rf_col 不为空时：策略月收益 = rf + w*(r - rf) - cost*|Δw|（现金按 LongRate/1200 计息）。
    """
    w = np.asarray(w, dtype=float)
    r = frame[ret_col].to_numpy(dtype=float)
    sw = np.abs(w - np.concatenate([[0.0], w[:-1]]))
    if rf_col is None:
        sr = w * r - cost * sw
    else:
        rf = frame[rf_col].to_numpy(dtype=float)
        sr = rf + w * (r - rf) - cost * sw
    eq = np.cumprod(1.0 + sr)
    n = len(sr)
    cagr = float(eq[-1] ** (12.0 / n) - 1.0)
    sd = float(np.std(sr, ddof=1))
    vol = sd * np.sqrt(12.0)
    sharpe = float(np.mean(sr) / sd * np.sqrt(12.0)) if sd > 0 else np.nan
    mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))
    return {
        "CAGR": cagr, "Vol": vol, "Sharpe": sharpe, "MDD": mdd,
        "Calmar": float(cagr / abs(mdd)) if mdd < 0 else np.nan,
        "Exposure": float(np.mean(w)), "Turnover": float(np.sum(sw)),
        "SwitchMonths": int(np.sum(sw > 1e-9)), "CumCost": float(np.sum(sw) * cost),
        "Months": n,
    }


def bh_metrics(frame: pd.DataFrame, ret_col: str = "target_simple") -> dict:
    """买入持有（无成本、无换手）。"""
    w = np.ones(len(frame), dtype=float)
    m = variant_metrics(frame, w, cost=0.0, ret_col=ret_col)
    m["Turnover"] = 0.0
    m["SwitchMonths"] = 0
    return m


def add_overlay_features(frame: pd.DataFrame, sample: pd.DataFrame, feat: pd.DataFrame) -> pd.DataFrame:
    """把因果的均线/波动/回撤过滤变量对齐到 frame。

    vol_exp_med / vol_exp_p70 为 feat['vol_12m'] 截至 t 的扩展中位数 / 70 分位数，
    扩展统计量只使用 ≤t 的历史，故为因果；在完整序列上计算后按日期取值不引入未来信息。
    """
    out = frame.copy().sort_values("date").reset_index(drop=True)
    idx = pd.DatetimeIndex(out["date"])
    out["vol_12m"] = sample["vol_12m"].reindex(idx).to_numpy()
    out["ma_gap_12m"] = sample["ma_gap_12m"].reindex(idx).to_numpy()
    out["drawdown_12m"] = sample["drawdown_12m"].reindex(idx).to_numpy()
    vol = feat["vol_12m"]
    out["vol_exp_med"] = vol.expanding(min_periods=60).median().reindex(idx).to_numpy()
    out["vol_exp_p70"] = vol.expanding(min_periods=80).quantile(0.70).reindex(idx).to_numpy()
    return out


# ===========================================================================
# 候选规则定义（只依赖当期 p 与截至 t 的过滤变量）
# ===========================================================================
def sizing_candidates(frame: pd.DataFrame) -> list[dict]:
    """概率比例/分档仓位候选（共 57 条：base + 17 ramp + 36 tier + 3 参考）。"""
    p = frame["pred"].to_numpy(dtype=float)
    out = []

    def add(rule, family, w, desc, **params):
        out.append({"rule": rule, "family": family, "desc": desc, "w": np.asarray(w, float), **params})

    add("base_binary_0.5", "base", (p >= 0.5).astype(float), "v1 二元 long-cash: 1[p>=0.5]")
    for t0 in [0.40, 0.45, 0.50, 0.55]:
        for t1 in [0.55, 0.60, 0.65, 0.70, 0.75]:
            if t1 < t0 + 0.09:
                continue
            w = np.clip((p - t0) / (t1 - t0), 0.0, 1.0)
            add(f"ramp_{t0:.3f}_{t1:.3f}", "ramp", w,
                f"线性概率仓位 clip((p-{t0})/({t1}-{t0}),0,1)", t0=t0, t1=t1)
    for a in [0.40, 0.45, 0.475, 0.50]:
        for b in [0.525, 0.55, 0.60]:
            if b <= a:
                continue
            for mid in [0.25, 0.5, 0.75]:
                w = np.where(p < a, 0.0, np.where(p >= b, 1.0, mid))
                add(f"tier_{a:.3f}_{b:.3f}_{mid:.2f}", "tier", w,
                    f"三档: p<{a}→0, {a}<=p<{b}→{mid}, p>={b}→1", a=a, b=b, mid=mid)
    add("raw_p", "raw", p, "w=p（不做阈值调整，仅平移暴露）")
    add("two_p_minus_1", "raw", np.clip(2 * p - 1, 0, 1), "w=clip(2p-1,0,1)")
    add("fixed_tier_45_55_50", "fixed_tier",
        np.where(p < 0.45, 0.0, np.where(p > 0.55, 1.0, 0.5)),
        "任务建议固定三档: p<0.45→0, 0.45–0.55→0.5, >0.55→1")
    return out


def overlay_candidates(frame: pd.DataFrame) -> list[dict]:
    """趋势/波动率过滤与波动率目标候选（共 14 条：base + 13 条叠加规则）。"""
    p = frame["pred"].to_numpy(dtype=float)
    b = (p >= 0.5).astype(float)
    vol = frame["vol_12m"].to_numpy(dtype=float)
    ma = frame["ma_gap_12m"].to_numpy(dtype=float)
    med = frame["vol_exp_med"].to_numpy(dtype=float)
    p70 = frame["vol_exp_p70"].to_numpy(dtype=float)
    dd = frame["drawdown_12m"].to_numpy(dtype=float)
    out = []

    def add(rule, family, w, desc):
        out.append({"rule": rule, "family": family, "desc": desc, "w": np.asarray(w, float)})

    add("base_binary_0.5", "base", b, "v1 二元 long-cash: 1[p>=0.5]")
    add("trend_full", "trend", b * (ma > 0), "SP500 在 12 月均线上方才持有，否则空仓")
    add("trend_half", "trend", b * np.where(ma > 0, 1.0, 0.5), "12 月均线下减半")
    add("vol_full", "vol", b * (vol < med), "过去 12 月波动 < 扩展中位数才持有")
    add("vol_half", "vol", b * np.where(vol < med, 1.0, 0.5), "过去 12 月波动 >= 扩展中位数则减半")
    add("vol_p70", "vol", b * (vol < p70), "过去 12 月波动 < 扩展 70 分位才持有")
    add("trend_and_vol", "combined", b * ((ma > 0) & (vol < med)), "均线上方且低波动才持有")
    for tgt in [0.08, 0.10, 0.12, 0.15]:
        add(f"voltarget_{tgt:.2f}", "voltarget", b * np.minimum(1.0, tgt / vol),
            f"波动率目标 {int(tgt * 100)}%: w=b*min(1,{tgt}/vol_12m)")
    add("voltarget_10_trend", "combined", b * np.minimum(1.0, 0.10 / vol) * (ma > 0),
        "波动率目标 10% 且均在线上方")
    add("drawdown_10", "drawdown", b * (dd > -0.10), "距 12 月高点回撤 > -10% 才持有")
    add("drawdown_15", "drawdown", b * (dd > -0.15), "距 12 月高点回撤 > -15% 才持有")
    return out


def candidates_to_df(cands: list[dict], frame: pd.DataFrame, cost: float = SWITCH_COST) -> pd.DataFrame:
    """在给定 frame 上评估所有候选，返回带指标的 DataFrame（丢弃 w 列）。"""
    rows = []
    for c in cands:
        m = eval_frame(frame, c["w"], cost=cost)
        row = {k: v for k, v in c.items() if k != "w"}
        row.update(m)
        rows.append(row)
    return pd.DataFrame(rows)


def pick_rule(table: pd.DataFrame, criterion: str, families: list[str] | None = None) -> str:
    """在验证集表上按准则选规则（默认排除 base）。"""
    t = table[table["family"] != "base"]
    if families is not None:
        t = t[t["family"].isin(families)]
    assert len(t) > 0, "no candidate"
    return str(t.loc[t[criterion].idxmax(), "rule"])


def selected_row(table: pd.DataFrame, rule: str) -> dict:
    r = table[table["rule"] == rule]
    assert len(r) == 1, f"rule {rule} not found/unique"
    return r.iloc[0].to_dict()


def weights_map(cands: list[dict]) -> dict:
    return {c["rule"]: c["w"] for c in cands}


# ===========================================================================
# Bootstrap
# ===========================================================================
def perf_pair(sr: np.ndarray) -> tuple[float, float, float]:
    eq = np.cumprod(1.0 + sr)
    n = len(sr)
    sd = np.std(sr, ddof=1)
    sh = float(np.mean(sr) / sd * np.sqrt(12.0)) if sd > 0 else np.nan
    cagr = float(eq[-1] ** (12.0 / n) - 1.0)
    mdd = float(np.min(eq / np.maximum.accumulate(eq) - 1.0))
    return sh, cagr, mdd


def block_bootstrap(sr_a: np.ndarray, sr_b: np.ndarray, n_boot: int = N_BOOT,
                    block: int = BLOCK_LEN, seed: int = SEED) -> dict:
    """循环块 bootstrap：对配对月收益序列按 block 长度重采样，计算差值分布。"""
    a = np.asarray(sr_a, dtype=float)
    b = np.asarray(sr_b, dtype=float)
    n = len(a)
    assert len(b) == n
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    idx = idx.reshape(n_boot, -1)[:, :n]
    d_sh = np.empty(n_boot)
    d_ca = np.empty(n_boot)
    for i in range(n_boot):
        ix = idx[i]
        sa = perf_pair(a[ix])
        sb = perf_pair(b[ix])
        d_sh[i] = sa[0] - sb[0]
        d_ca[i] = sa[1] - sb[1]
    oa, ob = perf_pair(a), perf_pair(b)
    p_sh = 2.0 * min(float(np.mean(d_sh <= 0)), float(np.mean(d_sh >= 0)))
    p_ca = 2.0 * min(float(np.mean(d_ca <= 0)), float(np.mean(d_ca >= 0)))
    return {
        "n_months": n, "n_boot": n_boot, "block_len": block, "seed": seed,
        "Sharpe_a": oa[0], "Sharpe_b": ob[0], "dSharpe": oa[0] - ob[0],
        "dSharpe_CI_low": float(np.percentile(d_sh, 2.5)),
        "dSharpe_CI_high": float(np.percentile(d_sh, 97.5)),
        "dSharpe_p": min(1.0, p_sh),
        "CAGR_a": oa[1], "CAGR_b": ob[1], "dCAGR": oa[1] - ob[1],
        "dCAGR_CI_low": float(np.percentile(d_ca, 2.5)),
        "dCAGR_CI_high": float(np.percentile(d_ca, 97.5)),
        "dCAGR_p": min(1.0, p_ca),
        "MDD_a": oa[2], "MDD_b": ob[2], "dMDD": oa[2] - ob[2],
    }


# ===========================================================================
# 0. 数据与 v1 信号复现
# ===========================================================================
log("=" * 78)
log("加载数据与 v1 信号复现")
log("=" * 78)
t_sec = time.time()
d = load_base()
sample, train, val, test, pw, feat = (
    d["sample"], d["train"], d["val"], d["test"], d["pw"], d["feat"],
)
cleaned, raw = d["cleaned"], d["raw"]
best_params = load_best_params()
FULL_COLS = FEATURE_SETS["full"]
est_logit = clone(model_specs("classification")["Logistic"][0]).set_params(
    **best_params[("classification", "full", "Logistic")]
)

# --- 测试期 WF 概率：重新计算并核对与 v1 outputs 完全一致 ---
test_wf = wf_predict(sample, test, FULL_COLS, "classification", est_logit)
v1_sub = (pw[(pw.task == "classification") & (pw.feature_set == "full")
              & (pw.model == "Logistic")].sort_values("date").reset_index(drop=True))
assert (test_wf["date"].to_numpy() == v1_sub["date"].to_numpy()).all()
wf_repro_diff = float(np.max(np.abs(test_wf["pred"].to_numpy() - v1_sub["pred"].to_numpy())))
log(f"v1 测试期 WF 复现：max|Δp| = {wf_repro_diff:.2e}（dates={len(test_wf)}）")

# --- 验证期两种口径 ---
val_wf_raw = wf_predict(sample, val, FULL_COLS, "classification", est_logit)
_, p_val_static = fit_predict_val(train, val, FULL_COLS, "classification", est_logit)
val_st_raw = pd.DataFrame({
    "date": val.index, "pred": p_val_static,
    "pred_class": (p_val_static >= 0.5).astype(int),
    "target_log": val["target_log"].to_numpy(),
    "target_simple": val["target_simple"].to_numpy(),
    "target_dir": val["target_dir"].to_numpy(),
})

# --- 测试期口径变体列：总收益近似与现金利率 ---
P_raw = raw["SP500"].astype(float)
div = cleaned["Dividend"].astype(float)
r_total_all = (P_raw.shift(-1) + div / 12.0) / P_raw - 1.0
rf_all = sample["long_rate"].astype(float) / 1200.0


def attach_variant_cols(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    idx = pd.DatetimeIndex(out["date"])
    out["r_total"] = r_total_all.reindex(idx).to_numpy()
    out["rf"] = rf_all.reindex(idx).to_numpy()
    return out


# frames
vf = add_overlay_features(attach_variant_cols(val_wf_raw), sample, feat)   # val WF
vs = add_overlay_features(attach_variant_cols(val_st_raw), sample, feat)   # val static
tf = add_overlay_features(attach_variant_cols(test_wf), sample, feat)      # test WF

# sanity: eval_frame 与 variant_metrics 在标准口径一致
_w_base = (tf["pred"].to_numpy() >= 0.5).astype(float)
_e1 = eval_frame(tf, _w_base, SWITCH_COST)
_e2 = variant_metrics(tf, _w_base, SWITCH_COST, "target_simple", None)
assert max(abs(_e1[k] - _e2[k]) for k in ["CAGR", "Vol", "Sharpe", "MDD", "Calmar"]) < 1e-12
assert abs(_e1["Exposure"] - _e2["Exposure"]) < 1e-12
log(f"val 月数={len(vf)} (WF) / {len(vs)} (static)；test 月数={len(tf)}")
log(f"v1 复核 test：Sharpe={_e1['Sharpe']:.4f} CAGR={_e1['CAGR']:.4f} MDD={_e1['MDD']:.4f} "
    f"Exposure={_e1['Exposure']:.4f} Turnover={_e1['Turnover']:.0f}")
SECTION_TIMES["load_and_signals"] = round(time.time() - t_sec, 2)

# ===========================================================================
# B1 概率比例 / 分档仓位
# ===========================================================================
log("\n" + "=" * 78)
log("B1 概率比例 / 分档仓位")
log("=" * 78)
t_sec = time.time()
sizing_vf = sizing_candidates(vf)
sizing_vs = sizing_candidates(vs)
sizing_tf = sizing_candidates(tf)
wmap_sizing = weights_map(sizing_tf)

tab_b1_val_wf = candidates_to_df(sizing_vf, vf)
tab_b1_val_st = candidates_to_df(sizing_vs, vs)
tab_b1_test = candidates_to_df(sizing_tf, tf)

# 验证集选择（只用验证表）
sel_b1 = {}
for scope, families in [("all", None), ("ramp", ["ramp"]), ("tier", ["tier"])]:
    for crit in SEL_CRITERIA:
        sel_b1[f"{scope}_valWF_{crit}"] = pick_rule(tab_b1_val_wf, crit, families)
        sel_b1[f"{scope}_valST_{crit}"] = pick_rule(tab_b1_val_st, crit, families)
log("B1 验证集选中规则：")
for k, v in sel_b1.items():
    r_wf = selected_row(tab_b1_val_wf, v)
    r_st = selected_row(tab_b1_val_st, v)
    r_te = selected_row(tab_b1_test, v)
    log(f"  {k:28s} -> {v:24s} | valWF Sh {r_wf['Sharpe']:.3f} | valST Sh {r_st['Sharpe']:.3f} "
        f"| test Sh {r_te['Sharpe']:.3f} CAGR {r_te['CAGR']:.3f} MDD {r_te['MDD']:.3f} exp {r_te['Exposure']:.3f}")

# 合并验证与测试指标（报告用；test 列仅诊断）
def merged_sizing_report() -> pd.DataFrame:
    key = ["rule", "family", "desc"]
    meta_cols = [c for c in tab_b1_test.columns if c not in [
        "CAGR", "Vol", "Sharpe", "MDD", "Calmar", "Exposure", "Turnover",
        "SwitchMonths", "CumCost", "Months"]]
    drop_cols = [c for c in meta_cols if c != "rule"]
    base_meta = tab_b1_test[meta_cols].copy()
    out = base_meta.copy()
    for tag, tab in [("valWF", tab_b1_val_wf), ("valST", tab_b1_val_st), ("test", tab_b1_test)]:
        m = tab.drop(columns=drop_cols)
        m = m.rename(columns={c: f"{c}_{tag}" for c in m.columns if c != "rule"})
        out = out.merge(m, on="rule", how="left")
    # 匹配暴露诊断（事后诊断，非可交易规则）
    base_w = (tf["pred"].to_numpy() >= 0.5).astype(float)
    base_m = eval_frame(tf, base_w, SWITCH_COST)
    diag = []
    for c in sizing_tf:
        w = c["w"]
        mean_w = float(np.mean(w))
        c_scale = mean_w / float(np.mean(base_w))
        wm = base_w * c_scale
        mm = eval_frame(tf, wm, SWITCH_COST)
        diag.append({
            "rule": c["rule"], "matched_c": c_scale,
            "matched_Sharpe": mm["Sharpe"], "matched_MDD": mm["MDD"], "matched_CAGR": mm["CAGR"],
            "dSharpe_vs_matched": float(eval_frame(tf, w, SWITCH_COST)["Sharpe"] - mm["Sharpe"]),
            "dMDD_vs_matched": float(eval_frame(tf, w, SWITCH_COST)["MDD"] - mm["MDD"]),
        })
    out = out.merge(pd.DataFrame(diag), on="rule", how="left")
    # 选中标记
    out["selected_valWF_Sharpe"] = out["rule"] == sel_b1["all_valWF_Sharpe"]
    out["selected_valWF_Calmar"] = out["rule"] == sel_b1["all_valWF_Calmar"]
    out["selected_valST_Sharpe"] = out["rule"] == sel_b1["all_valST_Sharpe"]
    out["selected_valST_Calmar"] = out["rule"] == sel_b1["all_valST_Calmar"]
    # 测试集内排名（仅诊断）
    out["test_Sharpe_rank_all"] = out["Sharpe_test"].rank(ascending=False, method="min").astype(int)
    return out

b1_report = merged_sizing_report()
save_df(tab_b1_val_wf, TRACK, "b1_sizing_valWF_grid.csv")
save_df(tab_b1_val_st, TRACK, "b1_sizing_valST_grid.csv")
save_df(b1_report, TRACK, "b1_sizing_test_report_DIAGNOSTIC_ONLY.csv")

# 测试期概率分档的事后描述统计（仅解释分档为何有效；不用于选择阈值）
_p = tf["pred"].to_numpy(float)
_r = tf["target_simple"].to_numpy(float)
_d = tf["target_dir"].to_numpy(int)
_bands = [("<0.475", -np.inf, 0.475), ("0.475-0.525", 0.475, 0.525),
          ("0.525-0.60", 0.525, 0.60), (">=0.60", 0.60, np.inf)]
band_rows = []
for lab, lo, hi in _bands:
    mk = (_p >= lo) & (_p < hi)
    rr = _r[mk]
    band_rows.append({
        "band": lab, "n_months": int(mk.sum()), "share_of_test": float(mk.mean()),
        "mean_monthly_ret": float(rr.mean()) if mk.any() else np.nan,
        "hit_rate": float(_d[mk].mean()) if mk.any() else np.nan,
        "ann_mean": float(rr.mean() * 12) if mk.any() else np.nan,
        "ann_vol": float(rr.std(ddof=1) * np.sqrt(12)) if mk.sum() > 1 else np.nan,
        "sharpe_like": float(rr.mean() / rr.std(ddof=1) * np.sqrt(12)) if mk.sum() > 1 else np.nan,
    })
b1_bands = pd.DataFrame(band_rows)
save_df(b1_bands, TRACK, "b1_probability_band_stats_TEST_DIAGNOSTIC.csv")
log("\nB1 测试期按概率分档的事后统计（仅解释，不用于选阈值）：")
log(b1_bands.round(4).to_string(index=False))

# 验证集排名稳定性 + top-k 程序化表现
def selection_diagnostics(val_wf_tab, val_st_tab, test_tab, base_rule="base_binary_0.5"):
    base_test_sh = float(test_tab.loc[test_tab["rule"] == base_rule, "Sharpe"].iloc[0])
    rows = []
    scope_defs = {
        "all": lambda f: f != "base",
        "ramp": lambda f: f == "ramp",
        "tier": lambda f: f == "tier",
    }
    for scope, pred in scope_defs.items():
        g_wf = val_wf_tab[val_wf_tab["family"].map(pred)]
        g_st = val_st_tab[val_st_tab["family"].map(pred)]
        g_te = test_tab[test_tab["family"].map(pred)]
        n = len(g_wf)
        row = {
            "scope": scope, "n_candidates": n,
            "test_Sharpe_mean": float(g_te["Sharpe"].mean()),
            "test_Sharpe_median": float(g_te["Sharpe"].median()),
            "test_Sharpe_min": float(g_te["Sharpe"].min()),
            "test_Sharpe_max": float(g_te["Sharpe"].max()),
            "n_test_beat_v1": int((g_te["Sharpe"].to_numpy() > base_test_sh).sum()),
            "base_test_Sharpe": base_test_sh,
            "rank_corr_valWF_vs_test": float(spearmanr(g_wf["Sharpe"], g_te["Sharpe"])[0]) if n >= 3 else np.nan,
            "rank_corr_valST_vs_test": float(spearmanr(g_st["Sharpe"], g_te["Sharpe"])[0]) if n >= 3 else np.nan,
        }
        rows.append(row)
    return pd.DataFrame(rows)


def topk_table(val_wf_tab, val_st_tab, test_tab, base_rule="base_binary_0.5"):
    rows = []
    base_test_sh = float(test_tab.loc[test_tab["rule"] == base_rule, "Sharpe"].iloc[0])
    for scope, fams in [("all", None), ("ramp", ["ramp"]), ("tier", ["tier"])]:
        m = val_wf_tab["family"] != "base"
        if fams is not None:
            m = val_wf_tab["family"].isin(fams)
        g_wf = val_wf_tab[m].merge(test_tab[["rule", "Sharpe", "MDD", "CAGR", "Calmar"]], on="rule", suffixes=("_val", "_test"))
        g_st = val_st_tab[m].merge(test_tab[["rule", "Sharpe", "MDD", "CAGR", "Calmar"]], on="rule", suffixes=("_val", "_test"))
        for val_tag, g in [("valWF", g_wf), ("valST", g_st)]:
            for crit in SEL_CRITERIA:
                s = g.sort_values(f"{crit}_val", ascending=False)
                for k in [1, 3, 5, 10]:
                    if k > len(s):
                        continue
                    rows.append({
                        "scope": scope, "val_basis": val_tag, "criterion": crit, "top_k": k,
                        "mean_test_Sharpe": float(s.head(k)["Sharpe_test"].mean()),
                        "mean_test_MDD": float(s.head(k)["MDD_test"].mean()),
                        "mean_test_CAGR": float(s.head(k)["CAGR_test"].mean()),
                        "base_test_Sharpe": base_test_sh,
                    })
    return pd.DataFrame(rows)


b1_diag = selection_diagnostics(tab_b1_val_wf, tab_b1_val_st, tab_b1_test)
b1_topk = topk_table(tab_b1_val_wf, tab_b1_val_st, tab_b1_test)
save_df(b1_diag, TRACK, "b1_sizing_rank_stability.csv")
save_df(b1_topk, TRACK, "b1_sizing_topk_selection.csv")
log("\nB1 秩稳定性 / 候选族分布：")
log(b1_diag.round(3).to_string(index=False))

# 选中规则 + 参考规则的简洁汇总
b1_selected_rules = []
for k in ["all_valWF_Sharpe", "all_valST_Sharpe", "all_valWF_Calmar", "all_valST_Calmar",
          "ramp_valWF_Sharpe", "ramp_valST_Sharpe", "tier_valWF_Sharpe", "tier_valST_Sharpe",
          "tier_valWF_Calmar", "tier_valST_Calmar"]:
    if sel_b1[k] not in b1_selected_rules:
        b1_selected_rules.append(sel_b1[k])
for r in ["base_binary_0.5", "fixed_tier_45_55_50", "raw_p", "two_p_minus_1"]:
    if r not in b1_selected_rules:
        b1_selected_rules.append(r)
b1_selected = b1_report[b1_report["rule"].isin(b1_selected_rules)].copy()
def _sources(rule, sel_dict):
    return ";".join([k for k, v in sel_dict.items() if v == rule]) or "reference"
b1_selected["selection_source"] = b1_selected["rule"].map(lambda r: _sources(r, sel_b1))
save_df(b1_selected, TRACK, "b1_sizing_selected_summary.csv")

# 成本敏感性：选中规则 + 参考规则
cost_rows = []
for r in b1_selected_rules:
    w = wmap_sizing[r]
    for bp, c in zip(COST_BP, COSTS):
        m = eval_frame(tf, w, cost=c)
        cost_rows.append({"rule": r, "cost_bp": bp, **{k: m[k] for k in [
            "CAGR", "Vol", "Sharpe", "MDD", "Calmar", "Exposure", "Turnover", "CumCost"]}})
b1_cost = pd.DataFrame(cost_rows)
save_df(b1_cost, TRACK, "b1_sizing_cost_sensitivity.csv")
log("\nB1 成本敏感性（Sharpe，选中/参考规则）：")
log(b1_cost.pivot(index="rule", columns="cost_bp", values="Sharpe").round(3).to_string())
SECTION_TIMES["B1_sizing"] = round(time.time() - t_sec, 2)

# ===========================================================================
# B2 趋势 / 波动率叠加
# ===========================================================================
log("\n" + "=" * 78)
log("B2 趋势 / 波动率叠加与波动率目标")
log("=" * 78)
t_sec = time.time()
ov_vf = overlay_candidates(vf)
ov_vs = overlay_candidates(vs)
ov_tf = overlay_candidates(tf)
wmap_ov = weights_map(ov_tf)
tab_b2_val_wf = candidates_to_df(ov_vf, vf)
tab_b2_val_st = candidates_to_df(ov_vs, vs)
tab_b2_test = candidates_to_df(ov_tf, tf)

sel_b2 = {}
ov_families = {
    "all": None,
    "trend": ["trend"],
    "voltarget": ["voltarget"],
    "vol_filters": ["vol", "drawdown", "combined"],
}
for scope, families in ov_families.items():
    for crit in SEL_CRITERIA:
        sel_b2[f"{scope}_valWF_{crit}"] = pick_rule(tab_b2_val_wf, crit, families)
        sel_b2[f"{scope}_valST_{crit}"] = pick_rule(tab_b2_val_st, crit, families)
log("B2 验证集选中规则：")
for k, v in sel_b2.items():
    r_wf = selected_row(tab_b2_val_wf, v)
    r_st = selected_row(tab_b2_val_st, v)
    r_te = selected_row(tab_b2_test, v)
    log(f"  {k:28s} -> {v:22s} | valWF Sh {r_wf['Sharpe']:.3f} | valST Sh {r_st['Sharpe']:.3f} "
        f"| test Sh {r_te['Sharpe']:.3f} CAGR {r_te['CAGR']:.3f} MDD {r_te['MDD']:.3f} exp {r_te['Exposure']:.3f}")

# 合并与匹配暴露诊断
base_w_tf = (tf["pred"].to_numpy() >= 0.5).astype(float)
base_m_tf = eval_frame(tf, base_w_tf, SWITCH_COST)
ov_diag = []
for c in ov_tf:
    w = c["w"]
    c_scale = float(np.mean(w) / np.mean(base_w_tf))
    wm = base_w_tf * c_scale
    mm = eval_frame(tf, wm, SWITCH_COST)
    m10 = eval_frame(tf, w, SWITCH_COST)
    ov_diag.append({
        "rule": c["rule"], "matched_c": c_scale,
        "matched_Sharpe": mm["Sharpe"], "matched_MDD": mm["MDD"], "matched_CAGR": mm["CAGR"],
        "dSharpe_vs_matched": m10["Sharpe"] - mm["Sharpe"],
        "dMDD_vs_matched": m10["MDD"] - mm["MDD"],
    })
ov_diag_df = pd.DataFrame(ov_diag)


def merged_overlay_report() -> pd.DataFrame:
    meta_cols = [c for c in tab_b2_test.columns if c not in [
        "CAGR", "Vol", "Sharpe", "MDD", "Calmar", "Exposure", "Turnover",
        "SwitchMonths", "CumCost", "Months"]]
    drop_cols = [c for c in meta_cols if c != "rule"]
    out = tab_b2_test[meta_cols].copy()
    for tag, tab in [("valWF", tab_b2_val_wf), ("valST", tab_b2_val_st), ("test", tab_b2_test)]:
        m = tab.drop(columns=drop_cols).rename(columns={c: f"{c}_{tag}" for c in tab.columns if c not in drop_cols and c != "rule"})
        out = out.merge(m, on="rule", how="left")
    out = out.merge(ov_diag_df, on="rule", how="left")
    for tag, key in [("valWF_Sharpe", "selected_valWF_Sharpe"),
                     ("valWF_Calmar", "selected_valWF_Calmar"),
                     ("valST_Sharpe", "selected_valST_Sharpe"),
                     ("valST_Calmar", "selected_valST_Calmar")]:
        out[key] = out["rule"] == sel_b2["all_" + tag]
    out["test_Sharpe_rank_all"] = out["Sharpe_test"].rank(ascending=False, method="min").astype(int)
    return out

b2_report = merged_overlay_report()
save_df(tab_b2_val_wf, TRACK, "b2_overlay_valWF_grid.csv")
save_df(tab_b2_val_st, TRACK, "b2_overlay_valST_grid.csv")
save_df(b2_report, TRACK, "b2_overlay_test_report_DIAGNOSTIC_ONLY.csv")

# overlay 秩稳定性
base_test_sh = float(tab_b2_test.loc[tab_b2_test["rule"] == "base_binary_0.5", "Sharpe"].iloc[0])
g_wf_ov = tab_b2_val_wf[tab_b2_val_wf["family"] != "base"]
g_st_ov = tab_b2_val_st[tab_b2_val_st["family"] != "base"]
g_te_ov = tab_b2_test[tab_b2_test["family"] != "base"]
b2_diag = pd.DataFrame([{
    "scope": "overlay_all", "n_candidates": len(g_wf_ov),
    "test_Sharpe_mean": float(g_te_ov["Sharpe"].mean()),
    "test_Sharpe_median": float(g_te_ov["Sharpe"].median()),
    "test_Sharpe_min": float(g_te_ov["Sharpe"].min()),
    "test_Sharpe_max": float(g_te_ov["Sharpe"].max()),
    "n_test_beat_v1": int((g_te_ov["Sharpe"].to_numpy() > base_test_sh).sum()),
    "base_test_Sharpe": base_test_sh,
    "rank_corr_valWF_vs_test": float(spearmanr(g_wf_ov["Sharpe"], g_te_ov["Sharpe"])[0]),
    "rank_corr_valST_vs_test": float(spearmanr(g_st_ov["Sharpe"], g_te_ov["Sharpe"])[0]),
}])
save_df(b2_diag, TRACK, "b2_overlay_rank_stability.csv")
log("\nB2 候选族整体诊断：")
log(b2_diag.round(3).to_string(index=False))

b2_selected_rules = []
for k in ["all_valWF_Sharpe", "all_valST_Sharpe", "all_valWF_Calmar", "all_valST_Calmar",
          "trend_valWF_Sharpe", "voltarget_valWF_Sharpe"]:
    if sel_b2[k] not in b2_selected_rules:
        b2_selected_rules.append(sel_b2[k])
for r in ["base_binary_0.5", "trend_full", "vol_full", "voltarget_0.10", "voltarget_0.15",
          "drawdown_15", "vol_half", "trend_and_vol"]:
    if r not in b2_selected_rules:
        b2_selected_rules.append(r)
b2_selected = b2_report[b2_report["rule"].isin(b2_selected_rules)].copy()
b2_selected["selection_source"] = b2_selected["rule"].map(lambda r: _sources(r, sel_b2))
save_df(b2_selected, TRACK, "b2_overlay_selected_summary.csv")

# 成本敏感性
cost_rows = []
for r in b2_selected_rules:
    w = wmap_ov[r]
    for bp, c in zip(COST_BP, COSTS):
        m = eval_frame(tf, w, cost=c)
        cost_rows.append({"rule": r, "cost_bp": bp, **{k: m[k] for k in [
            "CAGR", "Vol", "Sharpe", "MDD", "Calmar", "Exposure", "Turnover", "CumCost"]}})
b2_cost = pd.DataFrame(cost_rows)
save_df(b2_cost, TRACK, "b2_overlay_cost_sensitivity.csv")
log("\nB2 成本敏感性（Sharpe）：")
log(b2_cost.pivot(index="rule", columns="cost_bp", values="Sharpe").round(3).to_string())
SECTION_TIMES["B2_overlay"] = round(time.time() - t_sec, 2)

# ===========================================================================
# B3 子区间稳健性 + 成本敏感性
# ===========================================================================
log("\n" + "=" * 78)
log("B3 子区间稳健性")
log("=" * 78)
t_sec = time.time()

# 关键策略权重（均来自验证集选择或参照）
KEY = {
    "买入持有_BH": (np.ones(len(tf)), dict(ret_col="target_simple", rf_col=None, cost=0.0, bh=True)),
    "v1_二元_0.5": (wmap_sizing["base_binary_0.5"], dict(ret_col="target_simple", rf_col=None)),
    "tier_valWF选中": (wmap_sizing[sel_b1["all_valWF_Sharpe"]], dict(ret_col="target_simple", rf_col=None)),
    "tier_valST选中_Sharpe": (wmap_sizing[sel_b1["all_valST_Sharpe"]], dict(ret_col="target_simple", rf_col=None)),
    "tier_valST选中_Calmar": (wmap_sizing[sel_b1["tier_valST_Calmar"]], dict(ret_col="target_simple", rf_col=None)),
    "ramp_valST选中_Calmar": (wmap_sizing[sel_b1["all_valST_Calmar"]], dict(ret_col="target_simple", rf_col=None)),
    "ramp_valWF选中": (wmap_sizing[sel_b1["ramp_valWF_Sharpe"]], dict(ret_col="target_simple", rf_col=None)),
    "fixed_tier_0.45_0.55_0.5": (wmap_sizing["fixed_tier_45_55_50"], dict(ret_col="target_simple", rf_col=None)),
    "trend_half": (wmap_ov["trend_half"], dict(ret_col="target_simple", rf_col=None)),
    "trend_full": (wmap_ov["trend_full"], dict(ret_col="target_simple", rf_col=None)),
    "voltarget_10": (wmap_ov["voltarget_0.10"], dict(ret_col="target_simple", rf_col=None)),
    "voltarget_15": (wmap_ov["voltarget_0.15"], dict(ret_col="target_simple", rf_col=None)),
    "vol_full": (wmap_ov["vol_full"], dict(ret_col="target_simple", rf_col=None)),
    "买入持有_总收益": (np.ones(len(tf)), dict(ret_col="r_total", rf_col=None, cost=0.0, bh=True)),
    "v1_二元_总收益": (wmap_sizing["base_binary_0.5"], dict(ret_col="r_total", rf_col=None)),
    "tier_valST选中_总收益": (wmap_sizing[sel_b1["all_valST_Sharpe"]], dict(ret_col="r_total", rf_col=None)),
}
name_map = {
    "tier_valWF选中": f"tier_valWF({sel_b1['all_valWF_Sharpe']})",
    "tier_valST选中_Sharpe": f"tier_valST_Sh({sel_b1['all_valST_Sharpe']})",
    "tier_valST选中_Calmar": f"tier_valST_Cal({sel_b1['tier_valST_Calmar']})",
    "ramp_valST选中_Calmar": f"ramp_valST_Cal({sel_b1['all_valST_Calmar']})",
    "ramp_valWF选中": f"ramp_valWF({sel_b1['ramp_valWF_Sharpe']})",
}

PERIODS = [
    ("full_2002-02_2023-06", None, None),
    ("P1_2002-02_2012-12", "2002-02-01", "2012-12-01"),
    ("P2_2013-01_2023-06", "2013-01-01", "2023-06-01"),
    ("P1b_2002-02_2011-12", "2002-02-01", "2011-12-01"),
    ("P2b_2012-01_2023-06", "2012-01-01", "2023-06-01"),
]


def period_mask(lo, hi):
    m = np.ones(len(tf), dtype=bool)
    if lo is not None:
        m &= (tf["date"] >= pd.Timestamp(lo)).to_numpy()
    if hi is not None:
        m &= (tf["date"] <= pd.Timestamp(hi)).to_numpy()
    return m


sp_rows = []
for pname, lo, hi in PERIODS:
    mask = period_mask(lo, hi)
    frame = tf.loc[mask].reset_index(drop=True)
    for key, (w_full, opt) in KEY.items():
        w = w_full[mask]
        if opt.get("bh", False):
            m = bh_metrics(frame, ret_col=opt["ret_col"])
        else:
            m = variant_metrics(frame, w, cost=opt.get("cost", SWITCH_COST),
                                ret_col=opt["ret_col"], rf_col=opt["rf_col"])
        sp_rows.append({
            "period": pname, "months": int(mask.sum()),
            "strategy_key": key, "strategy": name_map.get(key, key),
            **{k: m[k] for k in ["CAGR", "Vol", "Sharpe", "MDD", "Calmar",
                                 "Exposure", "Turnover", "SwitchMonths", "CumCost"]},
        })
b3_sp = pd.DataFrame(sp_rows)
save_df(b3_sp, TRACK, "b3_subperiod_summary.csv")

log("\nB3 主切分（10bp，总收益行同口径）：")
main_view = b3_sp[b3_sp["period"].isin(["full_2002-02_2023-06", "P1_2002-02_2012-12", "P2_2013-01_2023-06"])]
for pname in ["full_2002-02_2023-06", "P1_2002-02_2012-12", "P2_2013-01_2023-06"]:
    log(f"\n--- {pname} ---")
    v = main_view[main_view["period"] == pname].sort_values("Sharpe", ascending=False)
    log(v[["strategy_key", "CAGR", "Vol", "Sharpe", "MDD", "Calmar", "Exposure", "Turnover"]].round(3).to_string(index=False))

# 备选切分敏感性
log("\nB3 备选切分敏感性（Sharpe）:")
alt = b3_sp[b3_sp["period"].isin(["P1b_2002-02_2011-12", "P2b_2012-01_2023-06"])]
log(alt.pivot(index="strategy_key", columns="period", values="Sharpe").round(3).to_string())

# 子区间成本敏感性（主切分 + full）
cs_strats = ["买入持有_BH", "v1_二元_0.5", "tier_valWF选中", "tier_valST选中_Sharpe",
             "tier_valST选中_Calmar", "ramp_valST选中_Calmar", "ramp_valWF选中",
             "trend_half", "trend_full", "voltarget_10", "voltarget_15", "vol_full"]
cs_rows = []
for pname, lo, hi in PERIODS[:3]:
    mask = period_mask(lo, hi)
    frame = tf.loc[mask].reset_index(drop=True)
    for key in cs_strats:
        w_full, opt = KEY[key]
        w = w_full[mask]
        for bp, c in zip(COST_BP, COSTS):
            if opt.get("bh", False):
                m = bh_metrics(frame, ret_col=opt["ret_col"])
            else:
                m = variant_metrics(frame, w, cost=c, ret_col=opt["ret_col"], rf_col=opt["rf_col"])
            cs_rows.append({
                "period": pname, "strategy_key": key, "strategy": name_map.get(key, key),
                "cost_bp": bp, **{k: m[k] for k in ["CAGR", "Sharpe", "MDD", "Calmar", "Turnover", "CumCost"]},
            })
b3_cost = pd.DataFrame(cs_rows)
save_df(b3_cost, TRACK, "b3_subperiod_cost_sensitivity.csv")

# 回撤事件诊断（full test）
dd_rows = []
for key, (w_full, opt) in KEY.items():
    if opt.get("ret_col") != "target_simple":
        continue
    w = w_full
    r = tf["target_simple"].to_numpy(float)
    sw = np.abs(w - np.concatenate([[0.0], w[:-1]]))
    sr = w * r - opt.get("cost", SWITCH_COST) * sw
    eq = np.cumprod(1 + sr)
    dd = eq / np.maximum.accumulate(eq) - 1.0
    i_tr = int(np.argmin(dd))
    peak_idx = int(np.argmax(eq[: i_tr + 1]))
    dd_rows.append({
        "strategy_key": key, "strategy": name_map.get(key, key),
        "MDD": float(dd[i_tr]),
        "trough_date": tf["date"].iloc[i_tr].strftime("%Y-%m"),
        "peak_date": tf["date"].iloc[peak_idx].strftime("%Y-%m"),
        "exposure_at_trough_month": float(w[i_tr]),
        "worst_month": tf["date"].iloc[int(np.argmin(sr))].strftime("%Y-%m"),
        "worst_month_ret": float(np.min(sr)),
        "worst_month_date_signal": tf["date"].iloc[int(np.argmin(sr))].strftime("%Y-%m"),
    })
b3_dd = pd.DataFrame(dd_rows)
save_df(b3_dd, TRACK, "b3_drawdown_episodes.csv")
log("\nB3 回撤事件：")
log(b3_dd.round(3).to_string(index=False))
SECTION_TIMES["B3_subperiod"] = round(time.time() - t_sec, 2)

# ===========================================================================
# B4 数据口径变体
# ===========================================================================
log("\n" + "=" * 78)
log("B4 数据口径变体")
log("=" * 78)
t_sec = time.time()

# ---- B4a/b: 总收益近似 + 现金按 LongRate/1200 计息 ----
log("\n-- B4a/b 总收益近似与现金计息（测试期 257 月）--")
idx_tf = pd.DatetimeIndex(tf["date"])
dir_total = (r_total_all > 0).astype(float)
dir_total[r_total_all.isna()] = np.nan
flip_total = (dir_total.reindex(sample.index) != sample["target_dir"])
log(f"总收益近似：方向翻转 全样本 {int(flip_total.sum())}/{len(sample)}，val {int(flip_total.reindex(val.index).sum())}/{len(val)}，"
    f"test {int(flip_total.reindex(test.index).sum())}/{len(test)}")
log(f"股息率均值：train {sample['dividend_yield'].reindex(train.index).mean()*100:.2f}% / "
    f"val {sample['dividend_yield'].reindex(val.index).mean()*100:.2f}% / "
    f"test {sample['dividend_yield'].reindex(test.index).mean()*100:.2f}%")
log(f"LongRate 均值：train {sample['long_rate'].reindex(train.index).mean():.2f}% / "
    f"val {sample['long_rate'].reindex(val.index).mean():.2f}% / "
    f"test {sample['long_rate'].reindex(test.index).mean():.2f}%")

strats_b4 = {
    "买入持有_BH": (np.ones(len(tf)), True),
    "v1_二元_0.5": (wmap_sizing["base_binary_0.5"], False),
    "tier_valWF选中": (wmap_sizing[sel_b1["all_valWF_Sharpe"]], False),
    "tier_valST选中_Sharpe": (wmap_sizing[sel_b1["all_valST_Sharpe"]], False),
    "tier_valST选中_Calmar": (wmap_sizing[sel_b1["tier_valST_Calmar"]], False),
    "ramp_valST选中_Calmar": (wmap_sizing[sel_b1["all_valST_Calmar"]], False),
    "ramp_valWF选中": (wmap_sizing[sel_b1["ramp_valWF_Sharpe"]], False),
    "trend_half": (wmap_ov["trend_half"], False),
}
conv_rows = []
for sname, (w, is_bh) in strats_b4.items():
    combos = [("price", "0", "target_simple", None), ("total", "0", "r_total", None)]
    if not is_bh:
        combos += [("price", "rf", "target_simple", "rf"), ("total", "rf", "r_total", "rf")]
    for basis, cash, ret_col, rf_col in combos:
        m = bh_metrics(tf, ret_col=ret_col) if is_bh else variant_metrics(
            tf, w, cost=SWITCH_COST, ret_col=ret_col, rf_col=rf_col)
        conv_rows.append({"strategy": sname, "return_basis": basis, "cash": cash,
                          **{k: m[k] for k in ["CAGR", "Vol", "Sharpe", "MDD", "Calmar",
                                               "Exposure", "Turnover", "CumCost"]}})
b4_conv = pd.DataFrame(conv_rows)
# 与服务同口径的 B&H 对比
bh_lookup = {
    ("price", "0"): b4_conv[(b4_conv.strategy == "买入持有_BH") & (b4_conv.return_basis == "price")].iloc[0],
    ("price", "rf"): b4_conv[(b4_conv.strategy == "买入持有_BH") & (b4_conv.return_basis == "price")].iloc[0],
    ("total", "0"): b4_conv[(b4_conv.strategy == "买入持有_BH") & (b4_conv.return_basis == "total")].iloc[0],
    ("total", "rf"): b4_conv[(b4_conv.strategy == "买入持有_BH") & (b4_conv.return_basis == "total")].iloc[0],
}
b4_conv["BH_same_basis_Sharpe"] = [bh_lookup[(r.return_basis, r.cash)]["Sharpe"] for _, r in b4_conv.iterrows()]
b4_conv["BH_same_basis_CAGR"] = [bh_lookup[(r.return_basis, r.cash)]["CAGR"] for _, r in b4_conv.iterrows()]
b4_conv["dSharpe_vs_BH"] = b4_conv["Sharpe"] - b4_conv["BH_same_basis_Sharpe"]
b4_conv["dCAGR_vs_BH"] = b4_conv["CAGR"] - b4_conv["BH_same_basis_CAGR"]
save_df(b4_conv, TRACK, "b4_conventions_backtest.csv")
log("\nB4a/b 口径对比（测试期）：")
log(b4_conv[["strategy", "return_basis", "cash", "CAGR", "Vol", "Sharpe", "MDD", "Calmar",
             "dSharpe_vs_BH", "dCAGR_vs_BH"]].round(4).to_string(index=False))

# 现金利息代理本身的性质（说明 rf 现金 Sharpe 的不可比性）
rf_only_test = tf["rf"].to_numpy(float)
sh_rf_test = float(np.mean(rf_only_test) / np.std(rf_only_test, ddof=1) * np.sqrt(12))
rf_only_val = val_wf_raw["date"].map(rf_all)
sh_rf_val = float(np.mean(rf_only_val) / np.std(rf_only_val, ddof=1) * np.sqrt(12))
cash_rf_info = {
    "rf_annual_mean_pct_val": float(sample["long_rate"].reindex(val.index).mean()),
    "rf_annual_mean_pct_test": float(sample["long_rate"].reindex(test.index).mean()),
    "rf_proxy_monthly_vol_annualized_pct_test": float(np.std(rf_only_test, ddof=1) * np.sqrt(12) * 100),
    "rf_proxy_sharpe_test": sh_rf_test,
    "rf_proxy_sharpe_val": sh_rf_val,
}
log(f"现金计息代理（LongRate/1200）自身：test 年化均值 {cash_rf_info['rf_annual_mean_pct_test']:.2f}%、"
    f"年化波动 {cash_rf_info['rf_proxy_monthly_vol_annualized_pct_test']:.2f}%、Sharpe {sh_rf_test:.1f}；"
    f"val 年化均值 {cash_rf_info['rf_annual_mean_pct_val']:.2f}%、Sharpe {sh_rf_val:.1f}。"
    "→ 含息现金的高 Sharpe 部分是利率水平/低波动造成的，不能用于跨 regime 选规则。")
META_NOTES.append("含息现金口径的 Sharpe 受利率水平影响极大（1980–2002 长债均值约 8.2%，测试期约 3.0%），"
                  "仅作测试期报告口径，未用于任何验证集选参/选阈值。")

# ---- B4b-2: 超额收益目标（方向分类） ----
log("\n-- B4b 超额收益方向目标 r_{t+1} - LongRate/1200 --")
y_ex = ((sample["target_log"] - rf_all) > 0).astype(int)
flip_ex = (y_ex != sample["target_dir"])
log(f"超额方向 vs 价格方向翻转：全样本 {int(flip_ex.sum())}，val {int(flip_ex.reindex(val.index).sum())}，"
    f"test {int(flip_ex.reindex(test.index).sum())}")
sample_ex = sample.copy()
sample_ex["target_dir"] = y_ex
val_ex_raw = wf_predict(sample_ex, val, FULL_COLS, "classification", est_logit)
test_ex_raw = wf_predict(sample_ex, test, FULL_COLS, "classification", est_logit)

ex_metric_rows = []
for split_name, frame_wf, y_ex_full in [("val", val_wf_raw, y_ex), ("test", test_wf, y_ex)]:
    idx = pd.DatetimeIndex(frame_wf["date"])
    y_price = frame_wf["target_dir"].to_numpy(int)
    y_excess = y_ex_full.reindex(idx).to_numpy(int)
    for sig_name, prob in [("v1_price_dir_signal", frame_wf["pred"].to_numpy(float)),
                           ("excess_dir_signal", (val_ex_raw if split_name == "val" else test_ex_raw)["pred"].to_numpy(float))]:
        cls = (prob >= 0.5).astype(int)
        for y_name, y in [("price_dir", y_price), ("excess_dir", y_excess)]:
            cm = eval_classification(y, prob, 0.5)
            ex_metric_rows.append({
                "split": split_name, "signal": sig_name, "evaluated_on": y_name,
                "n": len(y), "base_rate": float(np.mean(y)),
                "Accuracy": cm["Accuracy"], "BalancedAccuracy": cm["BalancedAccuracy"],
                "AUC": cm["AUC"], "Brier": cm["Brier"], "PredUpRate": cm["PredUpRate"],
            })
b4_ex_cls = pd.DataFrame(ex_metric_rows)
# 信号一致性
idx_t = pd.DatetimeIndex(test_wf["date"])
idx_v = pd.DatetimeIndex(val_wf_raw["date"])
agree = {
    "test_agreement": float(np.mean((test_ex_raw["pred"].to_numpy() >= 0.5) == (test_wf["pred"].to_numpy() >= 0.5))),
    "val_agreement": float(np.mean((val_ex_raw["pred"].to_numpy() >= 0.5) == (val_wf_raw["pred"].to_numpy() >= 0.5))),
    "test_corr": float(np.corrcoef(test_ex_raw["pred"].to_numpy(), test_wf["pred"].to_numpy())[0, 1]),
    "val_corr": float(np.corrcoef(val_ex_raw["pred"].to_numpy(), val_wf_raw["pred"].to_numpy())[0, 1]),
}
log("\nB4b 超额目标分类指标：")
log(b4_ex_cls.round(3).to_string(index=False))
log(f"信号一致性：test agree {agree['test_agreement']:.3f} corr {agree['test_corr']:.3f}；"
    f"val agree {agree['val_agreement']:.3f} corr {agree['val_corr']:.3f}")

# 超额目标回测（val 与 test；含息列仅展示，不用于选规则）
ex_bt_rows = []
for split_name, frame_wf, ex_raw in [("val", val_wf_raw, val_ex_raw), ("test", test_wf, test_ex_raw)]:
    frame = attach_variant_cols(frame_wf)
    for sig_name, prob in [("v1_price_dir_signal", frame_wf["pred"].to_numpy(float)),
                           ("excess_dir_signal", ex_raw["pred"].to_numpy(float))]:
        w = (prob >= 0.5).astype(float)
        for cash_mode, rf_col in [("cash0", None), ("cash_rf", "rf")]:
            m = variant_metrics(frame, w, cost=SWITCH_COST, ret_col="target_simple", rf_col=rf_col)
            ex_bt_rows.append({
                "split": split_name, "signal": sig_name, "cash": cash_mode,
                "usable_for_selection": not (split_name == "val" and cash_mode == "cash_rf"),
                **{k: m[k] for k in ["CAGR", "Vol", "Sharpe", "MDD", "Calmar", "Exposure", "Turnover"]},
            })
b4_ex_bt = pd.DataFrame(ex_bt_rows)
save_df(b4_ex_cls, TRACK, "b4_excess_target_classification.csv")
save_df(b4_ex_bt, TRACK, "b4_excess_target_backtest.csv")
log("\nB4b 超额目标回测（val 的 cash_rf 行不可用于选择：高利率期现金 Sharpe 失真）：")
log(b4_ex_bt.round(3).to_string(index=False))

# ---- B4c: 简单收益 vs 对数收益 ----
log("\n-- B4c 简单收益 vs 对数收益（v1 9 个回归配置，测试期）--")
reg = pw[pw.task == "regression"].copy()
slog_rows = []
for (fs, model), g in reg.groupby(["feature_set", "model"]):
    g = g.sort_values("date")
    ml = eval_regression(g["target_log"], g["pred"])
    ms = eval_regression(g["target_simple"], g["pred"])
    slog_rows.append({
        "feature_set": fs, "model": model,
        "RMSE_log": ml["RMSE"], "RMSE_simple": ms["RMSE"],
        "R2_log": ml["R2"], "R2_simple": ms["R2"],
        "IC_Spearman_log": ml["IC_Spearman"], "IC_Spearman_simple": ms["IC_Spearman"],
        "DA_log": ml["DA"], "DA_simple": ms["DA"],
    })
b4_slog = pd.DataFrame(slog_rows)
save_df(b4_slog, TRACK, "b4_simple_vs_log.csv")
rho_rmse = float(spearmanr(b4_slog["RMSE_log"], b4_slog["RMSE_simple"])[0])
rho_r2 = float(spearmanr(b4_slog["R2_log"], b4_slog["R2_simple"])[0])
log(f"简单 vs 对数：RMSE 排序相关 {rho_rmse:.3f}，R2 排序相关 {rho_r2:.3f}；结论（配置排序/IC 符号）基本不变。")
log(b4_slog.round(4).to_string(index=False))

# ---- B4d: 价格扩展段 2023-07–2026-07（37 个可评估月，price-only） ----
log("\n-- B4d 价格扩展段 2023-07–2026-07（37 月，price-only）--")
pf = get_price_frame(feat)
PRICE_COLS = FEATURE_GROUPS["price"]
ext_pf = pf.loc["2023-07-01":"2026-07-01"]
train_pf = pf.loc["1881-01-01":"2023-06-01"]
log(f"price frame: {pf.index.min():%Y-%m}–{pf.index.max():%Y-%m} ({len(pf)} 月)；"
    f"扩展段 {ext_pf.index.min():%Y-%m}–{ext_pf.index.max():%Y-%m} ({len(ext_pf)} 月)，"
    f"上涨月占比 {ext_pf['target_dir'].mean()*100:.1f}%")

# v1 扩展复现核对
v1_ext_pred = pd.read_csv(RES_DIR / "extension_predictions.csv", parse_dates=["date"])
ext_windows = {
    "37m_2023-07_2026-07": (ext_pf["target_dir"].index >= pd.Timestamp("2023-07-01")),
    "34m_2023-10_2026-07": (ext_pf["target_dir"].index >= pd.Timestamp("2023-10-01")),
}
log("2023-07..09 三个月价格收益: " +
    ", ".join(f"{d:%Y-%m}={r*100:+.2f}%" for d, r in ext_pf.loc["2023-07-01":"2023-09-01", "target_simple"].items()))
ext_rows = []
ext_pred_parts = []


def extension_window_row(entity, fit_mode, model, window_name, frame: pd.DataFrame, cost: float = SWITCH_COST):
    """frame: date, pred, pred_class, target_simple, target_dir."""
    cm = eval_classification(frame["target_dir"], frame["pred"], 0.5)
    pdf = pd.DataFrame({
        "date": frame["date"].to_numpy(), "pred": frame["pred"].to_numpy(),
        "pred_class": frame["pred_class"].to_numpy(),
        "target_log": frame["target_log"].to_numpy(),
        "target_simple": frame["target_simple"].to_numpy(),
        "target_dir": frame["target_dir"].to_numpy(),
    })
    m10 = bt_from_pred_series(pdf, threshold=0.5, cost=0.001)
    m0 = bt_from_pred_series(pdf, threshold=0.5, cost=0.0)
    m50 = bt_from_pred_series(pdf, threshold=0.5, cost=0.005)
    return {
        "entity": entity, "fit_mode": fit_mode, "model": model, "window": window_name,
        "n_months": len(frame), "Accuracy": cm["Accuracy"], "BalancedAccuracy": cm["BalancedAccuracy"],
        "AUC": cm["AUC"], "Brier": cm["Brier"], "PredUpRate": cm["PredUpRate"],
        "CAGR": m10["年化收益(CAGR)"], "Vol": m10["年化波动"], "Sharpe": m10["Sharpe"],
        "MDD": m10["最大回撤"], "Calmar": m10["Calmar"], "Exposure": m10["持仓比例"],
        "SwitchMonths": m10["换仓次数"],
        "Sharpe_0bp": m0["Sharpe"], "Sharpe_10bp": m10["Sharpe"], "Sharpe_50bp": m50["Sharpe"],
        "CAGR_10bp": m10["年化收益(CAGR)"], "MDD_10bp": m10["最大回撤"],
    }


# static（v1 风格：2023-06 前拟合一次）
static_preds = {}
for model_name in ["HistGBDT", "Logistic", "RandomForest"]:
    base, _ = model_specs("classification")[model_name]
    est = clone(base).set_params(**best_params[("classification", "price", model_name)])
    if "n_jobs" in est.get_params():
        est.set_params(n_jobs=1)  # 单线程保证逐位可复现
    est.fit(train_pf[PRICE_COLS], train_pf["target_dir"])
    prob = est.predict_proba(ext_pf[PRICE_COLS])[:, 1]
    static_preds[model_name] = pd.DataFrame({
        "date": ext_pf.index, "pred": prob, "pred_class": (prob >= 0.5).astype(int),
        "target_log": ext_pf["target_log"].to_numpy(),
        "target_simple": ext_pf["target_simple"].to_numpy(),
        "target_dir": ext_pf["target_dir"].to_numpy(),
    })
# v1 复现核对（HistGBDT static 34m vs outputs/results/extension_predictions.csv）
_h = static_preds["HistGBDT"].set_index("date")
_v1 = v1_ext_pred.set_index("date")
_common = _h.index.intersection(_v1.index)
repro_ext_diff = float(np.max(np.abs(_h.loc[_common, "pred"].to_numpy() - _v1.loc[_common, "pred"].to_numpy())))
log(f"v1 扩展段 34m HistGBDT 复现：max|Δp| = {repro_ext_diff:.2e}")

for model_name, pdf in static_preds.items():
    for wname, wmask in ext_windows.items():
        sub = pdf[wmask].reset_index(drop=True)
        ext_rows.append(extension_window_row(model_name, "static_train_to_2023-06", model_name, wname, sub))

# WF（年度扩展重训，更接近测试期部署）
wf_ext_parts = {m: [] for m in ["HistGBDT", "Logistic"]}
for year in sorted(ext_pf.index.year.unique()):
    ey = ext_pf[ext_pf.index.year == year]
    first = ey.index.min()
    fit_df = pf.loc[: first - pd.DateOffset(months=1)]
    for model_name in ["HistGBDT", "Logistic"]:
        base, _ = model_specs("classification")[model_name]
        est = clone(base).set_params(**best_params[("classification", "price", model_name)])
        est.fit(fit_df[PRICE_COLS], fit_df["target_dir"])
        prob = est.predict_proba(ey[PRICE_COLS])[:, 1]
        wf_ext_parts[model_name].append(pd.DataFrame({
            "date": ey.index, "pred": prob, "pred_class": (prob >= 0.5).astype(int),
            "target_log": ey["target_log"].to_numpy(),
            "target_simple": ey["target_simple"].to_numpy(),
            "target_dir": ey["target_dir"].to_numpy(),
        }))
wf_ext = {m: pd.concat(v, ignore_index=True).sort_values("date").reset_index(drop=True) for m, v in wf_ext_parts.items()}
for model_name, pdf in wf_ext.items():
    ext_rows.append(extension_window_row(model_name, "walkforward_yearly", model_name, "37m_2023-07_2026-07", pdf))

# B&H 基准窗口
for wname, (lo, hi) in {
    "37m_2023-07_2026-07": ("2023-07-01", "2026-07-01"),
    "34m_2023-10_2026-07": ("2023-10-01", "2026-07-01"),
}.items():
    sub = ext_pf.loc[lo:hi]
    m10 = bh_metrics(pd.DataFrame({
        "date": sub.index, "target_simple": sub["target_simple"].to_numpy(),
        "r_total": np.nan, "rf": np.nan,
    }), ret_col="target_simple")
    m0 = m10  # BH no cost
    ext_rows.append({
        "entity": "买入持有_BH", "fit_mode": "benchmark", "model": "BH", "window": wname,
        "n_months": len(sub), "Accuracy": np.nan, "BalancedAccuracy": np.nan, "AUC": np.nan,
        "Brier": np.nan, "PredUpRate": 1.0,
        "CAGR": m10["CAGR"], "Vol": m10["Vol"], "Sharpe": m10["Sharpe"], "MDD": m10["MDD"],
        "Calmar": m10["Calmar"], "Exposure": 1.0, "SwitchMonths": 0,
        "Sharpe_0bp": m10["Sharpe"], "Sharpe_10bp": m10["Sharpe"], "Sharpe_50bp": m10["Sharpe"],
        "CAGR_10bp": m10["CAGR"], "MDD_10bp": m10["MDD"],
    })

# predictions 落盘
for model_name, pdf in static_preds.items():
    p = pdf.copy()
    p.insert(0, "fit_mode", "static_train_to_2023-06")
    p.insert(0, "model", model_name)
    ext_pred_parts.append(p)
for model_name, pdf in wf_ext.items():
    p = pdf.copy()
    p.insert(0, "fit_mode", "walkforward_yearly")
    p.insert(0, "model", model_name)
    ext_pred_parts.append(p)
b4_ext_pred = pd.concat(ext_pred_parts, ignore_index=True)
b4_ext = pd.DataFrame(ext_rows)
save_df(b4_ext, TRACK, "b4_extension_summary.csv")
save_df(b4_ext_pred, TRACK, "b4_extension_predictions.csv")
log("\nB4d 扩展段结果：")
log(b4_ext[["entity", "fit_mode", "window", "n_months", "Accuracy", "AUC", "PredUpRate",
            "CAGR", "Vol", "Sharpe", "MDD", "Exposure", "SwitchMonths"]].round(3).to_string(index=False))

# ---- B4e: 3 个月期限方向（重叠样本，观察用） ----
log("\n-- B4e 3 个月期限方向（重叠样本，仅观察）--")
P_feat = feat["SP500"].astype(float)
fwd3 = np.log(P_feat.shift(-3) / P_feat)
y3 = (fwd3 > 0).astype(float)
y3[fwd3.isna()] = np.nan
sample3 = sample.copy()
sample3["target_dir"] = y3.reindex(sample.index)
val3 = wf_predict(sample3, val, FULL_COLS, "classification", est_logit)
test3 = wf_predict(sample3, test, FULL_COLS, "classification", est_logit)
h_rows = []
for split_name, base_wf, w3 in [("val", val_wf_raw, val3), ("test", test_wf, test3)]:
    idx = pd.DatetimeIndex(base_wf["date"])
    y1 = base_wf["target_dir"].to_numpy(int)
    y3s = y3.reindex(idx).to_numpy(int)
    for horizon_label, y in [("1m_dir", y1), ("3m_dir", y3s)]:
        # 每个第 3 个月子样本（近似非重叠）
        for sample_tag, mask in [("all_overlapping", np.ones(len(y), dtype=bool)),
                                 ("every_3rd_month", np.arange(len(y)) % 3 == 0)]:
            for model_label, prob in [("1m_trained_signal", base_wf["pred"].to_numpy(float)),
                                      ("3m_trained_signal", w3["pred"].to_numpy(float))]:
                cm = eval_classification(y[mask], prob[mask], 0.5)
                h_rows.append({
                    "split": split_name, "evaluated_target": horizon_label,
                    "sample": sample_tag, "n": int(mask.sum()),
                    "model_signal": model_label, "base_rate": float(np.mean(y[mask])),
                    "Accuracy": cm["Accuracy"], "BalancedAccuracy": cm["BalancedAccuracy"],
                    "AUC": cm["AUC"], "PredUpRate": cm["PredUpRate"],
                })
b4_h3 = pd.DataFrame(h_rows)
save_df(b4_h3, TRACK, "b4_horizon_3m.csv")
log(b4_h3.round(3).to_string(index=False))
log("注意：3 个月期限标签逐月重叠，有效独立样本约 257/3≈86；上表仅作扩展观察，不用于策略结论。")
META_NOTES.append("3 个月期限标签逐月重叠，有效样本约 86，且 3m 训练模型在测试期准确率低于永远看涨，仅作扩展观察。")

SECTION_TIMES["B4_conventions"] = round(time.time() - t_sec, 2)

# ===========================================================================
# B5 块 bootstrap
# ===========================================================================
log("\n" + "=" * 78)
log("B5 12 个月块 bootstrap（2000 次）")
log("=" * 78)
t_sec = time.time()

r_price = tf["target_simple"].to_numpy(float)
r_total = tf["r_total"].to_numpy(float)
rf_t = tf["rf"].to_numpy(float)


def sr_price(w, cost=SWITCH_COST):
    w = np.asarray(w, float)
    sw = np.abs(w - np.concatenate([[0.0], w[:-1]]))
    return w * r_price - cost * sw


def sr_total(w, cost=SWITCH_COST):
    w = np.asarray(w, float)
    sw = np.abs(w - np.concatenate([[0.0], w[:-1]]))
    return w * r_total - cost * sw


def sr_rf(w, cost=SWITCH_COST, ret=r_price, rf=rf_t):
    w = np.asarray(w, float)
    sw = np.abs(w - np.concatenate([[0.0], w[:-1]]))
    return rf + w * (ret - rf) - cost * sw


w_v1 = wmap_sizing["base_binary_0.5"]
w_tier_wf = wmap_sizing[sel_b1["all_valWF_Sharpe"]]
w_tier_st = wmap_sizing[sel_b1["all_valST_Sharpe"]]
w_tier_st_cal = wmap_sizing[sel_b1["tier_valST_Calmar"]]
w_ramp_wf = wmap_sizing[sel_b1["ramp_valWF_Sharpe"]]
w_trend_half = wmap_ov["trend_half"]
w_trend_full = wmap_ov["trend_full"]
w_vt10 = wmap_ov["voltarget_0.10"]

SERIES = {
    "BH_price": r_price,
    "BH_total": r_total,
    "v1": sr_price(w_v1),
    "v1_total": sr_total(w_v1),
    "v1_rf": sr_rf(w_v1),
    "v1_total_rf": sr_rf(w_v1, ret=r_total),
    "tier_wf": sr_price(w_tier_wf),
    "tier_wf_total": sr_total(w_tier_wf),
    "tier_static": sr_price(w_tier_st),
    "tier_static_total": sr_total(w_tier_st),
    "tier_static_rf": sr_rf(w_tier_st),
    "tier_static_total_rf": sr_rf(w_tier_st, ret=r_total),
    "tier_static_calmar": sr_price(w_tier_st_cal),
    "ramp_wf": sr_price(w_ramp_wf),
    "trend_half": sr_price(w_trend_half),
    "trend_full": sr_price(w_trend_full),
    "voltarget_10": sr_price(w_vt10),
}

FULL_PAIRS = [
    ("v1 vs BH (price)", "v1", "BH_price"),
    ("tier_wf vs v1 (price)", "tier_wf", "v1"),
    ("tier_static vs v1 (price)", "tier_static", "v1"),
    ("tier_static_calmar vs v1 (price)", "tier_static_calmar", "v1"),
    ("tier_static vs BH (price)", "tier_static", "BH_price"),
    ("ramp_wf vs v1 (price)", "ramp_wf", "v1"),
    ("trend_half vs v1 (price)", "trend_half", "v1"),
    ("trend_full vs v1 (price)", "trend_full", "v1"),
    ("voltarget10 vs v1 (price)", "voltarget_10", "v1"),
    ("v1_total vs BH_total", "v1_total", "BH_total"),
    ("tier_wf_total vs v1_total", "tier_wf_total", "v1_total"),
    ("tier_static_total vs v1_total", "tier_static_total", "v1_total"),
    ("tier_static_total vs BH_total", "tier_static_total", "BH_total"),
    ("v1_rf vs BH (price)", "v1_rf", "BH_price"),
    ("tier_static_rf vs v1_rf", "tier_static_rf", "v1_rf"),
    ("v1_total_rf vs BH_total", "v1_total_rf", "BH_total"),
    ("tier_static_total_rf vs BH_total", "tier_static_total_rf", "BH_total"),
]

boot_rows = []
for label, a, b in FULL_PAIRS:
    res = block_bootstrap(SERIES[a], SERIES[b], n_boot=N_BOOT, block=BLOCK_LEN, seed=SEED)
    boot_rows.append({"scope": "full", "pair": label, "strategy_a": a, "strategy_b": b, **res})
b5_full = pd.DataFrame(boot_rows)
save_df(b5_full, TRACK, "b5_bootstrap_full.csv")
log("\nB5 全测试期 bootstrap 结果：")
view = b5_full[["pair", "dSharpe", "dSharpe_CI_low", "dSharpe_CI_high", "dSharpe_p",
                 "dCAGR", "dCAGR_CI_low", "dCAGR_CI_high", "dMDD"]]
log(view.round(4).to_string(index=False))

# 子区间 bootstrap
masks_sp = {
    "P1_2002-02_2012-12": (tf["date"] <= "2012-12-01").to_numpy(),
    "P2_2013-01_2023-06": (tf["date"] >= "2013-01-01").to_numpy(),
}
SP_PAIRS = [
    ("v1 vs BH (price)", "v1", "BH_price"),
    ("tier_wf vs v1 (price)", "tier_wf", "v1"),
    ("tier_static vs v1 (price)", "tier_static", "v1"),
    ("tier_static_calmar vs v1 (price)", "tier_static_calmar", "v1"),
    ("tier_static vs BH (price)", "tier_static", "BH_price"),
    ("ramp_wf vs v1 (price)", "ramp_wf", "v1"),
    ("trend_half vs v1 (price)", "trend_half", "v1"),
    ("v1_total vs BH_total", "v1_total", "BH_total"),
    ("tier_static_total vs BH_total", "tier_static_total", "BH_total"),
]
sp_boot_rows = []
for pname, mask in masks_sp.items():
    for label, a, b in SP_PAIRS:
        res = block_bootstrap(SERIES[a][mask], SERIES[b][mask], n_boot=N_BOOT, block=BLOCK_LEN, seed=SEED)
        sp_boot_rows.append({"scope": pname, "pair": label, "strategy_a": a, "strategy_b": b, **res})
b5_sp = pd.DataFrame(sp_boot_rows)
save_df(b5_sp, TRACK, "b5_bootstrap_subperiods.csv")
log("\nB5 子区间 bootstrap：")
log(b5_sp[["scope", "pair", "dSharpe", "dSharpe_CI_low", "dSharpe_CI_high",
           "dCAGR", "dCAGR_CI_low", "dCAGR_CI_high"]].round(4).to_string(index=False))

# 块长敏感性
BLOCK_SENS_PAIRS = [
    ("v1 vs BH (price)", "v1", "BH_price"),
    ("tier_wf vs v1 (price)", "tier_wf", "v1"),
    ("tier_static vs v1 (price)", "tier_static", "v1"),
    ("trend_half vs v1 (price)", "trend_half", "v1"),
    ("v1_total vs BH_total", "v1_total", "BH_total"),
    ("tier_static_total vs BH_total", "tier_static_total", "BH_total"),
]
blk_rows = []
for L in [6, 12, 24]:
    for label, a, b in BLOCK_SENS_PAIRS:
        res = block_bootstrap(SERIES[a], SERIES[b], n_boot=N_BOOT, block=L, seed=SEED)
        blk_rows.append({"pair": label, "block_len": L, "dSharpe": res["dSharpe"],
                         "dSharpe_CI_low": res["dSharpe_CI_low"], "dSharpe_CI_high": res["dSharpe_CI_high"],
                         "dCAGR": res["dCAGR"], "dCAGR_CI_low": res["dCAGR_CI_low"],
                         "dCAGR_CI_high": res["dCAGR_CI_high"]})
b5_blk = pd.DataFrame(blk_rows)
save_df(b5_blk, TRACK, "b5_bootstrap_block_sensitivity.csv")
log("\nB5 块长敏感性：")
log(b5_blk.round(4).to_string(index=False))
log("说明：p 值为双侧 bootstrap 比例；MDD 为路径依赖指标，仅报告观测差，不报告 bootstrap 区间。")
SECTION_TIMES["B5_bootstrap"] = round(time.time() - t_sec, 2)

# ===========================================================================
# 元数据与落盘
# ===========================================================================
TOTAL_RUNTIME = round(time.time() - T0_ALL, 2)
SECTION_TIMES["total"] = TOTAL_RUNTIME

sel_provenance = {
    "criteria": "主口径=val_WF Sharpe（与测试期 walk-forward 部署一致）；敏感性=val_ST Sharpe（v1 验证集惯例）；同时报告 Calmar 选择结果；测试集不参与选择。",
    "sizing": sel_b1,
    "overlay": sel_b2,
    "note_on_test_diagnostics": "b1/b2 的 test_report_DIAGNOSTIC_ONLY 文件含全部候选项的测试集指标，仅用于敏感性/秩稳定性诊断；按测试集 Sharpe 挑规则属于测试集筛选，存在过拟合风险，不可直接采纳。",
}
meta = {
    "track": TRACK,
    "timestamp": datetime.now().isoformat(timespec="seconds"),
    "python": platform.python_version(),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "seed": SEED,
    "runtime_sec": TOTAL_RUNTIME,
    "section_runtime_sec": SECTION_TIMES,
    "data": {
        "main_sample": [str(sample.index.min().date()), str(sample.index.max().date()), len(sample)],
        "train": [str(train.index.min().date()), str(train.index.max().date()), len(train)],
        "val": [str(val.index.min().date()), str(val.index.max().date()), len(val)],
        "test": [str(test.index.min().date()), str(test.index.max().date()), len(test)],
        "test_up_rate": float(test["target_dir"].mean()),
        "price_frame": [str(pf.index.min().date()), str(pf.index.max().date()), len(pf)],
        "price_extension_37m": [str(ext_pf.index.min().date()), str(ext_pf.index.max().date()), len(ext_pf)],
    },
    "v1_reproduction": {
        "test_wf_max_abs_prob_diff": wf_repro_diff,
        "extension_34m_max_abs_prob_diff": repro_ext_diff,
        "base_test_metrics": _e1,
    },
    "selection_provenance": sel_provenance,
    "subperiod_definition": {
        "primary": {"P1": "2002-02–2012-12 (131m)", "P2": "2013-01–2023-06 (126m)"},
        "sensitivity": {"P1b": "2002-02–2011-12 (119m)", "P2b": "2012-01–2023-06 (138m)"},
        "note": "每个子区间独立从空仓开始（首月建仓计入一次成本）。",
    },
    "conventions": {
        "total_return": "r_total_t=(P_{t+1}+Dividend_t/12)/P_t-1，Dividend 为截至 t 的滚动 12m 股息；主样本内有效；忽略税费/再投资时点/股息增长。",
        "cash_rf": "现金月收益=LongRate_t/1200（10 年期利率代理，非真实短端利率）；含息现金 Sharpe 跨利率 regime 不可比，仅用于测试期报告。",
        "cash_rf_info": cash_rf_info,
        "excess_target": "target_dir_excess = 1[target_log - LongRate/1200 > 0]；val 与 test 利率 regime 差异大（见 cash_rf_info），信号行为不稳定。",
        "extension": "price-only 模型；static=2023-06 前拟合一次（v1 风格）；walkforward=按自然年扩展重训，2023-07..12 用 2023-06 前样本。",
        "horizon_3m": "3m 标签重叠，有效样本约 86，仅扩展观察。",
    },
    "notes": META_NOTES,
    "files": sorted([p.name for p in (ROOT / "experiments" / TRACK / "results").glob("*.csv")]),
}
save_json(meta, TRACK, "run_metadata.json")
log("\n" + "=" * 78)
log(f"完成：总用时 {TOTAL_RUNTIME}s；分节用时 {SECTION_TIMES}")
log(f"结果目录：experiments/{TRACK}/results/")
log("=" * 78)
