"""端到端流水线：数据 → 特征 → 调参 → 测试/walk-forward → 回测 → 图表 → 结果落盘。

运行方式（在项目根目录）：
    python -m src.pipeline
或：
    python src/run_pipeline.py
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.backtest import (
    build_strategy, buy_hold_summary, cost_sensitivity, rolling_hit_rate,
    strategy_summary,
)
from src.config import (
    COST_GRID, FEATURE_DESCRIPTIONS, FEATURE_GROUPS, FEATURE_LABELS,
    FEATURE_SET_LABELS, FEATURE_SETS, FIG_DIR, OUT_DIR, PALETTE, RES_DIR,
    SAMPLE_END, SAMPLE_START, SEED, SWITCH_COST,
)
from src.data import (
    build_features, clean_raw, data_dictionary, descriptive_stats, era_stats,
    feature_dictionary, feature_target_corr, get_main_sample, get_price_frame,
    load_raw, missing_ranges, split_sample, split_summary,
)
from src.modeling import (
    MODEL_LABELS, TARGETS, TASKS, clf_metrics, diebold_mariano, evaluate_predictions,
    linear_coefficients, mcnemar_test, model_specs, permutation_importance_table,
    reg_metrics, run_static, run_walk_forward, select_best_configs,
    tune_on_validation, validation_table, vif_table, wilson_ci,
)
from src import plotting


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------
def _save_df(df: pd.DataFrame, name: str):
    RES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES_DIR / name, index=False, encoding="utf-8-sig")


def _native(obj):
    if isinstance(obj, dict):
        return {str(k): _native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_native(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    return obj


# ---------------------------------------------------------------------------
# 1. 数据准备与描述统计
# ---------------------------------------------------------------------------
def prepare_data() -> dict:
    raw = load_raw()
    cleaned = clean_raw(raw)
    feat = build_features(cleaned)
    sample = get_main_sample(feat)
    train, val, test = split_sample(sample)
    price_frame = get_price_frame(feat)
    return {
        "raw": raw, "cleaned": cleaned, "feat": feat, "sample": sample,
        "train": train, "val": val, "test": test, "price_frame": price_frame,
    }


def save_eda_tables(ctx: dict) -> None:
    cleaned, feat, sample = ctx["cleaned"], ctx["feat"], ctx["sample"]
    tr, va, te = ctx["train"], ctx["val"], ctx["test"]

    _save_df(data_dictionary(cleaned), "data_dictionary.csv")
    _save_df(missing_ranges(cleaned), "missing_ranges.csv")
    _save_df(descriptive_stats(cleaned), "descriptive_stats_raw.csv")
    _save_df(era_stats(feat), "era_stats.csv")
    corr = feature_target_corr(sample)
    ctx["corr"] = corr
    _save_df(corr, "feature_target_corr.csv")
    _save_df(split_summary(tr, va, te), "split_summary.csv")
    _save_df(vif_table(sample), "vif.csv")

    # 特征字典
    _save_df(feature_dictionary(), "feature_dictionary.csv")


# ---------------------------------------------------------------------------
# 2. 建模
# ---------------------------------------------------------------------------
def run_modeling(ctx: dict, verbose: bool = True) -> dict:
    train, val, test, sample = ctx["train"], ctx["val"], ctx["test"], ctx["sample"]

    t0 = time.time()
    tune_df, best_params = tune_on_validation(train, val)
    if verbose:
        print(f"[建模] 验证集调参完成，用时 {time.time() - t0:.1f}s")
    _save_df(tune_df, "tuning_results.csv")
    _save_df(
        tune_df[tune_df["是否最优"]].drop(columns=["是否最优"]),
        "best_params.csv",
    )
    val_tab = validation_table(tune_df, train, val)
    _save_df(val_tab, "metrics_validation.csv")

    best_cfg = select_best_configs(tune_df)

    t0 = time.time()
    pred_static = run_static(sample, train, val, test, best_params)
    _save_df(pred_static, "predictions_static.csv")
    reg_s, clf_s = evaluate_predictions(pred_static, "regression"), evaluate_predictions(pred_static, "classification")
    _save_df(reg_s, "metrics_static_regression.csv")
    _save_df(clf_s, "metrics_static_classification.csv")
    if verbose:
        print(f"[建模] 静态测试完成，用时 {time.time() - t0:.1f}s")

    t0 = time.time()
    pred_wf = run_walk_forward(sample, train, val, test, best_params)
    _save_df(pred_wf, "predictions_walkforward.csv")
    reg_w, clf_w = evaluate_predictions(pred_wf, "regression"), evaluate_predictions(pred_wf, "classification")
    _save_df(reg_w, "metrics_wf_regression.csv")
    _save_df(clf_w, "metrics_wf_classification.csv")
    if verbose:
        print(f"[建模] walk-forward 完成，用时 {time.time() - t0:.1f}s")

    return {
        "tune_df": tune_df, "best_params": best_params, "best_cfg": best_cfg,
        "val_tab": val_tab,
        "pred_static": pred_static, "pred_wf": pred_wf,
        "reg_static": reg_s, "clf_static": clf_s,
        "reg_wf": reg_w, "clf_wf": clf_w,
    }


# ---------------------------------------------------------------------------
# 3. 回测、显著性与解释
# ---------------------------------------------------------------------------
def run_backtests(ctx: dict, m: dict) -> dict:
    pw, test = m["pred_wf"], ctx["test"]
    cfg_clf, cfg_reg = m["best_cfg"]["classification"], m["best_cfg"]["regression"]
    tr, va = ctx["train"], ctx["val"]

    label_clf = f"{FEATURE_SET_LABELS[cfg_clf['feature_set']]}·{MODEL_LABELS[cfg_clf['model']]}"
    label_reg = f"{FEATURE_SET_LABELS[cfg_reg['feature_set']]}·{MODEL_LABELS[cfg_reg['model']]}"

    sub_clf = pw[(pw.task == "classification") & (pw.feature_set == cfg_clf["feature_set"])
                 & (pw.model == cfg_clf["model"])].sort_values("date")
    sub_reg = pw[(pw.task == "regression") & (pw.feature_set == cfg_reg["feature_set"])
                 & (pw.model == cfg_reg["model"])].sort_values("date")
    sub_au = pw[(pw.task == "classification") & (pw.feature_set == "none")
                & (pw.model == "AlwaysUp")].sort_values("date")

    bt_clf = build_strategy(sub_clf, SWITCH_COST)
    bt_reg = build_strategy(sub_reg, SWITCH_COST)
    bt_au = build_strategy(sub_au, SWITCH_COST)
    bt_bh = build_strategy(sub_clf.assign(pred_class=1), cost=0.0)

    _save_df(bt_clf, "backtest_selected_clf.csv")
    _save_df(bt_reg, "backtest_selected_reg.csv")

    rows = []
    for name, note, strat, fn in [
        ("买入持有", "SP500 价格收益，同区间、无成本", bt_bh, buy_hold_summary),
        ("永远看涨", "分类基线，始终做多", bt_au, lambda s: strategy_summary(s, SWITCH_COST)),
        (f"最优分类：{label_clf}", "验证集 AUC 最优", bt_clf, lambda s: strategy_summary(s, SWITCH_COST)),
        (f"最优回归符号：{label_reg}", "验证集 RMSE 最优；预测>0 做多", bt_reg, lambda s: strategy_summary(s, SWITCH_COST)),
    ]:
        met = fn(strat)
        rows.append({"策略": name, "说明": note, **met})
    bt_summary = pd.DataFrame(rows)
    _save_df(bt_summary, "backtest_summary.csv")

    # 所有分类模型
    rows = []
    for (fs, model), g in pw[pw.task == "classification"].groupby(["feature_set", "model"]):
        strat = build_strategy(g.sort_values("date"), SWITCH_COST)
        met = strategy_summary(strat, SWITCH_COST)
        rows.append({"特征集": fs, "特征集中文": FEATURE_SET_LABELS[fs], "模型": model,
                     "模型中文": MODEL_LABELS[model], **met})
    bt_all_clf = pd.DataFrame(rows).sort_values(["特征集", "模型"])
    _save_df(bt_all_clf, "backtest_all_classifiers.csv")

    # 所有回归符号策略
    rows = []
    for (fs, model), g in pw[pw.task == "regression"].groupby(["feature_set", "model"]):
        strat = build_strategy(g.sort_values("date"), SWITCH_COST)
        met = strategy_summary(strat, SWITCH_COST)
        rows.append({"特征集": fs, "特征集中文": FEATURE_SET_LABELS[fs], "模型": model,
                     "模型中文": MODEL_LABELS[model], **met})
    bt_all_reg = pd.DataFrame(rows).sort_values(["特征集", "模型"])
    _save_df(bt_all_reg, "backtest_all_regression.csv")

    # 成本敏感性
    cs = cost_sensitivity(sub_clf)
    _save_df(cs, "cost_sensitivity.csv")

    # 滚动命中率
    hit = rolling_hit_rate(pw, sub_clf, sub_au, window=12)
    _save_df(hit, "rolling_hit_rate.csv")

    # 显著性检验（按日期对齐，避免索引错位）
    tests = []
    au_aligned = sub_au.set_index("date").reindex(sub_clf["date"])
    b, c, p = mcnemar_test(sub_clf["target_dir"].to_numpy(),
                           sub_clf["pred_class"].to_numpy(),
                           au_aligned["pred_class"].to_numpy())
    tests.append({
        "检验": "McNemar 检验", "对比": "最优分类 vs 永远看涨",
        "统计量": f"b={b}, c={c}", "p值": p,
        "结论": "方向命中率无显著差异" if p >= 0.05 else "方向命中率存在显著差异",
    })
    for base_name in ["Zero", "HistMean"]:
        g = pw[(pw.task == "regression") & (pw.feature_set == "none") & (pw.model == base_name)]
        g = g.sort_values("date").set_index("date").reindex(sub_reg["date"])
        stat, p = diebold_mariano(sub_reg["target_log"].to_numpy(),
                                  sub_reg["pred"].to_numpy(),
                                  g["pred"].to_numpy())
        tests.append({
            "检验": "Diebold–Mariano 检验（平方误差）",
            "对比": f"最优回归 vs {MODEL_LABELS[base_name]}",
            "统计量": f"DM={stat:.3f}", "p值": p,
            "结论": ("预测损失无显著差异" if p >= 0.05 else
                     ("模型平方误差显著更小" if stat < 0 else "模型平方误差显著更大")),
        })
    sig = pd.DataFrame(tests)
    _save_df(sig, "significance_tests.csv")

    # 准确率 Wilson 区间
    n = len(sub_clf)
    k = int((sub_clf["pred_class"].to_numpy() == sub_clf["target_dir"].to_numpy()).sum())
    lo, hi = wilson_ci(k, n)
    accuracy_ci = {"accuracy": k / n, "n": n, "wilson_low": lo, "wilson_high": hi}

    # 特征重要性与系数
    coef = pd.concat([linear_coefficients(tr, "regression"), linear_coefficients(tr, "classification")],
                     ignore_index=True)
    _save_df(coef, "linear_coefficients.csv")
    perm_rf = permutation_importance_table(
        tr, va, "classification", "full", "RandomForest",
        m["best_params"][("classification", "full", "RandomForest")],
    )
    _save_df(perm_rf, "permutation_importance_clf_rf_full.csv")
    perm_hgb = permutation_importance_table(
        tr, va, "regression", "full", "HistGBDT",
        m["best_params"][("regression", "full", "HistGBDT")],
    )
    _save_df(perm_hgb, "permutation_importance_reg_hgb_full.csv")

    return {
        "label_clf": label_clf, "label_reg": label_reg,
        "sub_clf": sub_clf, "sub_reg": sub_reg, "sub_au": sub_au,
        "bt_clf": bt_clf, "bt_reg": bt_reg, "bt_au": bt_au, "bt_bh": bt_bh,
        "bt_summary": bt_summary, "bt_all_clf": bt_all_clf, "bt_all_reg": bt_all_reg,
        "cost_sens": cs, "hit": hit, "sig": sig, "accuracy_ci": accuracy_ci,
        "coef": coef, "perm_rf": perm_rf, "perm_hgb": perm_hgb,
    }


# ---------------------------------------------------------------------------
# 4. 价格扩展段
# ---------------------------------------------------------------------------
def run_extension(ctx: dict, m: dict) -> dict:
    pf = ctx["price_frame"]
    train_pf = pf.loc["1881-01-01":"2023-06-01"]
    ext_pf = pf.loc["2023-10-01":"2026-07-01"]
    cols = FEATURE_SETS["price"]

    # 仅价格特征下验证集 AUC 最优的分类模型
    cand = m["tune_df"][
        (m["tune_df"]["任务"] == "分类") & (m["tune_df"]["特征集"] == "price") & (m["tune_df"]["是否最优"])
    ]
    row = cand.loc[cand["AUC"].idxmax()]
    model = row["模型"]
    params = m["best_params"][("classification", "price", model)]
    base, _ = model_specs("classification")[model]
    est = clone(base).set_params(**params)
    est.fit(train_pf[cols], train_pf["target_dir"])
    prob = est.predict_proba(ext_pf[cols])[:, 1]
    pred_class = (prob >= 0.5).astype(int)

    ext_pred = pd.DataFrame({
        "date": ext_pf.index, "pred": prob, "pred_class": pred_class,
        "target_log": ext_pf["target_log"].to_numpy(),
        "target_simple": ext_pf["target_simple"].to_numpy(),
        "target_dir": ext_pf["target_dir"].to_numpy(),
    })
    met = clf_metrics(ext_pred["target_dir"], ext_pred["pred"])
    label = f"{MODEL_LABELS[model]}（仅价格特征）"
    bt = build_strategy(ext_pred, SWITCH_COST)
    bh = buy_hold_summary(bt)
    sm = strategy_summary(bt, SWITCH_COST)

    ext_metrics = pd.DataFrame([{
        "模型": model, "模型中文": MODEL_LABELS[model], "特征集": "仅价格 (8)",
        "训练区间": "1881-01 – 2023-06", "评估区间": "2023-10 – 2026-07",
        "评估月数": len(ext_pred), **met,
    }])
    _save_df(ext_metrics, "extension_metrics.csv")
    _save_df(ext_pred, "extension_predictions.csv")
    _save_df(bt, "extension_backtest.csv")
    ext_summary = pd.DataFrame([
        {"策略": f"扩展段·{label}", **sm},
        {"策略": "扩展段·买入持有", **bh},
    ])
    _save_df(ext_summary, "extension_backtest_summary.csv")

    return {
        "ext_metrics": ext_metrics, "ext_pred": ext_pred, "ext_bt": bt,
        "ext_stats": met, "ext_label": label, "ext_summary": ext_summary,
    }


# ---------------------------------------------------------------------------
# 5. 图表
# ---------------------------------------------------------------------------
def make_figures(ctx: dict, m: dict, b: dict, ext: dict) -> list[str]:
    figs = []
    figs.append(plotting.plot_workflow())
    figs.append(plotting.plot_coverage(ctx["cleaned"]))
    figs.append(plotting.plot_history(ctx["feat"]))
    figs.append(plotting.plot_returns(ctx["feat"]))
    figs.append(plotting.plot_macro(ctx["feat"]))
    figs.append(plotting.plot_feature_corr(ctx["corr"]))
    figs.append(plotting.plot_split_timeline(ctx["train"], ctx["val"], ctx["test"]))
    figs.append(plotting.plot_model_comparison(
        m["clf_wf"], m["reg_wf"], ctx["test"]["target_dir"].mean()))
    figs.append(plotting.plot_backtest({
        "买入持有": (b["bt_bh"], PALETTE["blue"]),
        f"最优分类：{b['label_clf']}": (b["bt_clf"], PALETTE["orange"]),
        f"最优回归符号：{b['label_reg']}": (b["bt_reg"], PALETTE["aqua"]),
    }))
    figs.append(plotting.plot_hit_rate(b["hit"], f"最优分类：{b['label_clf']}"))
    figs.append(plotting.plot_classifier_diag(b["sub_clf"]))
    coef_clf = b["coef"][b["coef"]["任务"] == "分类"].copy()
    figs.append(plotting.plot_importance(coef_clf, b["perm_rf"]))
    figs.append(plotting.plot_extension(
        ctx["feat"], ext["ext_pred"], ext["ext_bt"], ext["ext_label"], ext["ext_stats"]))
    return [str(p.relative_to(ctx_root())) for p in figs]


def ctx_root():
    from src.config import ROOT
    return ROOT


# ---------------------------------------------------------------------------
# 6. 主流程
# ---------------------------------------------------------------------------
def run_all(verbose: bool = True) -> dict:
    t_start = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    ctx = prepare_data()
    save_eda_tables(ctx)
    if verbose:
        print(f"[数据] 主样本 {len(ctx['sample'])} 月；训练 {len(ctx['train'])} / 验证 {len(ctx['val'])} / 测试 {len(ctx['test'])}")

    m = run_modeling(ctx, verbose=verbose)
    b = run_backtests(ctx, m)
    ext = run_extension(ctx, m)
    figs = make_figures(ctx, m, b, ext)
    if verbose:
        print(f"[图表] 生成 {len(figs)} 张")

    meta = {
        "python": platform.python_version(),
        "seed": SEED,
        "raw_shape": list(ctx["raw"].shape),
        "cleaned_missing_cells": int(ctx["cleaned"].isna().sum().sum()),
        "sample_months": int(len(ctx["sample"])),
        "sample_start": SAMPLE_START[:7], "sample_end": SAMPLE_END[:7],
        "split": {
            "train": [ctx["train"].index.min().strftime("%Y-%m"), ctx["train"].index.max().strftime("%Y-%m"), len(ctx["train"])],
            "val": [ctx["val"].index.min().strftime("%Y-%m"), ctx["val"].index.max().strftime("%Y-%m"), len(ctx["val"])],
            "test": [ctx["test"].index.min().strftime("%Y-%m"), ctx["test"].index.max().strftime("%Y-%m"), len(ctx["test"])],
        },
        "test_up_rate": float(ctx["test"]["target_dir"].mean()),
        "train_up_rate": float(ctx["train"]["target_dir"].mean()),
        "val_up_rate": float(ctx["val"]["target_dir"].mean()),
        "best_cfg": m["best_cfg"],
        "accuracy_ci": b["accuracy_ci"],
        "backtest_selected_clf": b["bt_summary"].iloc[2].to_dict(),
        "backtest_buy_hold": b["bt_summary"].iloc[0].to_dict(),
        "extension": ext["ext_stats"],
        "extension_model": ext["ext_label"],
        "figures": figs,
        "runtime_sec": round(time.time() - t_start, 1),
        "package_versions": {
            "pandas": pd.__version__, "numpy": np.__version__,
        },
    }
    with open(RES_DIR / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(_native(meta), f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"[完成] 用时 {time.time() - t_start:.1f}s；结果目录 {RES_DIR}")
        print("\n== 验证集最优配置 ==")
        print(json.dumps(_native(m["best_cfg"]), ensure_ascii=False))
        print("\n== walk-forward 最优分类测试指标 ==")
        row = m["clf_wf"][(m["clf_wf"]["特征集"] == m["best_cfg"]["classification"]["feature_set"])
                          & (m["clf_wf"]["模型"] == m["best_cfg"]["classification"]["model"])]
        print(row[["Accuracy", "AUC", "BalancedAccuracy", "PredUpRate"]].round(3).to_string(index=False))
        print("\n== 回测摘要 ==")
        print(b["bt_summary"][["策略", "累计收益", "年化收益(CAGR)", "年化波动", "Sharpe",
                               "最大回撤", "Calmar", "持仓比例", "换仓次数"]].round(3).to_string(index=False))

    return {"ctx": ctx, "model": m, "backtest": b, "extension": ext, "figures": figs, "meta": meta}


if __name__ == "__main__":
    run_all(verbose=True)
