"""v2 扩展流水线：在 v1 结果之上追加 full3 集成+阈值、price_macro/Huber、双口径回测与稳健性。"""
from __future__ import annotations

import json
import platform
import time

import numpy as np
import pandas as pd

from src.config import RES_DIR, ROOT
from src.data import build_features, clean_raw, get_main_sample, load_raw, split_sample
from src.plotting_v2 import plot_v2_backtest, plot_v2_regression, plot_v2_threshold
from src.v2_features import V2_FEATURE_SETS, build_v2_features, get_price_macro_sample, ma1_walkforward_forecast
from src.v2_modeling import (
    build_full3_ensemble, load_v1_outputs, run_v2_backtest, run_v2_regression,
    tune_v2_regression, _save_json,
)


def run_v2(verbose: bool = True) -> dict:
    t0 = time.time()
    v1 = load_v1_outputs()
    raw = load_raw()
    cleaned = clean_raw(raw)
    feat = build_features(cleaned)
    feat_v2 = build_v2_features(feat)
    sample = get_main_sample(feat)
    sample_v2 = get_price_macro_sample(sample, feat_v2)
    train, val, test = split_sample(sample)

    if verbose:
        print("[v2] 样本:", len(sample), "| price_macro:", len(sample_v2), "| price_macro 特征数:", len(V2_FEATURE_SETS["price_macro"]))

    t = time.time()
    tune_df, best = tune_v2_regression(sample_v2, train, val)
    if verbose:
        print(f"[v2] 回归候选调参完成 ({time.time() - t:.1f}s)")

    t = time.time()
    reg = run_v2_regression(sample, sample_v2, feat_v2, train, val, test, best, v1)
    if verbose:
        print(f"[v2] 回归候选静态/WF 完成 ({time.time() - t:.1f}s)")

    t = time.time()
    ens = build_full3_ensemble(sample, train, val, test, v1)
    bt = run_v2_backtest(sample, feat_v2, ens, None, v1, train, val, test)
    if verbose:
        print(f"[v2] 集成/阈值/回测完成 ({time.time() - t:.1f}s)")

    primary_thr = bt["primary_threshold"]
    figs = [
        str(plot_v2_threshold(bt["threshold_val"], bt["thresholds"]).relative_to(ROOT)),
        str(plot_v2_backtest(bt["dates"], bt["r_price"], bt["strategies"],
                             f"v2 主策略：full3@{primary_thr:.3f}").relative_to(ROOT)),
        str(plot_v2_regression(reg["metrics"]).relative_to(ROOT)),
    ]

    bt_sum = bt["summary"]
    row_primary = bt_sum[bt_sum["策略"].str.startswith("v2 主策略")].iloc[0]
    row_v1 = bt_sum[bt_sum["策略"].str.startswith("v1 基线")].iloc[0]
    row_bh = bt_sum[bt_sum["策略"] == "买入持有"].iloc[0]
    row_robust = bt_sum[bt_sum["策略"].str.startswith("v2 稳健下限")].iloc[0]
    conv = bt["conventions"]
    def conv_row(strategy, basis, cash):
        r = conv[(conv["策略"] == strategy) & (conv["收益口径"] == basis) & (conv["现金口径"] == cash)]
        return r.iloc[0].to_dict() if len(r) else {}

    meta = {
        "version": "v2.0",
        "python": platform.python_version(),
        "seed": 42,
        "sample_months": int(len(sample)),
        "price_macro_features": int(len(V2_FEATURE_SETS["price_macro"])),
        "primary_threshold_static_val_bacc": float(primary_thr),
        "threshold_choices": bt["thresholds"],
        "threshold_test_sensitivity": bt["threshold_test"].to_dict(orient="records"),
        "v2_primary_strategy": row_primary.to_dict(),
        "v2_robust_floor_full3_0.5": row_robust.to_dict(),
        "v1_baseline_strategy": row_v1.to_dict(),
        "buy_hold": row_bh.to_dict(),
        "v2_primary_conventions": {
            "price_cash0": conv_row(row_primary["策略"], "price", "0"),
            "price_rf": conv_row(row_primary["策略"], "price", "rf"),
            "total_cash0": conv_row(row_primary["策略"], "total", "0"),
            "total_rf": conv_row(row_primary["策略"], "total", "rf"),
        },
        "regression_primary_candidate": reg["primary"],
        "regression_metrics_summary": reg["metrics"][["候选", "名称", "val_RMSE", "val_R2", "val_IC_Spearman", "wf_test_RMSE", "wf_test_R2", "wf_test_IC_Pearson", "wf_test_IC_Spearman", "wf_test_DA"]].round(4).to_dict(orient="records"),
        "bootstrap": bt["bootstrap"].to_dict(orient="records"),
        "subperiods": bt["subperiods"].to_dict(orient="records"),
        "tier_check": {
            "valS_selected": bt["tier"][bt["tier"].get("valS_selected", False) == True].iloc[0].to_dict() if "valS_selected" in bt["tier"].columns else {},
            "valW_selected": bt["tier"][bt["tier"].get("valW_selected", False) == True].iloc[0].to_dict() if "valW_selected" in bt["tier"].columns else {},
            "family_mean_test_Sharpe": float(bt["tier"]["test_Sharpe"].mean()),
        },
        "figures": figs,
        "runtime_sec": round(time.time() - t0, 1),
        "package_versions": {"pandas": pd.__version__, "numpy": np.__version__},
    }
    _save_json(meta, "run_metadata_v2.json")
    if verbose:
        print(f"[v2] 完成，用时 {time.time() - t0:.1f}s")
        print("\n== v2 主策略 vs v1 ==")
        cols = ["策略", "Accuracy", "BalancedAccuracy", "AUC", "年化收益(CAGR)", "Sharpe", "最大回撤", "持仓比例", "换仓次数"]
        print(bt_sum[[c for c in cols if c in bt_sum.columns]].round(3).to_string(index=False))
        print("\n== 回归候选（val / WF test）==")
        print(reg["metrics"][["候选", "val_RMSE", "val_R2", "wf_test_RMSE", "wf_test_R2", "wf_test_IC_Pearson", "wf_test_IC_Spearman", "wf_test_DA"]].round(4).to_string(index=False))
        print("\n== v2 阈值选择 ==", bt["thresholds"])
        print("== v2 双口径 ==")
        print(conv[conv["策略"].str.startswith("v2 主策略")].round(3).to_string(index=False))
    return {"reg": reg, "bt": bt, "meta": meta, "figures": figs}


if __name__ == "__main__":
    run_v2(verbose=True)
