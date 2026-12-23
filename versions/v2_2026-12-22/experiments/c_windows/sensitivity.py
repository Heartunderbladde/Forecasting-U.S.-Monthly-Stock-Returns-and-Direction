"""补充敏感性（仅验证期）：滚动窗口 + 按训练样本量缩放正则化/迭代数。

动机
----
主实验按任务要求固定 v1 最优超参数。但 v1 的超参数是在扩展窗口（约 1197 个训练月）
上调的：当滚动窗口缩短到 24–60 年（288–720 月）时，固定正则化强度 / 树迭代数可能与
样本量不匹配，从而放大“滚动窗口更差”的结论。本脚本在**验证期 1980–2002**上检验：
若把有效的正则化/迭代预算按样本量 n 相对 v1 训练集 n0=1197 等比缩放，滚动窗口能否
翻身。规则在看结果前设定，不使用测试集：

* Ridge：alpha_eff = alpha_v1 * (n / 1197)      （SSE 随 n 线性缩放，保持惩罚/数据比例）
* Logistic：C_eff = C_v1 * (1197 / n)           （目标 C*Σloss + 0.5||w||²，保持数据/惩罚比例）
* HistGBDT：max_iter_eff = max(20, round(max_iter_v1 * n / 1197))，其余超参数固定

作为对照，同时列出主实验固定超参数（fixed_v1）的验证期结果。仅验证期，不报告测试集。
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np
import pandas as pd
from sklearn.base import clone

from common import load_base, save_df, save_json, EXP
from src.config import FEATURE_SETS, SEED
from src.modeling import TARGETS

import importlib.util

_spec = importlib.util.spec_from_file_location("cw_run", ROOT / "experiments" / "c_windows" / "run.py")
cw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cw)

TRACK = "c_windows"
N0 = 1197.0  # v1 训练集月数（1881-01–1980-09）
CFG_KEYS = list(cw.CONFIGS.keys())
WINDOWS = [None, 24, 36, 48, 60]


def main():
    t0 = time.perf_counter()
    d = load_base()
    sample = d["sample"]
    blocks = cw.make_blocks("annual", 1980, 2002)  # 仅验证期年份

    # 预热 HistGBDT
    warm, _ = cw.get_estimator("clf_full_HistGBDT")
    warm.fit(sample[FEATURE_SETS["full"]].iloc[:300], sample["target_dir"].iloc[:300])

    # 读取主实验固定超参数结果（验证期）
    main_path = EXP / TRACK / "results" / "comparison_val_test.csv"
    main = pd.read_csv(main_path)
    fixed_lookup = main.set_index("scheme_id")

    rows = []
    # ---- 固定超参数对照组（复制自主实验，保证完全一致） ----
    for cfg_key in CFG_KEYS:
        cfg = cw.CONFIGS[cfg_key]
        task = cfg["task"]
        keys = (["Accuracy", "BalancedAccuracy", "AUC", "Sharpe", "MaxDD"]
                if task == "classification" else ["RMSE", "R2", "IC_Spearman", "DA", "Sharpe"])
        _, params = cw.get_estimator(cfg_key)
        ptext = str(params)
        for w in WINDOWS:
            sid = cw.scheme_id(cfg_key, "base" if w is None else f"roll{w}")
            r = fixed_lookup.loc[sid]
            row = {
                "cfg_key": cfg_key, "config_label": cfg["label"], "task": task,
                "role": cfg["role"], "window_years": w, "scaling": "fixed_v1",
                "params_used": ptext, "n_fits": None, "fit_seconds": None,
            }
            for k in keys:
                row[f"val_{k}"] = float(r[f"val_{k}"])
            rows.append(row)

    # ---- 按样本量缩放超参数 ----
    for cfg_key in CFG_KEYS:
        cfg = cw.CONFIGS[cfg_key]
        task, fs, model = cfg["task"], cfg["fs"], cfg["model"]
        cols = FEATURE_SETS[fs]
        target = TARGETS[task]
        base_est, params = cw.get_estimator(cfg_key)
        keys = (["Accuracy", "BalancedAccuracy", "AUC", "Sharpe", "MaxDD"]
                if task == "classification" else ["RMSE", "R2", "IC_Spearman", "DA", "Sharpe"])
        for w in WINDOWS:
            t_cfg = time.perf_counter()
            parts, used_params, used_n = [], [], []
            for b in blocks:
                pr = sample.loc[b["block_start"]:b["block_end"]]
                fit_start = cw.fit_start_for(None, w, b["fit_end"], sample.index.min())
                fit = sample.loc[fit_start:b["fit_end"]]
                n = len(fit)
                pp = dict(params)
                scale = n / N0
                if model == "Ridge":
                    pp["model__alpha"] = float(params["model__alpha"] * scale)
                    used_params.append(f"alpha={pp['model__alpha']:.2f}")
                elif model == "Logistic":
                    pp["model__C"] = float(params["model__C"] / scale)
                    used_params.append(f"C={pp['model__C']:.3f}")
                else:
                    pp["max_iter"] = int(max(20, round(params["max_iter"] * scale)))
                    used_params.append(f"max_iter={pp['max_iter']}")
                used_n.append(n)
                est = clone(base_est).set_params(**pp)
                est.fit(fit[cols], fit[target])
                if task == "regression":
                    pred = est.predict(pr[cols])
                    pc = (pred > 0).astype(int)
                else:
                    pred = est.predict_proba(pr[cols])[:, 1]
                    pc = (pred >= 0.5).astype(int)
                parts.append(pd.DataFrame({
                    "date": pr.index, "pred": pred, "pred_class": pc,
                    "target_log": pr["target_log"].to_numpy(),
                    "target_simple": pr["target_simple"].to_numpy(),
                    "target_dir": pr["target_dir"].to_numpy().astype(int),
                }))
            pred = pd.concat(parts, ignore_index=True)
            m = cw.metrics_for(pred, task, cw.VAL_START, cw.VAL_END, f"{cfg_key}_scaled_{w}")
            row = {
                "cfg_key": cfg_key, "config_label": cfg["label"], "task": task,
                "role": cfg["role"], "window_years": w, "scaling": "n_scaled",
                "params_used": f"{used_params[0]} .. {used_params[-1]} (n={min(used_n)}..{max(used_n)})",
                "n_fits": len(parts), "fit_seconds": time.perf_counter() - t_cfg,
            }
            for k in keys:
                row[f"val_{k}"] = float(m[k])
            rows.append(row)

    sens = pd.DataFrame(rows)

    # 相对同配置“固定超参数扩展窗口基线”的主指标改进量 δ（>0 更好）
    for task, primary in [("classification", "AUC"), ("regression", "RMSE")]:
        mask = sens["task"] == task
        fixed_base = sens[(sens["scaling"] == "fixed_v1") & (sens["window_years"].isna())].set_index("cfg_key")[f"val_{primary}"]
        for idx in sens[mask].index:
            cfg_key = sens.at[idx, "cfg_key"]
            val = sens.at[idx, f"val_{primary}"]
            base = fixed_base.loc[cfg_key]
            sens.at[idx, "val_primary"] = val
            sens.at[idx, "val_d_primary_vs_fixed_base"] = (base - val) if primary == "RMSE" else (val - base)

    sens = sens.sort_values(["task", "cfg_key", "scaling", "window_years"], na_position="first").reset_index(drop=True)
    save_df(sens, TRACK, "sensitivity_scaled_hyperparams.csv")

    elapsed = time.perf_counter() - t0
    save_json({
        "script": "sensitivity.py", "track": TRACK,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seed": SEED, "val_period": ["1980-10", "2002-01"],
        "n0": N0,
        "rules": {
            "Ridge": "alpha_eff = alpha_v1 * n / 1197",
            "Logistic": "C_eff = C_v1 * 1197 / n",
            "HistGBDT": "max_iter_eff = max(20, round(max_iter_v1 * n / 1197)); 其余固定",
        },
        "note": "仅验证期；测试集未使用。fixed_v1 行复制自主实验 comparison_val_test.csv。",
        "elapsed_seconds": elapsed,
    }, TRACK, "sensitivity_metadata.json")

    # 控制台摘要
    pd.set_option("display.width", 240)
    for task, primary in [("classification", "AUC"), ("regression", "RMSE")]:
        print(f"\n=== {task} (val primary={primary}) ===")
        sub = sens[sens["task"] == task]
        cols = ["cfg_key", "scaling", "window_years", "val_primary", "val_d_primary_vs_fixed_base",
                "val_Accuracy", "val_AUC", "val_Sharpe", "val_RMSE", "val_R2", "val_IC_Spearman"]
        cols = [c for c in cols if c in sub.columns]
        print(sub[cols].round(4).to_string(index=False))
    print(f"\n[sensitivity] done in {elapsed:.1f}s -> {EXP / TRACK / 'results' / 'sensitivity_scaled_hyperparams.csv'}")


if __name__ == "__main__":
    main()
