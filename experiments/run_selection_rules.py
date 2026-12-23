"""模型选择准则实验：用验证集不同指标选配置，观察测试期表现。
只用验证集选；测试集只报告。"""
import sys, ast, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "."); sys.path.insert(0, "experiments")
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from common import (load_base, save_df, fit_predict_val, eval_classification, eval_regression,
                    bt_from_pred_series, make_pred_frame, best_threshold_by, threshold_scan_with_bt)
from src.config import FEATURE_SETS, SWITCH_COST
from src.modeling import model_specs, model_specs as ms, reg_metrics, clf_metrics
from src.backtest import build_strategy, strategy_summary, buy_hold_summary

d = load_base(); train, val, test, pw = d["train"], d["val"], d["test"], d["pw"]
TASKS = {"回归": "regression", "分类": "classification"}
bp = pd.read_csv("outputs/results/best_params.csv")
best_params = {(TASKS[r["任务"]], r["特征集"], r["模型"]): ast.literal_eval(r["参数"]) for _, r in bp.iterrows()}

rows_c = []
for fs in FEATURE_SETS:
    for m in ["Logistic", "RandomForest", "HistGBDT"]:
        est, vp = fit_predict_val(train, val, FEATURE_SETS[fs], "classification",
                                  clone(model_specs("classification")[m][0]).set_params(**best_params[("classification", fs, m)]))
        vp = pd.Series(vp, index=val.index)
        tsub = pw[(pw.task == "classification") & (pw.feature_set == fs) & (pw.model == m)].sort_values("date")
        tp = pd.Series(tsub["pred"].to_numpy(), index=tsub["date"])
        # 验证集 0.5 回测
        vactual = val[["target_log", "target_simple", "target_dir"]]
        vpf = make_pred_frame(val.index, vp.to_numpy(), vactual, "classification", threshold=0.5)
        vbt = bt_from_pred_series(vpf, threshold=0.5)
        # 验证集 val-bacc 阈值
        t_bacc, _ = best_threshold_by(val["target_dir"], vp, "balanced_acc")
        vpf_b = make_pred_frame(val.index, vp.to_numpy(), vactual, "classification", threshold=t_bacc)
        vbt_b = bt_from_pred_series(vpf_b, threshold=t_bacc)
        # 测试集
        cm05 = eval_classification(tsub["target_dir"], tp.to_numpy(), threshold=0.5)
        tbt = bt_from_pred_series(tsub, threshold=0.5)
        row = {"特征集": fs, "模型": m,
               "val_AUC": roc_auc_score(val["target_dir"], vp),
               "val_Acc": accuracy_score(val["target_dir"], vp >= 0.5),
               "val_BAcc": balanced_accuracy_score(val["target_dir"], vp >= 0.5),
               "val_ThrBAcc": t_bacc,
               "val_Sharpe_0.5": vbt["Sharpe"], "val_CAGR_0.5": vbt["年化收益(CAGR)"], "val_MDD_0.5": vbt["最大回撤"],
               "val_BAccThr_ValAcc": accuracy_score(val["target_dir"], vp >= t_bacc),
               "val_BAccThr_ValBAcc": balanced_accuracy_score(val["target_dir"], vp >= t_bacc),
               "val_BAccThr_Sharpe": vbt_b["Sharpe"], "val_BAccThr_CAGR": vbt_b["年化收益(CAGR)"],
               "test_Acc_0.5": cm05["Accuracy"], "test_BAcc_0.5": cm05["BalancedAccuracy"], "test_AUC": cm05["AUC"],
               "test_Sharpe_0.5": tbt["Sharpe"], "test_CAGR_0.5": tbt["年化收益(CAGR)"], "test_MDD_0.5": tbt["最大回撤"],
               "test_PredUp_0.5": cm05["PredUpRate"]}
        # 用验证集选出的阈值应用到测试集
        cm_tb = eval_classification(tsub["target_dir"], tp.to_numpy(), threshold=t_bacc)
        tbt_b = bt_from_pred_series(tsub, threshold=t_bacc)
        row.update({"test_Acc_at_valBAccThr": cm_tb["Accuracy"], "test_BAcc_at_valBAccThr": cm_tb["BalancedAccuracy"],
                    "test_Sharpe_at_valBAccThr": tbt_b["Sharpe"], "test_CAGR_at_valBAccThr": tbt_b["年化收益(CAGR)"],
                    "test_MDD_at_valBAccThr": tbt_b["最大回撤"]})
        rows_c.append(row)
cf = pd.DataFrame(rows_c); save_df(cf, "core", "selection_rules_classification_table.csv")

rules = {
    "val_AUC (v1)": ("val_AUC", False),
    "val_Acc@0.5": ("val_Acc", False),
    "val_BAcc@0.5": ("val_BAcc", False),
    "val_Sharpe@0.5": ("val_Sharpe_0.5", False),
    "val_CAGR@0.5": ("val_CAGR_0.5", False),
    "val_Acc@BAccThr": ("val_BAccThr_ValAcc", False),
    "val_BAcc@BAccThr": ("val_BAccThr_ValBAcc", False),
    "val_Sharpe@BAccThr": ("val_BAccThr_Sharpe", False),
}
summary = []
for rule, (col, asc) in rules.items():
    r = cf.sort_values(col, ascending=asc).iloc[0]
    use_thr = "BAccThr" in rule
    summary.append({
        "规则": rule, "选中特征集": r["特征集"], "选中模型": r["模型"], "验证指标值": r[col],
        "val_thr": r["val_ThrBAcc"] if use_thr else 0.5,
        "test_Acc": r["test_Acc_at_valBAccThr"] if use_thr else r["test_Acc_0.5"],
        "test_BAcc": r["test_BAcc_at_valBAccThr"] if use_thr else r["test_BAcc_0.5"],
        "test_AUC": r["test_AUC"],
        "test_Sharpe": r["test_Sharpe_at_valBAccThr"] if use_thr else r["test_Sharpe_0.5"],
        "test_CAGR": r["test_CAGR_at_valBAccThr"] if use_thr else r["test_CAGR_0.5"],
        "test_MDD": r["test_MDD_at_valBAccThr"] if use_thr else r["test_MDD_0.5"],
    })
sdf = pd.DataFrame(summary); save_df(sdf, "core", "selection_rules_classification_summary.csv")
print("=== 分类：不同验证集选择准则 → 测试期结果 ===")
print(sdf.round(3).to_string(index=False))

# 回归：不同验证指标（val RMSE / R2 / IC / DA）选择 → 测试期表现（WF，0.5 阈值不适用）
rows_r = []
for fs in FEATURE_SETS:
    for m in ["Ridge", "RandomForest", "HistGBDT"]:
        est, vp = fit_predict_val(train, val, FEATURE_SETS[fs], "regression",
                                  clone(model_specs("regression")[m][0]).set_params(**best_params[("regression", fs, m)]))
        vm = reg_metrics(val["target_log"], vp)
        tsub = pw[(pw.task == "regression") & (pw.feature_set == fs) & (pw.model == m)].sort_values("date")
        tm = reg_metrics(tsub["target_log"], tsub["pred"])
        _tmp = tsub.copy(); _tmp["pred_class"] = (_tmp["pred"] > 0).astype(int)
        tbt = strategy_summary(build_strategy(_tmp, SWITCH_COST), SWITCH_COST)
        rows_r.append({"特征集": fs, "模型": m,
                       **{f"val_{k}": vm[k] for k in ["RMSE", "R2", "IC_Pearson", "IC_Spearman", "DA"]},
                       **{f"test_{k}": tm[k] for k in ["RMSE", "R2", "IC_Pearson", "IC_Spearman", "DA"]},
                       "test_Sharpe_sign": tbt["Sharpe"], "test_CAGR_sign": tbt["年化收益(CAGR)"], "test_MDD_sign": tbt["最大回撤"]})
rf = pd.DataFrame(rows_r); save_df(rf, "core", "selection_rules_regression_table.csv")
rrules = {"val_RMSE (v1)": ("val_RMSE", True), "val_R2": ("val_R2", False), "val_IC_Pearson": ("val_IC_Pearson", False),
          "val_IC_Spearman": ("val_IC_Spearman", False), "val_DA": ("val_DA", False)}
rsum = []
for rule, (col, asc) in rrules.items():
    r = rf.sort_values(col, ascending=asc).iloc[0]
    rsum.append({"规则": rule, "选中特征集": r["特征集"], "选中模型": r["模型"], "验证值": r[col],
                 "test_RMSE": r["test_RMSE"], "test_R2": r["test_R2"], "test_IC_Pearson": r["test_IC_Pearson"],
                 "test_IC_Spearman": r["test_IC_Spearman"], "test_DA": r["test_DA"],
                 "test_Sharpe_sign": r["test_Sharpe_sign"], "test_MDD_sign": r["test_MDD_sign"]})
rsdf = pd.DataFrame(rsum); save_df(rsdf, "core", "selection_rules_regression_summary.csv")
print("\n=== 回归：不同验证集选择准则 → 测试期结果 ===")
print(rsdf.round(3).to_string(index=False))
