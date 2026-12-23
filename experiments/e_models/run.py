"""Track e_models：扩展模型池、稳健损失、目标缩尾与概率校准。

严格约束
--------
* 只写 experiments/e_models/；复用 experiments/common.py。
* 所有超参数、特征集、阈值与校准器只在训练集/验证集（或验证期滚动预测）上选择；
  测试集（2002-02 至 2023-06，257 月）仅用于最终报告。
* 标准化器、目标标准化器与缩尾分位点均放在训练折内拟合，不接触验证/测试标签。

运行：在项目根目录执行
    python experiments/e_models/run.py
"""
from __future__ import annotations

import ast
import platform
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
sys.path.insert(0, "experiments")

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import (
    ElasticNet,
    HuberRegressor,
    Lasso,
    LogisticRegression,
    Ridge,
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from common import (
    best_threshold_by,
    bt_from_pred_series,
    eval_classification,
    eval_regression,
    fit_predict_val,
    load_base,
    make_pred_frame,
    save_df,
    save_json,
    wf_predict,
)
from src.config import FEATURE_SETS, SEED, SWITCH_COST
from src.modeling import (
    clf_metrics,
    diebold_mariano,
    mcnemar_test,
    model_specs,
    reg_metrics,
)

T0 = time.perf_counter()
TRACK = "e_models"
FS = {"price": FEATURE_SETS["price"], "full": FEATURE_SETS["full"]}
TASKS = {"回归": "regression", "分类": "classification"}

d = load_base()
sample, train, val, test = d["sample"], d["train"], d["val"], d["test"]
pw, ps, meta = d["pw"], d["ps"], d["meta"]
y_val_reg = val["target_log"].to_numpy()
y_val_clf = val["target_dir"].to_numpy().astype(int)

bp = pd.read_csv("outputs/results/best_params.csv")
V1_PARAMS = {
    (TASKS[r["任务"]], r["特征集"], r["模型"]): ast.literal_eval(r["参数"])
    for _, r in bp.iterrows()
}


def v1_est(task: str, fs: str, model: str):
    base, _ = model_specs(task)[model]
    return clone(base).set_params(**V1_PARAMS[(task, fs, model)])


# ===========================================================================
# 1. 候选模型池与小网格（全部只在训练集拟合、验证集评估）
# ===========================================================================
def reg_specs():
    def ttr(est):
        return TransformedTargetRegressor(regressor=est, transformer=StandardScaler())

    return {
        "ElasticNet": (
            Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(max_iter=20000, random_state=SEED))]),
            {"model__alpha": [0.001, 0.01, 0.03, 0.1, 0.3, 1.0], "model__l1_ratio": [0.1, 0.5, 0.9]},
        ),
        "Lasso": (
            Pipeline([("scaler", StandardScaler()), ("model", Lasso(max_iter=20000, random_state=SEED))]),
            {"model__alpha": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03]},
        ),
        "Huber": (
            Pipeline([("scaler", StandardScaler()), ("model", HuberRegressor(max_iter=2000))]),
            {"model__alpha": [1e-4, 0.1, 1.0, 10.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0],
             "model__epsilon": [1.35, 1.5]},
        ),
        "ExtraTrees": (
            ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=-1),
            {"max_depth": [4, 8, None], "min_samples_leaf": [5, 15, 30]},
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(n_estimators=200, random_state=SEED),
            {"learning_rate": [0.03, 0.05, 0.1], "max_depth": [2, 3],
             "min_samples_leaf": [10, 20, 30], "n_estimators": [100, 200]},
        ),
        "AdaBoost": (
            AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=2, random_state=SEED),
                              n_estimators=200, random_state=SEED),
            {"learning_rate": [0.05, 0.1, 0.5], "loss": ["linear", "square"]},
        ),
        "MLP": (
            ttr(Pipeline([("scaler", StandardScaler()),
                          ("model", MLPRegressor(max_iter=2000, early_stopping=True, n_iter_no_change=20,
                                                 random_state=SEED))])),
            {"regressor__model__hidden_layer_sizes": [(16,), (32, 16)],
             "regressor__model__alpha": [0.1, 1.0, 10.0]},
        ),
        "SVR": (
            ttr(Pipeline([("scaler", StandardScaler()), ("model", SVR(kernel="rbf"))])),
            {"regressor__model__C": [0.5, 1.0, 2.0, 5.0],
             "regressor__model__epsilon": [0.1, 0.2, 0.3],
             "regressor__model__gamma": ["scale", 0.003, 0.005, 0.01]},
        ),
        "KNN": (
            Pipeline([("scaler", StandardScaler()), ("model", KNeighborsRegressor())]),
            {"model__n_neighbors": [50, 100, 200], "model__weights": ["uniform", "distance"]},
        ),
    }


def clf_specs():
    return {
        "LogisticL1": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", LogisticRegression(l1_ratio=1.0, solver="liblinear", max_iter=3000,
                                                   random_state=SEED))]),
            {"model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "LogisticENet": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", LogisticRegression(l1_ratio=0.5, solver="saga", max_iter=5000, tol=1e-3,
                                                   random_state=SEED))]),
            {"model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "ExtraTrees": (
            ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
            {"max_depth": [4, 8, None], "min_samples_leaf": [5, 15, 30]},
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(n_estimators=200, random_state=SEED),
            {"learning_rate": [0.03, 0.05, 0.1], "max_depth": [2, 3], "min_samples_leaf": [10, 20, 30]},
        ),
        "AdaBoost": (
            AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
                               n_estimators=200, random_state=SEED),
            {"learning_rate": [0.05, 0.1, 0.5], "estimator__max_depth": [1, 2]},
        ),
        "MLP": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", MLPClassifier(max_iter=2000, early_stopping=True, n_iter_no_change=20,
                                              random_state=SEED))]),
            {"model__hidden_layer_sizes": [(16,), (32, 16)], "model__alpha": [0.1, 1.0, 10.0]},
        ),
        "KNN": (
            Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())]),
            {"model__n_neighbors": [25, 50, 75, 100, 150, 200, 300],
             "model__weights": ["uniform", "distance"]},
        ),
        "SVC": (
            Pipeline([("scaler", StandardScaler()), ("model", SVC(probability=True, random_state=SEED))]),
            {"model__C": [0.01, 0.1, 1.0], "model__gamma": ["scale", 0.005, 0.01, 0.02]},
        ),
    }


class WinsorizedTargetRegressor(BaseEstimator, RegressorMixin):
    """训练折内对 y 缩尾，再用给定回归器拟合；预测仍为原始尺度。"""

    def __init__(self, estimator=None, mode="none", lower=0.01, upper=0.99, sigma=2.5):
        self.estimator = estimator
        self.mode = mode
        self.lower = lower
        self.upper = upper
        self.sigma = sigma

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        if self.mode == "pct":
            lo, hi = np.quantile(y, [self.lower, self.upper])
        elif self.mode == "sigma":
            mu, sd = float(np.mean(y)), float(np.std(y, ddof=1))
            lo, hi = mu - self.sigma * sd, mu + self.sigma * sd
        else:
            lo, hi = -np.inf, np.inf
        self.lo_, self.hi_ = float(lo), float(hi)
        self.n_clipped_ = int(np.sum((y < self.lo_) | (y > self.hi_)))
        self.n_train_ = int(len(y))
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, np.clip(y, self.lo_, self.hi_))
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


def screen_candidates(task: str, specs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """训练集拟合、验证集小网格筛选；返回 (全部网格结果, 每模型/特征集最优行)。"""
    grid_rows, best_rows = [], []
    for fs_name in ["price", "full"]:
        cols = FS[fs_name]
        Xtr, Xva = train[cols], val[cols]
        if task == "regression":
            ytr, yva = train["target_log"], val["target_log"]
        else:
            ytr, yva = train["target_dir"], val["target_dir"]
        for model_name, (base, grid) in specs.items():
            t0 = time.perf_counter()
            best = None
            combos = list(ParameterGrid(grid))
            for params in combos:
                est = clone(base).set_params(**params)
                est.fit(Xtr, ytr)
                if task == "regression":
                    pred = est.predict(Xva)
                    m = reg_metrics(yva, pred)
                    score = -m["RMSE"]
                    key = "RMSE"
                else:
                    prob = est.predict_proba(Xva)[:, 1]
                    m = clf_metrics(yva, prob)
                    score = m["AUC"]
                    key = "AUC"
                row = {"task": task, "feature_set": fs_name, "model": model_name,
                       "params": str(params), **m}
                grid_rows.append(row)
                if best is None or score > best[0]:
                    best = (score, params, m)
            dt = time.perf_counter() - t0
            best_row = {"task": task, "feature_set": fs_name, "model": model_name,
                        "params": str(best[1]), "n_grid": len(combos),
                        "screen_time_s": round(dt, 2), **best[2]}
            best_rows.append(best_row)
            print(f"[screen] {task:12s} {fs_name:5s} {model_name:16s} {key}={best[2][key]:.5f} "
                  f"time={dt:5.1f}s params={best[1]}", flush=True)
    return pd.DataFrame(grid_rows), pd.DataFrame(best_rows)


# ===========================================================================
# 2. 运行验证集筛选
# ===========================================================================
specs_reg, specs_clf = reg_specs(), clf_specs()
val_grid_reg, val_best_reg = screen_candidates("regression", specs_reg)
val_grid_clf, val_best_clf = screen_candidates("classification", specs_clf)
val_grid = pd.concat([val_grid_reg, val_grid_clf], ignore_index=True)
val_best = pd.concat([val_best_reg, val_best_clf], ignore_index=True)
val_best_reg = val_best_reg.sort_values("RMSE").reset_index(drop=True)
val_best_clf = val_best_clf.sort_values("AUC", ascending=False).reset_index(drop=True)
save_df(val_grid, TRACK, "val_grid_results.csv")
save_df(val_best, TRACK, "val_best_by_model.csv")

TOP_N = 3
top_reg = val_best_reg.head(TOP_N).copy()
top_clf = val_best_clf.head(TOP_N).copy()
print("\n[select] 回归验证集 top3（按 val RMSE）：")
print(top_reg[["feature_set", "model", "params", "RMSE", "R2", "IC_Spearman", "DA"]].round(5).to_string(index=False))
print("\n[select] 分类验证集 top3（按 val AUC）：")
print(top_clf[["feature_set", "model", "params", "AUC", "Accuracy", "BalancedAccuracy", "Brier"]].round(5).to_string(index=False))

# ---------------------------------------------------------------------------
# 2.1 统一的模型池表结构
# ---------------------------------------------------------------------------
POOL_COLS = [
    "task", "feature_set", "model", "params", "row_type", "selected_by_val", "wf_tested",
    "val_RMSE", "val_MAE", "val_R2", "val_IC_Pearson", "val_IC_Spearman", "val_DA",
    "val_Accuracy", "val_BalancedAccuracy", "val_AUC", "val_Brier", "val_PredUpRate",
    "val_screen_time_s",
    "wf_RMSE", "wf_R2", "wf_IC_Pearson", "wf_IC_Spearman", "wf_DA",
    "wf_Accuracy", "wf_BalancedAccuracy", "wf_AUC", "wf_Brier", "wf_PredUpRate",
    "wf_CAGR", "wf_Sharpe", "wf_MaxDD", "wf_exposure", "wf_switches", "wf_time_s",
    "verdict", "notes",
]
REG_VAL_KEYS = ["RMSE", "MAE", "R2", "IC_Pearson", "IC_Spearman", "DA"]
CLF_VAL_KEYS = ["Accuracy", "BalancedAccuracy", "AUC", "Brier", "PredUpRate"]


def _bt_fields(bt: dict | None) -> dict:
    if not bt:
        return {}
    return {
        "wf_CAGR": bt["年化收益(CAGR)"], "wf_Sharpe": bt["Sharpe"],
        "wf_MaxDD": bt["最大回撤"], "wf_exposure": bt["持仓比例"],
        "wf_switches": bt["换仓次数"],
    }


def pool_row(task, fs, model, params, row_type, selected, wf_tested, val_m, val_time,
             wf_m=None, wf_bt=None, wf_time=None, verdict="", notes=""):
    row = {c: np.nan for c in POOL_COLS}
    row.update({"task": task, "feature_set": fs, "model": model, "params": params,
                "row_type": row_type, "selected_by_val": bool(selected),
                "wf_tested": bool(wf_tested), "val_screen_time_s": val_time,
                "verdict": verdict, "notes": notes})
    for k in REG_VAL_KEYS + CLF_VAL_KEYS:
        if k in val_m:
            row[f"val_{k}"] = val_m[k]
    if wf_m is not None:
        for k in REG_VAL_KEYS + CLF_VAL_KEYS:
            if k in wf_m:
                row[f"wf_{k}"] = wf_m[k]
    if wf_bt is not None:
        row.update(_bt_fields(wf_bt))
    if wf_time is not None:
        row["wf_time_s"] = wf_time
    return row


# ---------------------------------------------------------------------------
# 2.2 参考配置（v1 验证集最优 / v1 WF 最优）与 walk-forward
# ---------------------------------------------------------------------------
wf_reg_preds, wf_clf_preds = {}, {}
pool_rows = []
ref_rows_meta = [
    ("regression", "price", "HistGBDT", "v1_ref_HistGBDT_price", True,
     "v1 验证集最优回归（val RMSE 0.03300；v1 报告 WF RMSE 0.03927）"),
    ("regression", "price", "Ridge", "v1_ref_Ridge_price", True,
     "v1 WF 测试集最优回归（val RMSE 0.03353；v1 报告 WF RMSE 0.03772）"),
    ("classification", "full", "Logistic", "v1_ref_Logistic_full", True,
     "v1 验证集最优分类（val AUC 0.61045；概率校准基准）"),
]
ref_val_probs = {}
for task, fs, model, key, sel, note in ref_rows_meta:
    est = v1_est(task, fs, model)
    t0 = time.perf_counter()
    _, vpred = fit_predict_val(train, val, FS[fs], task, est)
    val_time = time.perf_counter() - t0
    if task == "regression":
        vm = reg_metrics(val["target_log"], vpred)
    else:
        vm = clf_metrics(val["target_dir"], vpred)
        ref_val_probs[key] = pd.Series(vpred, index=val.index)
    t0 = time.perf_counter()
    pf = wf_predict(sample, test, FS[fs], task, est)
    wf_time = time.perf_counter() - t0
    if task == "regression":
        wm = eval_regression(pf["target_log"], pf["pred"])
        bt = bt_from_pred_series(pf, threshold=1e-12)
        wf_reg_preds[key] = pf
    else:
        wm = eval_classification(pf["target_dir"], pf["pred"], threshold=0.5)
        bt = bt_from_pred_series(pf, threshold=0.5)
        wf_clf_preds[key] = pf
    pool_rows.append(pool_row(task, fs, model, str(V1_PARAMS[(task, fs, model)]),
                              "v1_reference", sel, True, vm, val_time, wm, bt, wf_time,
                              verdict="v1_baseline", notes=note))
    print(f"[ref] {key:26s} val_time={val_time:.2f}s wf_time={wf_time:.1f}s "
          f"val={'RMSE %.5f' % vm['RMSE'] if task == 'regression' else 'AUC %.5f' % vm['AUC']} "
          f"wf={'RMSE %.5f R2 %.4f ICs %.3f' % (wm['RMSE'], wm['R2'], wm['IC_Spearman']) if task == 'regression' else 'Acc %.4f BAcc %.4f AUC %.4f Sharpe %.3f' % (wm['Accuracy'], wm['BalancedAccuracy'], wm['AUC'], bt['Sharpe'])}",
          flush=True)

# 与 v1 落盘结果做一致性校验
sanity = []
wf_reg_v1 = pd.read_csv("outputs/results/metrics_wf_regression.csv")
wf_clf_v1 = pd.read_csv("outputs/results/metrics_wf_classification.csv")
for key, fs, model, source, keys in [
    ("v1_ref_HistGBDT_price", "price", "HistGBDT", wf_reg_v1, ["RMSE", "R2", "IC_Spearman", "DA"]),
    ("v1_ref_Ridge_price", "price", "Ridge", wf_reg_v1, ["RMSE", "R2", "IC_Spearman", "DA"]),
    ("v1_ref_Logistic_full", "full", "Logistic", wf_clf_v1, ["Accuracy", "BalancedAccuracy", "AUC", "Brier"]),
]:
    row = source[(source["特征集"] == fs) & (source["模型"] == model)].iloc[0]
    if key in wf_reg_preds:
        pf = wf_reg_preds[key]
        got = reg_metrics(pf["target_log"], pf["pred"])
    else:
        pf = wf_clf_preds[key]
        got = clf_metrics(pf["target_dir"], pf["pred"])
    for k in keys:
        diff = float(abs(got[k] - row[k]))
        sanity.append({"key": key, "metric": k, "ours": got[k], "v1_output": row[k], "abs_diff": diff})
        assert diff < 1e-8, f"sanity mismatch {key} {k}: {got[k]} vs {row[k]}"
# 测试概率与 v1 predictions_walkforward.csv 对齐校验
pw_sub = pw[(pw["task"] == "classification") & (pw["feature_set"] == "full") & (pw["model"] == "Logistic")].sort_values("date")
max_prob_diff = float(np.max(np.abs(wf_clf_preds["v1_ref_Logistic_full"]["pred"].to_numpy() - pw_sub["pred"].to_numpy())))
assert max_prob_diff < 1e-10, f"WF logistic probs differ from v1: {max_prob_diff}"
print(f"[sanity] v1 WF metrics exact match; max logistic prob diff vs v1 = {max_prob_diff:.2e}")

# ---------------------------------------------------------------------------
# 2.3 验证集 top3 候选的 walk-forward 测试
# ---------------------------------------------------------------------------
top_reg_keys, top_clf_keys = [], []
for _, r in top_reg.iterrows():
    key = f"{r['model']}_{r['feature_set']}"
    top_reg_keys.append(key)
    base, _ = specs_reg[r["model"]]
    est = clone(base).set_params(**ast.literal_eval(r["params"]))
    t0 = time.perf_counter()
    pf = wf_predict(sample, test, FS[r["feature_set"]], "regression", est)
    wf_time = time.perf_counter() - t0
    wm = eval_regression(pf["target_log"], pf["pred"])
    bt = bt_from_pred_series(pf, threshold=1e-12)
    wf_reg_preds[key] = pf
    vrow = val_best_reg[(val_best_reg["feature_set"] == r["feature_set"]) & (val_best_reg["model"] == r["model"])].iloc[0]
    vm = {k: vrow[k] for k in REG_VAL_KEYS}
    print(f"[wf-reg] {key:24s} time={wf_time:5.1f}s RMSE={wm['RMSE']:.5f} R2={wm['R2']:.4f} "
          f"ICp={wm['IC_Pearson']:.3f} ICs={wm['IC_Spearman']:.3f} DA={wm['DA']:.3f} "
          f"Sharpe={bt['Sharpe']:.3f} MDD={bt['最大回撤']:.3f}", flush=True)
    pool_rows.append(pool_row("regression", r["feature_set"], r["model"], r["params"],
                              "candidate_top3_val", True, True, vm, float(r["screen_time_s"]),
                              wm, bt, wf_time, verdict="", notes="按验证集 RMSE 入选 top3"))

for _, r in top_clf.iterrows():
    key = f"{r['model']}_{r['feature_set']}"
    top_clf_keys.append(key)
    base, _ = specs_clf[r["model"]]
    est = clone(base).set_params(**ast.literal_eval(r["params"]))
    t0 = time.perf_counter()
    pf = wf_predict(sample, test, FS[r["feature_set"]], "classification", est)
    wf_time = time.perf_counter() - t0
    wm = eval_classification(pf["target_dir"], pf["pred"], threshold=0.5)
    bt = bt_from_pred_series(pf, threshold=0.5)
    wf_clf_preds[key] = pf
    vrow = val_best_clf[(val_best_clf["feature_set"] == r["feature_set"]) & (val_best_clf["model"] == r["model"])].iloc[0]
    vm = {k: vrow[k] for k in CLF_VAL_KEYS}
    print(f"[wf-clf] {key:24s} time={wf_time:5.1f}s Acc={wm['Accuracy']:.4f} BAcc={wm['BalancedAccuracy']:.4f} "
          f"AUC={wm['AUC']:.4f} Brier={wm['Brier']:.4f} Sharpe={bt['Sharpe']:.3f} MDD={bt['最大回撤']:.3f}", flush=True)
    pool_rows.append(pool_row("classification", r["feature_set"], r["model"], r["params"],
                              "candidate_top3_val", True, True, vm, float(r["screen_time_s"]),
                              wm, bt, wf_time, verdict="", notes="按验证集 AUC 入选 top3"))

# ---------------------------------------------------------------------------
# 2.4 探索性补充：price·KNN（非验证集 top3，明确标注为探索性）
# ---------------------------------------------------------------------------
knn_row = val_best_clf[(val_best_clf["model"] == "KNN") & (val_best_clf["feature_set"] == "price")].iloc[0]
knn_rank = int(val_best_clf.reset_index().loc[
    lambda x: (x["model"] == "KNN") & (x["feature_set"] == "price"), "index"].iloc[0]) + 1
base, _ = specs_clf["KNN"]
est_knn = clone(base).set_params(**ast.literal_eval(knn_row["params"]))
t0 = time.perf_counter()
pf_knn = wf_predict(sample, test, FS["price"], "classification", est_knn)
knn_wf_time = time.perf_counter() - t0
wm_knn = eval_classification(pf_knn["target_dir"], pf_knn["pred"], threshold=0.5)
bt_knn = bt_from_pred_series(pf_knn, threshold=0.5)
wf_clf_preds["KNN_price_exploratory"] = pf_knn
knn_vm = {k: knn_row[k] for k in CLF_VAL_KEYS}
print(f"[wf-clf-exploratory] KNN_price (val rank #{knn_rank}) time={knn_wf_time:.1f}s "
      f"Acc={wm_knn['Accuracy']:.4f} BAcc={wm_knn['BalancedAccuracy']:.4f} AUC={wm_knn['AUC']:.4f} "
      f"Sharpe={bt_knn['Sharpe']:.3f} MDD={bt_knn['最大回撤']:.3f}", flush=True)
pool_rows.append(pool_row("classification", "price", "KNN", knn_row["params"],
                          "exploratory_not_top3", False, True, knn_vm, float(knn_row["screen_time_s"]),
                          wm_knn, bt_knn, knn_wf_time, verdict="",
                          notes=f"验证集 AUC 排名第 {knn_rank}（未入 top3）；探索性 WF，存在测试集窥视风险，不可直接采纳"))

# 未进入 WF 的候选行（仅验证集筛选）
wf_keys_reg = set(top_reg_keys) | {"v1_ref_HistGBDT_price", "v1_ref_Ridge_price"}
wf_keys_clf = set(top_clf_keys) | {"v1_ref_Logistic_full", "KNN_price_exploratory", "KNN_price"}
for _, r in val_best_reg.iterrows():
    key = f"{r['model']}_{r['feature_set']}"
    if key in wf_keys_reg:
        continue
    vm = {k: r[k] for k in REG_VAL_KEYS}
    pool_rows.append(pool_row("regression", r["feature_set"], r["model"], r["params"],
                              "candidate_val_only", False, False, vm, float(r["screen_time_s"]),
                              verdict="not_wf", notes="未进入验证集 top3，未做 WF 测试"))
for _, r in val_best_clf.iterrows():
    key = f"{r['model']}_{r['feature_set']}"
    if key in wf_keys_clf:
        continue
    vm = {k: r[k] for k in CLF_VAL_KEYS}
    pool_rows.append(pool_row("classification", r["feature_set"], r["model"], r["params"],
                              "candidate_val_only", False, False, vm, float(r["screen_time_s"]),
                              verdict="not_wf", notes="未进入验证集 top3，未做 WF 测试"))

# ---------------------------------------------------------------------------
# 2.5 分类候选的阈值口径对比（0.5 / 验证集选阈值；阈值只在验证集选）
# ---------------------------------------------------------------------------
thr_rows = []
clf_thr_entries = list(zip(["v1_ref_Logistic_full"] + top_clf_keys,
                           ["v1_reference"] + ["candidate_top3_val"] * len(top_clf_keys),
                           [None] + [r for _, r in top_clf.iterrows()])) + [
    ("KNN_price_exploratory", "exploratory_not_top3", knn_row),
]
for key, row_type, r in clf_thr_entries:
    if key == "v1_ref_Logistic_full":
        fs_name, model_name = "full", "Logistic"
        est = v1_est("classification", fs_name, model_name)
        val_prob = ref_val_probs[key].to_numpy()
        params = str(V1_PARAMS[("classification", fs_name, model_name)])
    else:
        fs_name, model_name = r["feature_set"], r["model"]
        base, _ = specs_clf[model_name]
        est = clone(base).set_params(**ast.literal_eval(r["params"]))
        _, vp = fit_predict_val(train, val, FS[fs_name], "classification", est)
        val_prob = np.asarray(vp)
        params = r["params"]
    pf = wf_clf_preds[key]
    t_bacc, _ = best_threshold_by(y_val_clf, val_prob, "balanced_acc")
    t_acc, _ = best_threshold_by(y_val_clf, val_prob, "accuracy")
    for rule, thr in [("0.5", 0.5), ("val_bacc", t_bacc), ("val_acc", t_acc)]:
        cm = eval_classification(pf["target_dir"], pf["pred"], threshold=thr)
        bm = bt_from_pred_series(pf, threshold=thr)
        vpred = (val_prob >= thr).astype(int)
        thr_rows.append({
            "key": key, "feature_set": fs_name, "model": model_name, "params": params,
            "row_type": row_type, "rule": rule, "threshold": float(thr),
            "val_AUC": float(roc_auc_score(y_val_clf, val_prob)),
            "val_Brier": float(brier_score_loss(y_val_clf, val_prob)),
            "val_Accuracy_at_thr": float(accuracy_score(y_val_clf, vpred)),
            "val_BalancedAccuracy_at_thr": float(balanced_accuracy_score(y_val_clf, vpred)),
            "val_PredUpRate_at_thr": float(vpred.mean()),
            "test_Accuracy": cm["Accuracy"], "test_BalancedAccuracy": cm["BalancedAccuracy"],
            "test_AUC": cm["AUC"], "test_Brier": cm["Brier"], "test_PredUpRate": cm["PredUpRate"],
            "test_CAGR": bm["年化收益(CAGR)"], "test_Sharpe": bm["Sharpe"],
            "test_MaxDD": bm["最大回撤"], "test_exposure": bm["持仓比例"],
            "test_switches": bm["换仓次数"],
        })
clf_thr_df = pd.DataFrame(thr_rows)
save_df(clf_thr_df, TRACK, "wf_classifier_thresholds.csv")
print("\n[thresholds] 分类候选 0.5 口径（测试集）：")
print(clf_thr_df[clf_thr_df["rule"] == "0.5"][
    ["key", "test_Accuracy", "test_BalancedAccuracy", "test_AUC", "test_Brier",
     "test_Sharpe", "test_MaxDD", "test_exposure"]].round(4).to_string(index=False))

# ===========================================================================
# 3. 目标缩尾与稳健损失
# ===========================================================================
ROBUST_COLS = [
    "method", "feature_set", "model", "variant", "alpha", "epsilon",
    "val_RMSE", "val_R2", "val_IC_Spearman", "val_DA", "val_time_s",
    "wf_RMSE", "wf_R2", "wf_IC_Pearson", "wf_IC_Spearman", "wf_DA",
    "wf_MAE", "wf_CAGR", "wf_Sharpe", "wf_MaxDD", "wf_exposure", "wf_switches", "wf_time_s",
    "dm_vs_ref_stat", "dm_vs_ref_p", "ref_name", "verdict", "note",
]
robust_rows = []
robust_preds = {}


def _robust_row(method, fs, model, variant, alpha, eps, vm, val_time, wm, bt, wf_time,
                dm_stat, dm_p, ref_name, verdict, note):
    row = {c: np.nan for c in ROBUST_COLS}
    row.update({"method": method, "feature_set": fs, "model": model, "variant": variant,
                "alpha": alpha, "epsilon": eps,
                "val_RMSE": vm["RMSE"], "val_R2": vm["R2"], "val_IC_Spearman": vm["IC_Spearman"],
                "val_DA": vm["DA"], "val_time_s": val_time,
                "wf_RMSE": wm["RMSE"], "wf_R2": wm["R2"], "wf_IC_Pearson": wm["IC_Pearson"],
                "wf_IC_Spearman": wm["IC_Spearman"], "wf_DA": wm["DA"], "wf_MAE": wm["MAE"],
                "wf_CAGR": bt["年化收益(CAGR)"], "wf_Sharpe": bt["Sharpe"],
                "wf_MaxDD": bt["最大回撤"], "wf_exposure": bt["持仓比例"],
                "wf_switches": bt["换仓次数"], "wf_time_s": wf_time,
                "dm_vs_ref_stat": dm_stat, "dm_vs_ref_p": dm_p, "ref_name": ref_name,
                "verdict": verdict, "note": note})
    return row


# 3.1 训练目标缩尾：Ridge / HistGBDT × price / full × {none, 1%/99%, ±2.5σ}
winsor_configs = [
    ("price", "Ridge", v1_est("regression", "price", "Ridge")),
    ("full", "Ridge", v1_est("regression", "full", "Ridge")),
    ("price", "HistGBDT", v1_est("regression", "price", "HistGBDT")),
    ("full", "HistGBDT", v1_est("regression", "full", "HistGBDT")),
]
mode_labels = {"none": "none", "pct": "pct_1_99", "sigma": "sigma_2.5"}
for fs_name, model_name, est in winsor_configs:
    cols = FS[fs_name]
    config_key = f"{model_name}_{fs_name}"
    none_wm = None
    for mode in ["none", "pct", "sigma"]:
        wrapped = WinsorizedTargetRegressor(estimator=est, mode=mode)
        t0 = time.perf_counter()
        w = clone(wrapped)
        w.fit(train[cols], train["target_log"])
        val_time = time.perf_counter() - t0
        vm = reg_metrics(val["target_log"], w.predict(val[cols]))
        t0 = time.perf_counter()
        pf = wf_predict(sample, test, cols, "regression", wrapped)
        wf_time = time.perf_counter() - t0
        wm = eval_regression(pf["target_log"], pf["pred"])
        bt = bt_from_pred_series(pf, threshold=1e-12)
        robust_preds[("winsor", fs_name, model_name, mode)] = pf
        if mode == "none":
            none_wm = wm
            dm_stat, dm_p = np.nan, np.nan
            verdict = "reference"
            note = f"未缩尾；训练折 lo/hi 为 ±inf，等价 v1 {model_name}·{fs_name}"
        else:
            dm_stat, dm_p = diebold_mariano(pf["target_log"], pf["pred"],
                                            robust_preds[("winsor", fs_name, model_name, "none")]["pred"])
            d_rmse = wm["RMSE"] - none_wm["RMSE"]
            d_ic = wm["IC_Spearman"] - none_wm["IC_Spearman"]
            verdict = "weak" if d_rmse < 0 else "negative"
            note = f"ΔWF RMSE={d_rmse:+.5f}, ΔIC_Spearman={d_ic:+.3f} vs none；训练折裁剪 {w.n_clipped_}/{w.n_train_} 月"
            if d_ic < -0.02 and d_rmse < 0:
                note += "；IC 下降明显，慎用"
        robust_rows.append(_robust_row(
            "winsor", fs_name, model_name, mode_labels[mode], np.nan, np.nan,
            vm, val_time, wm, bt, wf_time, dm_stat, dm_p,
            f"{model_name}_{fs_name}_none" if mode != "none" else "",
            verdict, note))
        print(f"[winsor] {config_key:16s} {mode_labels[mode]:10s} val RMSE={vm['RMSE']:.5f} "
              f"WF RMSE={wm['RMSE']:.5f} R2={wm['R2']:.4f} ICs={wm['IC_Spearman']:.3f} DA={wm['DA']:.3f} "
              f"time={wf_time:.1f}s", flush=True)

# 缩尾阈值逐折审计（只依赖训练折标签）
audit_rows = []
for mode in ["pct", "sigma"]:
    windows = [("val_1980_10_to_2002_01", train["target_log"].to_numpy(), "val")]
    for year in sorted(test.index.year.unique()):
        first = test[test.index.year == year].index.min()
        end = first - pd.DateOffset(months=1)
        ytr = sample.loc[:end, "target_log"].to_numpy()
        windows.append((f"wf_{year}", ytr, f"test_{year}"))
    for label, ytr, period in windows:
        if mode == "pct":
            lo, hi = np.quantile(ytr, [0.01, 0.99])
        else:
            mu, sd = float(np.mean(ytr)), float(np.std(ytr, ddof=1))
            lo, hi = mu - 2.5 * sd, mu + 2.5 * sd
        n_clip = int(np.sum((ytr < lo) | (ytr > hi)))
        audit_rows.append({"mode": mode_labels[mode], "window": label, "period": period,
                           "n_train": len(ytr), "lo": float(lo), "hi": float(hi),
                           "n_clipped": n_clip, "clip_frac": n_clip / len(ytr)})
    # 验证集窗口阈值
audit_df = pd.DataFrame(audit_rows)
save_df(audit_df, TRACK, "winsor_fold_audit.csv")
print(f"[winsor] 审计：val 窗口 pct lo/hi = "
      f"{audit_df[(audit_df['mode']=='pct_1_99') & (audit_df['period']=='val')][['lo','hi','n_clipped']].to_dict('records')}")

# 3.2 HuberRegressor（epsilon=1.35/1.5；alpha 在验证集小网格上选）
huber_grid = val_grid_reg[val_grid_reg["model"] == "Huber"].copy()
huber_grid["_params"] = huber_grid["params"].map(ast.literal_eval)
huber_grid["alpha"] = huber_grid["_params"].map(lambda p: p["model__alpha"])
huber_grid["epsilon"] = huber_grid["_params"].map(lambda p: p["model__epsilon"])
save_df(huber_grid.drop(columns=["_params"]).sort_values(["feature_set", "epsilon", "RMSE"]),
        TRACK, "huber_alpha_val_curve.csv")
for fs_name in ["price", "full"]:
    ref_key = f"v1_ref_Ridge_{fs_name}"
    if ref_key not in wf_reg_preds:
        ref_est = v1_est("regression", fs_name, "Ridge")
        wf_reg_preds[ref_key] = wf_predict(sample, test, FS[fs_name], "regression", ref_est)
    ref_pf = wf_reg_preds[ref_key]
    ref_wm = eval_regression(ref_pf["target_log"], ref_pf["pred"])
    for eps in [1.35, 1.5]:
        sub = huber_grid[(huber_grid["feature_set"] == fs_name) & (huber_grid["epsilon"] == eps)]
        best = sub.loc[sub["RMSE"].idxmin()]
        alpha = float(best["alpha"])
        est = Pipeline([("scaler", StandardScaler()),
                        ("model", HuberRegressor(alpha=alpha, epsilon=eps, max_iter=2000))])
        t0 = time.perf_counter()
        est_val = clone(est).fit(train[FS[fs_name]], train["target_log"])
        val_time = time.perf_counter() - t0
        vm = reg_metrics(val["target_log"], est_val.predict(val[FS[fs_name]]))
        t0 = time.perf_counter()
        pf = wf_predict(sample, test, FS[fs_name], "regression", est)
        wf_time = time.perf_counter() - t0
        wm = eval_regression(pf["target_log"], pf["pred"])
        bt = bt_from_pred_series(pf, threshold=1e-12)
        dm_stat, dm_p = diebold_mariano(pf["target_log"], pf["pred"], ref_pf["pred"])
        robust_preds[("huber", fs_name, "Huber", eps)] = pf
        verdict = "promising" if (wm["RMSE"] < ref_wm["RMSE"] and wm["R2"] > ref_wm["R2"]
                                   and wm["IC_Spearman"] > ref_wm["IC_Spearman"]) else (
            "weak" if wm["RMSE"] < ref_wm["RMSE"] else "negative")
        note = (f"alpha={alpha:g} 由验证集 RMSE 选出（{len(sub)} 个 alpha）；"
                f"对照 v1 Ridge·{fs_name}（alpha=100）：ΔRMSE={wm['RMSE']-ref_wm['RMSE']:+.5f}, "
                f"ΔR2={wm['R2']-ref_wm['R2']:+.4f}, ΔICs={wm['IC_Spearman']-ref_wm['IC_Spearman']:+.3f}")
        robust_rows.append(_robust_row(
            "huber", fs_name, "Huber", f"eps_{eps}", alpha, eps, vm, val_time, wm, bt, wf_time,
            dm_stat, dm_p, f"v1_Ridge_{fs_name}", verdict, note))
        print(f"[huber] {fs_name:5s} eps={eps} alpha={alpha:g} val RMSE={vm['RMSE']:.5f} "
              f"WF RMSE={wm['RMSE']:.5f} R2={wm['R2']:.4f} ICs={wm['IC_Spearman']:.3f} DA={wm['DA']:.3f} "
              f"Sharpe={bt['Sharpe']:.3f} MDD={bt['最大回撤']:.3f} DM_p={dm_p:.3f}", flush=True)

robust_df = pd.DataFrame(robust_rows, columns=ROBUST_COLS)
save_df(robust_df, TRACK, "robust_loss_results.csv")
# 保存稳健损失的 WF 预测（供 bootstrap 用）
rob_files = []
for k, pf in robust_preds.items():
    kind, fs_name, model_name, variant = k
    g = pf.copy()
    g.insert(0, "variant", str(variant))
    g.insert(0, "model", model_name)
    g.insert(0, "feature_set", fs_name)
    g.insert(0, "method", kind)
    rob_files.append(g)
save_df(pd.concat(rob_files, ignore_index=True), TRACK, "robust_wf_predictions.csv")

# ===========================================================================
# 4. 概率校准（v1 最优：full·Logistic C=0.1；校准器只用验证集标签拟合）
# ===========================================================================
cal_fs, cal_model = "full", "Logistic"
cal_cols = FS[cal_fs]
cal_est = v1_est("classification", cal_fs, cal_model)
_, vp_static = fit_predict_val(train, val, cal_cols, "classification", cal_est)
vp_static = np.asarray(vp_static)
pf_val_wf = wf_predict(sample, val, cal_cols, "classification", cal_est)
vp_wf = pf_val_wf["pred"].to_numpy()
pf_test = wf_clf_preds["v1_ref_Logistic_full"]
tp_raw = pf_test["pred"].to_numpy()
yv_arr = val["target_dir"].to_numpy().astype(int)
yt_arr = pf_test["target_dir"].to_numpy().astype(int)
assert len(vp_static) == len(vp_wf) == len(yv_arr) == 256
assert len(tp_raw) == len(yt_arr) == 257


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


# 校准器：静态验证集概率 / 验证期滚动 WF 概率（两者都只使用 2002-02 之前数据）
platt_static = LogisticRegression(C=1e6, max_iter=5000).fit(logit(vp_static).reshape(-1, 1), yv_arr)
iso_static = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(vp_static, yv_arr)
platt_wf = LogisticRegression(C=1e6, max_iter=5000).fit(logit(vp_wf).reshape(-1, 1), yv_arr)
iso_wf = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(vp_wf, yv_arr)


def apply_platt(model, p):
    return model.predict_proba(logit(p).reshape(-1, 1))[:, 1]


def apply_iso(model, p):
    return np.clip(model.predict(p), 1e-6, 1 - 1e-6)


cal_versions = [
    {"name": "raw", "fit_data": "none", "val_ref": "static",
     "vp_ref": vp_static, "vp_test": tp_raw,
     "note": "未校准（v1 full·Logistic）"},
    {"name": "platt_val", "fit_data": "val_static", "val_ref": "static",
     "vp_ref": apply_platt(platt_static, vp_static),
     "vp_test": apply_platt(platt_static, tp_raw),
     "note": "Platt on logit(p)，拟合于 train→val 静态验证预测"},
    {"name": "iso_val", "fit_data": "val_static", "val_ref": "static",
     "vp_ref": apply_iso(iso_static, vp_static),
     "vp_test": apply_iso(iso_static, tp_raw),
     "note": "Isotonic，拟合于 train→val 静态验证预测"},
    {"name": "platt_wfval", "fit_data": "val_period_wf", "val_ref": "wf_val",
     "vp_ref": apply_platt(platt_wf, vp_wf),
     "vp_test": apply_platt(platt_wf, tp_raw),
     "note": "Platt on logit(p)，拟合于验证期（1980-10–2002-01）扩展窗口 WF 预测（仅用测试前数据）"},
    {"name": "iso_wfval", "fit_data": "val_period_wf", "val_ref": "wf_val",
     "vp_ref": apply_iso(iso_wf, vp_wf),
     "vp_test": apply_iso(iso_wf, tp_raw),
     "note": "Isotonic，拟合于验证期扩展窗口 WF 预测（仅用测试前数据）"},
]

cal_test_actual = pf_test.set_index("date")[["target_log", "target_simple", "target_dir"]]
cal_long_rows = []
cal_ver_meta = {}
for v in cal_versions:
    qv, qt = np.asarray(v["vp_ref"]), np.asarray(v["vp_test"])
    val_auc = float(roc_auc_score(yv_arr, qv))
    val_brier = float(brier_score_loss(yv_arr, qv))
    t_bacc, _ = best_threshold_by(yv_arr, qv, "balanced_acc")
    t_acc, _ = best_threshold_by(yv_arr, qv, "accuracy")
    cal_ver_meta[v["name"]] = {"t_bacc": t_bacc, "t_acc": t_acc, "val_auc": val_auc,
                                "val_brier": val_brier, "qt": qt, "qv": qv}
    for rule, thr in [("0.5", 0.5), ("val_bacc", t_bacc), ("val_acc", t_acc)]:
        cm = eval_classification(yt_arr, qt, threshold=thr)
        pf_cal = make_pred_frame(pf_test["date"], qt, cal_test_actual, "classification", threshold=thr)
        bm = bt_from_pred_series(pf_cal, threshold=thr)
        vpred = (qv >= thr).astype(int)
        cal_long_rows.append({
            "version": v["name"], "fit_data": v["fit_data"], "val_ref": v["val_ref"],
            "rule": rule, "threshold": float(thr), "note": v["note"],
            "val_AUC": val_auc, "val_Brier": val_brier,
            "val_Accuracy_at_thr": float(accuracy_score(yv_arr, vpred)),
            "val_BalancedAccuracy_at_thr": float(balanced_accuracy_score(yv_arr, vpred)),
            "val_PredUpRate_at_thr": float(vpred.mean()),
            "test_Accuracy": cm["Accuracy"], "test_BalancedAccuracy": cm["BalancedAccuracy"],
            "test_AUC": cm["AUC"], "test_Brier": cm["Brier"], "test_PredUpRate": cm["PredUpRate"],
            "test_CAGR": bm["年化收益(CAGR)"], "test_Sharpe": bm["Sharpe"],
            "test_MaxDD": bm["最大回撤"], "test_exposure": bm["持仓比例"],
            "test_switches": bm["换仓次数"],
        })
cal_long = pd.DataFrame(cal_long_rows)
save_df(cal_long, TRACK, "calibration_by_rule.csv")

# 宽表：每个校准版本一行（0.5 与验证集选阈值口径）
cal_rows = []
for v in cal_versions:
    name = v["name"]
    sub = cal_long[cal_long["version"] == name].set_index("rule")
    r05, rb, ra = sub.loc["0.5"], sub.loc["val_bacc"], sub.loc["val_acc"]
    cal_rows.append({
        "version": name, "fit_data": v["fit_data"], "val_ref": v["val_ref"], "note": v["note"],
        "val_AUC": cal_ver_meta[name]["val_auc"], "val_Brier": cal_ver_meta[name]["val_brier"],
        "val_thr_bacc": float(cal_ver_meta[name]["t_bacc"]),
        "val_thr_acc": float(cal_ver_meta[name]["t_acc"]),
        "test_Brier": r05["test_Brier"], "test_AUC": r05["test_AUC"],
        "test_Accuracy_0.5": r05["test_Accuracy"],
        "test_BalancedAccuracy_0.5": r05["test_BalancedAccuracy"],
        "test_PredUpRate_0.5": r05["test_PredUpRate"],
        "test_CAGR_0.5": r05["test_CAGR"], "test_Sharpe_0.5": r05["test_Sharpe"],
        "test_MaxDD_0.5": r05["test_MaxDD"], "test_exposure_0.5": r05["test_exposure"],
        "test_switches_0.5": r05["test_switches"],
        "test_Accuracy_valbacc": rb["test_Accuracy"],
        "test_BalancedAccuracy_valbacc": rb["test_BalancedAccuracy"],
        "test_PredUpRate_valbacc": rb["test_PredUpRate"],
        "test_CAGR_valbacc": rb["test_CAGR"], "test_Sharpe_valbacc": rb["test_Sharpe"],
        "test_MaxDD_valbacc": rb["test_MaxDD"], "test_exposure_valbacc": rb["test_exposure"],
        "test_switches_valbacc": rb["test_switches"],
        "test_Accuracy_valacc": ra["test_Accuracy"],
        "test_BalancedAccuracy_valacc": ra["test_BalancedAccuracy"],
        "test_PredUpRate_valacc": ra["test_PredUpRate"],
        "test_CAGR_valacc": ra["test_CAGR"], "test_Sharpe_valacc": ra["test_Sharpe"],
        "test_MaxDD_valacc": ra["test_MaxDD"],
    })
cal_wide = pd.DataFrame(cal_rows)
save_df(cal_wide, TRACK, "calibration_results.csv")
print("\n[calibration] 测试集（0.5 口径）：")
print(cal_wide[["version", "val_AUC", "val_Brier", "test_Brier", "test_AUC", "test_Accuracy_0.5",
                "test_BalancedAccuracy_0.5", "test_Sharpe_0.5", "test_MaxDD_0.5",
                "test_PredUpRate_0.5"]].round(4).to_string(index=False))
print("[calibration] 测试集（val_bacc 口径）：")
print(cal_wide[["version", "val_thr_bacc", "test_Accuracy_valbacc", "test_BalancedAccuracy_valbacc",
                "test_Sharpe_valbacc", "test_MaxDD_valbacc", "test_PredUpRate_valbacc"]].round(4).to_string(index=False))

# 校准预测明细
pred_frames = []
for split_name, dates, raw_p in [("val_static", val.index, vp_static),
                                 ("val_wf", val.index, vp_wf),
                                 ("test", pf_test["date"], tp_raw)]:
    y = yv_arr if split_name.startswith("val") else yt_arr
    pred_frames.append(pd.DataFrame({
        "date": dates, "split": split_name, "y": y,
        "raw": raw_p,
        "platt_val": apply_platt(platt_static, raw_p),
        "iso_val": apply_iso(iso_static, raw_p),
        "platt_wfval": apply_platt(platt_wf, raw_p),
        "iso_wfval": apply_iso(iso_wf, raw_p),
    }))
save_df(pd.concat(pred_frames, ignore_index=True), TRACK, "calibration_predictions.csv")

# 测试/验证参考概率的校准斜率与截距诊断（仅报告，不用于选择）
diag_rows = []
for v in cal_versions:
    for split_name, q, y in [("val_ref", v["vp_ref"], yv_arr), ("test", v["vp_test"], yt_arr)]:
        q = np.clip(np.asarray(q), 1e-6, 1 - 1e-6)
        lr_diag = LogisticRegression(C=1e6, max_iter=5000).fit(logit(q).reshape(-1, 1), y)
        diag_rows.append({
            "version": v["name"], "fit_data": v["fit_data"], "split": split_name,
            "n": len(y), "mean_prob": float(np.mean(q)), "up_rate": float(np.mean(y)),
            "Brier": float(brier_score_loss(y, q)), "AUC": float(roc_auc_score(y, q)),
            "cal_slope": float(lr_diag.coef_.ravel()[0]), "cal_intercept": float(lr_diag.intercept_[0]),
        })
cal_diag = pd.DataFrame(diag_rows)
save_df(cal_diag, TRACK, "calibration_diagnostics.csv")
print("\n[calibration] 校准斜率/截距诊断：")
print(cal_diag[["version", "split", "mean_prob", "up_rate", "Brier", "cal_slope", "cal_intercept"]].round(4).to_string(index=False))

# 可靠性分箱（raw / platt_val / iso_val；验证静态与测试）
rel_rows = []
edges = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0001]
labels = ["[0,0.4)", "[0.4,0.5)", "[0.5,0.6)", "[0.6,0.7)", "[0.7,0.8)", "[0.8,1]"]
for split_name, raw_p, y in [("val_static", vp_static, yv_arr), ("test", tp_raw, yt_arr)]:
    for ver, q in [("raw", raw_p),
                   ("platt_val", apply_platt(platt_static, raw_p)),
                   ("iso_val", apply_iso(iso_static, raw_p))]:
        bins = pd.cut(q, bins=edges, labels=labels, right=False, include_lowest=True)
        tmp = pd.DataFrame({"bin": bins, "y": y, "q": q})
        for b, g in tmp.groupby("bin", observed=False):
            if len(g) == 0:
                continue
            rel_rows.append({"split": split_name, "version": ver, "bin": str(b),
                             "n": len(g), "mean_pred": float(g["q"].mean()),
                             "observed_up_rate": float(g["y"].mean())})
rel_df = pd.DataFrame(rel_rows)
save_df(rel_df, TRACK, "calibration_reliability.csv")

# ===========================================================================
# 5. 统计检验与不确定性（测试集仅用于报告）
# ===========================================================================
# 5.1 Diebold-Mariano（平方误差损失；A 优于 B 时 stat < 0）
dm_rows = []


def dm_compare(cand_name, cand_pf, bench_name, bench_pf, note=""):
    a = cand_pf.sort_values("date").reset_index(drop=True)
    b = bench_pf.sort_values("date").reset_index(drop=True)
    assert (a["date"].to_numpy() == b["date"].to_numpy()).all()
    ma = eval_regression(a["target_log"], a["pred"])
    mb = eval_regression(b["target_log"], b["pred"])
    stat, p = diebold_mariano(a["target_log"], a["pred"], b["pred"])
    dm_rows.append({
        "task": "regression", "candidate": cand_name, "benchmark": bench_name,
        "cand_RMSE": ma["RMSE"], "bench_RMSE": mb["RMSE"],
        "delta_RMSE": ma["RMSE"] - mb["RMSE"],
        "cand_R2": ma["R2"], "bench_R2": mb["R2"],
        "cand_IC_Spearman": ma["IC_Spearman"], "bench_IC_Spearman": mb["IC_Spearman"],
        "DM_stat": stat, "p_value": p,
        "better": "candidate" if stat < 0 else "benchmark", "note": note,
    })


for key in top_reg_keys:
    dm_compare(key, wf_reg_preds[key], "v1_ref_Ridge_price", wf_reg_preds["v1_ref_Ridge_price"],
               "v1 WF 最优回归为 Ridge·price")
    dm_compare(key, wf_reg_preds[key], "v1_ref_HistGBDT_price", wf_reg_preds["v1_ref_HistGBDT_price"],
               "v1 验证集最优回归为 HistGBDT·price")
for fs_name, model_name in [("price", "Ridge"), ("full", "Ridge"), ("price", "HistGBDT"), ("full", "HistGBDT")]:
    for mode in ["pct", "sigma"]:
        dm_compare(f"winsor_{model_name}_{fs_name}_{mode}",
                   robust_preds[("winsor", fs_name, model_name, mode)],
                   f"winsor_{model_name}_{fs_name}_none",
                   robust_preds[("winsor", fs_name, model_name, "none")],
                   "目标缩尾 vs 不缩尾（同模型同特征集）")
for fs_name in ["price", "full"]:
    for eps in [1.35, 1.5]:
        dm_compare(f"huber_{fs_name}_eps{eps}", robust_preds[("huber", fs_name, "Huber", eps)],
                   f"v1_Ridge_{fs_name}", wf_reg_preds[f"v1_ref_Ridge_{fs_name}"],
                   "Huber 稳健回归 vs v1 Ridge（同特征集）")
dm_compare("huber_full_eps1.35", robust_preds[("huber", "full", "Huber", 1.35)],
           "v1_ref_Ridge_price", wf_reg_preds["v1_ref_Ridge_price"],
           "Huber·full vs v1 WF 最优 Ridge·price")
dm_df = pd.DataFrame(dm_rows)
save_df(dm_df, TRACK, "dm_tests.csv")
print("\n[DM] 回归关键比较（stat<0 表示候选更优）：")
print(dm_df[["candidate", "benchmark", "delta_RMSE", "DM_stat", "p_value", "better"]].round(4).to_string(index=False))

# 5.2 McNemar（配对准确率差异）
mc_rows = []


def mc_compare(cand_name, cand_pred, bench_name, bench_pred, y, note=""):
    b, c, p = mcnemar_test(y, cand_pred, bench_pred)
    mc_rows.append({
        "task": "classification", "candidate": cand_name, "benchmark": bench_name,
        "cand_Accuracy": float(np.mean(np.asarray(cand_pred) == y)),
        "bench_Accuracy": float(np.mean(np.asarray(bench_pred) == y)),
        "b_cand_right_bench_wrong": b, "c_cand_wrong_bench_right": c, "p_value": p,
        "better": "candidate" if b > c else ("benchmark" if c > b else "tie"), "note": note,
    })


y_test_clf = wf_clf_preds["v1_ref_Logistic_full"]["target_dir"].to_numpy().astype(int)
ref_log_pred = (wf_clf_preds["v1_ref_Logistic_full"]["pred"].to_numpy() >= 0.5).astype(int)
for key in top_clf_keys + ["KNN_price_exploratory"]:
    pf = wf_clf_preds[key]
    mc_compare(key, (pf["pred"].to_numpy() >= 0.5).astype(int),
               "v1_ref_Logistic_full", ref_log_pred, y_test_clf, "0.5 阈值")
for name in ["platt_val", "iso_val", "platt_wfval", "iso_wfval"]:
    qt = cal_ver_meta[name]["qt"]
    mc_compare(f"{name}@0.5", (qt >= 0.5).astype(int), "raw@0.5", (tp_raw >= 0.5).astype(int),
               y_test_clf, "校准后 0.5 阈值 vs 原始 0.5 阈值")
mc_compare("platt_val@val_bacc", (cal_ver_meta["platt_val"]["qt"] >= cal_ver_meta["platt_val"]["t_bacc"]).astype(int),
           "raw@val_bacc", (tp_raw >= cal_ver_meta["raw"]["t_bacc"]).astype(int),
           y_test_clf, "校准后验证集 bacc 阈值 vs 原始验证集 bacc 阈值")
mc_compare("iso_val@val_bacc", (cal_ver_meta["iso_val"]["qt"] >= cal_ver_meta["iso_val"]["t_bacc"]).astype(int),
           "raw@val_bacc", (tp_raw >= cal_ver_meta["raw"]["t_bacc"]).astype(int),
           y_test_clf, "校准后验证集 bacc 阈值 vs 原始验证集 bacc 阈值")
mc_df = pd.DataFrame(mc_rows)
save_df(mc_df, TRACK, "mcnemar_tests.csv")
print("\n[McNemar] 分类关键比较：")
print(mc_df[["candidate", "benchmark", "cand_Accuracy", "bench_Accuracy", "b_cand_right_bench_wrong",
             "c_cand_wrong_bench_right", "p_value"]].round(4).to_string(index=False))


# 5.3 年区块 bootstrap（重采样 22 个测试年；近似推断，seed=42）
def monthly_reg_frame(pf):
    g = pf.sort_values("date").reset_index(drop=True)
    pc = (g["pred"].to_numpy() > 0).astype(int)
    prev = np.concatenate([[0], pc[:-1]])
    sw = (pc != prev).astype(float)
    ret = pc * g["target_simple"].to_numpy() - SWITCH_COST * sw
    ylog = g["target_log"].to_numpy()
    return pd.DataFrame({
        "y": g["target_dir"].to_numpy().astype(int), "pred_class": pc,
        "prob": g["pred"].to_numpy(), "ret": ret,
        "se": (ylog - g["pred"].to_numpy()) ** 2, "y_log": ylog,
    }, index=g["date"])


def monthly_clf_frame(pf, prob, threshold):
    g = pf.sort_values("date").reset_index(drop=True)
    prob = np.asarray(prob, dtype=float)
    pc = (prob >= threshold).astype(int)
    prev = np.concatenate([[0], pc[:-1]])
    sw = (pc != prev).astype(float)
    ret = pc * g["target_simple"].to_numpy() - SWITCH_COST * sw
    return pd.DataFrame({
        "y": g["target_dir"].to_numpy().astype(int), "pred_class": pc,
        "prob": prob, "ret": ret,
    }, index=g["date"])


BOOT_METRICS = ["rmse", "r2", "accuracy", "balanced_accuracy", "auc", "brier", "sharpe"]
DIRECTION = {"rmse": -1, "r2": 1, "brier": -1, "accuracy": 1,
             "balanced_accuracy": 1, "auc": 1, "sharpe": 1}


def block_bootstrap(monthly_dict, comparisons, metrics, n_boot=2000, seed=SEED):
    names = list(monthly_dict)
    common = monthly_dict[names[0]].index
    for name in names:
        assert monthly_dict[name].index.equals(common), f"index mismatch: {name}"
        for m in metrics:
            assert m in BOOT_METRICS
    years = np.asarray(common.year)
    uniq = np.unique(years)
    year_idx = [np.where(years == y)[0] for y in uniq]
    arrs = {name: {c: monthly_dict[name][c].to_numpy() for c in monthly_dict[name].columns}
            for name in names}

    def compute(name, metric, ind):
        a = arrs[name]
        if metric == "rmse":
            return float(np.sqrt(np.mean(a["se"][ind])))
        if metric == "r2":
            ylog = a["y_log"][ind]
            return float(1.0 - np.sum(a["se"][ind]) / np.sum((ylog - ylog.mean()) ** 2))
        if metric == "accuracy":
            return float(np.mean(a["pred_class"][ind] == a["y"][ind]))
        if metric == "balanced_accuracy":
            y, h = a["y"][ind], (a["pred_class"][ind] == a["y"][ind])
            if (y == 1).sum() == 0 or (y == 0).sum() == 0:
                return np.nan
            return float(0.5 * (h[y == 1].mean() + h[y == 0].mean()))
        if metric == "auc":
            yy = a["y"][ind]
            if len(np.unique(yy)) < 2:
                return np.nan
            return float(roc_auc_score(yy, a["prob"][ind]))
        if metric == "brier":
            return float(np.mean((a["prob"][ind] - a["y"][ind]) ** 2))
        if metric == "sharpe":
            r = a["ret"][ind]
            sd = np.std(r, ddof=1)
            return float(np.mean(r) / sd * np.sqrt(12)) if sd > 0 else np.nan
        raise ValueError(metric)

    all_ind = np.arange(len(common))
    base = {name: {m: compute(name, m, all_ind) for m in metrics} for name in names}
    boot = {name: {m: np.empty(n_boot) for m in metrics} for name in names}
    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        sampled = rng.integers(0, len(uniq), size=len(uniq))
        ind = np.concatenate([year_idx[j] for j in sampled])
        for name in names:
            for m in metrics:
                boot[name][m][b] = compute(name, m, ind)
    rows = []
    for cand, bench, note in comparisons:
        for m in metrics:
            delta = boot[cand][m] - boot[bench][m]
            rows.append({
                "task": comparisons_task, "candidate": cand, "benchmark": bench, "metric": m,
                "cand_value": base[cand][m], "bench_value": base[bench][m],
                "delta": base[cand][m] - base[bench][m],
                "boot_mean_delta": float(np.nanmean(delta)),
                "ci_low_5": float(np.nanpercentile(delta, 5)),
                "ci_high_95": float(np.nanpercentile(delta, 95)),
                "p_candidate_better": float(np.mean(DIRECTION[m] * delta > 0)),
                "n_boot": n_boot, "seed": seed, "note": note,
            })
    return rows


# --- 回归 bootstrap ---
reg_monthly = {}
for key in ["v1_ref_Ridge_price", "v1_ref_HistGBDT_price", "v1_ref_Ridge_full"] + top_reg_keys:
    reg_monthly[key] = monthly_reg_frame(wf_reg_preds[key])
for k, pf in robust_preds.items():
    kind, fs_name, model_name, variant = k
    if kind == "winsor":
        reg_monthly[f"winsor_{model_name}_{fs_name}_{variant}"] = monthly_reg_frame(pf)
    else:
        reg_monthly[f"huber_{fs_name}_eps{variant}"] = monthly_reg_frame(pf)

reg_boot_comparisons = []
for key in top_reg_keys:
    reg_boot_comparisons.append((key, "v1_ref_Ridge_price", "对照 v1 WF 最优 Ridge·price"))
    reg_boot_comparisons.append((key, "v1_ref_HistGBDT_price", "对照 v1 验证集最优 HistGBDT·price"))
for fs_name, model_name in [("price", "Ridge"), ("full", "Ridge"), ("price", "HistGBDT"), ("full", "HistGBDT")]:
    for mode in ["pct", "sigma"]:
        reg_boot_comparisons.append((f"winsor_{model_name}_{fs_name}_{mode}",
                                      f"winsor_{model_name}_{fs_name}_none", "目标缩尾 vs 不缩尾"))
for fs_name in ["price", "full"]:
    for eps in [1.35, 1.5]:
        reg_boot_comparisons.append((f"huber_{fs_name}_eps{eps}", f"v1_ref_Ridge_{fs_name}",
                                      "Huber vs v1 Ridge（同特征集）"))
reg_boot_comparisons.append(("huber_full_eps1.35", "v1_ref_Ridge_price", "Huber·full vs v1 WF 最优 Ridge·price"))
comparisons_task = "regression"
boot_reg = block_bootstrap(reg_monthly, reg_boot_comparisons, ["rmse", "r2", "sharpe"])

# --- 分类 bootstrap ---
clf_monthly = {}
for key in ["v1_ref_Logistic_full"] + top_clf_keys + ["KNN_price_exploratory"]:
    pf = wf_clf_preds[key]
    clf_monthly[key] = monthly_clf_frame(pf, pf["pred"].to_numpy(), 0.5)
cal_boot_monthly = {
    "cal_raw@0.5": monthly_clf_frame(pf_test, tp_raw, 0.5),
    "cal_platt_val@0.5": monthly_clf_frame(pf_test, cal_ver_meta["platt_val"]["qt"], 0.5),
    "cal_iso_val@0.5": monthly_clf_frame(pf_test, cal_ver_meta["iso_val"]["qt"], 0.5),
    "cal_platt_wfval@0.5": monthly_clf_frame(pf_test, cal_ver_meta["platt_wfval"]["qt"], 0.5),
    "cal_iso_wfval@0.5": monthly_clf_frame(pf_test, cal_ver_meta["iso_wfval"]["qt"], 0.5),
    "cal_raw@val_bacc": monthly_clf_frame(pf_test, tp_raw, cal_ver_meta["raw"]["t_bacc"]),
    "cal_platt_val@val_bacc": monthly_clf_frame(pf_test, cal_ver_meta["platt_val"]["qt"],
                                                cal_ver_meta["platt_val"]["t_bacc"]),
    "cal_iso_val@val_bacc": monthly_clf_frame(pf_test, cal_ver_meta["iso_val"]["qt"],
                                              cal_ver_meta["iso_val"]["t_bacc"]),
}
clf_boot_comparisons = []
for key in top_clf_keys + ["KNN_price_exploratory"]:
    clf_boot_comparisons.append((key, "v1_ref_Logistic_full", "0.5 阈值；对照 v1 full·Logistic"))
cal_boot_comparisons = []
for name in ["platt_val", "iso_val", "platt_wfval", "iso_wfval"]:
    cal_boot_comparisons.append((f"cal_{name}@0.5", "cal_raw@0.5", "校准后 0.5 阈值 vs 原始 0.5 阈值"))
cal_boot_comparisons.append(("cal_platt_val@val_bacc", "cal_raw@val_bacc", "校准后验证集 bacc 阈值 vs 原始验证集 bacc 阈值"))
cal_boot_comparisons.append(("cal_iso_val@val_bacc", "cal_raw@val_bacc", "校准后验证集 bacc 阈值 vs 原始验证集 bacc 阈值"))
comparisons_task = "classification"
boot_clf = block_bootstrap(clf_monthly, clf_boot_comparisons,
                           ["accuracy", "balanced_accuracy", "auc", "brier", "sharpe"])
comparisons_task = "classification_calibration"
boot_cal = block_bootstrap(cal_boot_monthly, cal_boot_comparisons,
                           ["accuracy", "balanced_accuracy", "auc", "brier", "sharpe"])
boot_df = pd.DataFrame(boot_reg + boot_clf + boot_cal)
save_df(boot_df, TRACK, "bootstrap_ci.csv")
print("\n[bootstrap] 回归（RMSE；delta<0 候选更好）：")
print(boot_df[(boot_df["task"] == "regression") & (boot_df["metric"] == "rmse")][
    ["candidate", "benchmark", "cand_value", "bench_value", "delta", "ci_low_5", "ci_high_95", "p_candidate_better"]].round(5).to_string(index=False))
print("\n[bootstrap] 分类关键（Sharpe；delta>0 候选更好）：")
print(boot_df[(boot_df["task"].isin(["classification", "classification_calibration"])) & (boot_df["metric"] == "sharpe")][
    ["candidate", "benchmark", "cand_value", "bench_value", "delta", "ci_low_5", "ci_high_95", "p_candidate_better"]].round(4).to_string(index=False))

# ===========================================================================
# 6. 统一模型池表（val + WF + 耗时 + verdict）与落盘
# ===========================================================================
pool_df = pd.DataFrame(pool_rows, columns=POOL_COLS)
ref_reg = pool_df[(pool_df["row_type"] == "v1_reference") & (pool_df["task"] == "regression")
                  & (pool_df["model"] == "Ridge")].iloc[0]
ref_reg_valbest = pool_df[(pool_df["row_type"] == "v1_reference") & (pool_df["task"] == "regression")
                          & (pool_df["model"] == "HistGBDT")].iloc[0]
ref_clf = pool_df[(pool_df["row_type"] == "v1_reference") & (pool_df["task"] == "classification")].iloc[0]

MANUAL_VERDICT = {
    ("regression", "price", "GradientBoosting"): "negative",
    ("regression", "price", "SVR"): "promising",
    ("regression", "price", "Huber"): "promising",
    ("classification", "price", "GradientBoosting"): "negative",
    ("classification", "full", "LogisticENet"): "weak",
    ("classification", "full", "LogisticL1"): "weak",
    ("classification", "price", "KNN"): "needs_more_data",
}
for idx, row in pool_df.iterrows():
    if row["verdict"] == "":
        pool_df.at[idx, "verdict"] = MANUAL_VERDICT.get(
            (row["task"], row["feature_set"], row["model"]), "weak")
    if row["wf_tested"] and row["row_type"] in ("candidate_top3_val", "exploratory_not_top3"):
        if row["task"] == "regression":
            key = f"{row['model']}_{row['feature_set']}"
            dm_match = dm_df[(dm_df["candidate"] == key) & (dm_df["benchmark"] == "v1_ref_Ridge_price")]
            dm_p = float(dm_match["p_value"].iloc[0]) if len(dm_match) else np.nan
            new_note = (
                f"对照 v1 WF 最优 Ridge·price: "
                f"ΔRMSE={row['wf_RMSE']-ref_reg['wf_RMSE']:+.5f}, "
                f"ΔR2={row['wf_R2']-ref_reg['wf_R2']:+.4f}, "
                f"ΔICs={row['wf_IC_Spearman']-ref_reg['wf_IC_Spearman']:+.3f}, "
                f"ΔSharpe(sign)={row['wf_Sharpe']-ref_reg['wf_Sharpe']:+.3f}, DM p={dm_p:.3f}；"
                f"对照 v1 val 最优 HistGBDT·price: ΔRMSE={row['wf_RMSE']-ref_reg_valbest['wf_RMSE']:+.5f}")
        else:
            key = ("KNN_price_exploratory" if row["row_type"] == "exploratory_not_top3"
                   else f"{row['model']}_{row['feature_set']}")
            mc_match = mc_df[(mc_df["candidate"] == key) & (mc_df["benchmark"] == "v1_ref_Logistic_full")]
            mc_p = float(mc_match["p_value"].iloc[0]) if len(mc_match) else np.nan
            new_note = (
                f"对照 v1 full·Logistic@0.5: ΔAcc={row['wf_Accuracy']-ref_clf['wf_Accuracy']:+.4f}, "
                f"ΔBAcc={row['wf_BalancedAccuracy']-ref_clf['wf_BalancedAccuracy']:+.4f}, "
                f"ΔAUC={row['wf_AUC']-ref_clf['wf_AUC']:+.4f}, "
                f"ΔSharpe={row['wf_Sharpe']-ref_clf['wf_Sharpe']:+.3f}, "
                f"ΔMDD={row['wf_MaxDD']-ref_clf['wf_MaxDD']:+.3f}, McNemar p={mc_p:.3f}")
        old_note = str(row["notes"]) if pd.notna(row["notes"]) else ""
        pool_df.at[idx, "notes"] = (old_note + "；" if old_note else "") + new_note

pool_df["_ord_task"] = pool_df["task"].map({"regression": 0, "classification": 1})
pool_df["_ord_row"] = pool_df["row_type"].map({
    "v1_reference": 0, "candidate_top3_val": 1, "exploratory_not_top3": 2, "candidate_val_only": 3})
pool_df = pool_df.sort_values(["_ord_task", "_ord_row", "feature_set", "model"]).drop(
    columns=["_ord_task", "_ord_row"]).reset_index(drop=True)
save_df(pool_df, TRACK, "model_pool_summary.csv")
print("\n[pool] 统一模型池表（WF 已测行）：")
cols_show = ["task", "feature_set", "model", "row_type", "val_screen_time_s",
             "val_RMSE", "val_R2", "val_IC_Spearman", "val_AUC", "val_Accuracy", "val_BalancedAccuracy",
             "wf_RMSE", "wf_R2", "wf_IC_Spearman", "wf_DA", "wf_Accuracy", "wf_BalancedAccuracy",
             "wf_AUC", "wf_Brier", "wf_Sharpe", "wf_MaxDD", "wf_time_s", "verdict"]
print(pool_df[pool_df["wf_tested"]][cols_show].round(4).to_string(index=False))

# 保存 WF 预测（参考 / top3 / 探索性；按任务分开命名，避免同名模型键冲突）
wf_meta_reg = {
    "v1_ref_HistGBDT_price": ("v1_reference", "price", "HistGBDT"),
    "v1_ref_Ridge_price": ("v1_reference", "price", "Ridge"),
    "v1_ref_Ridge_full": ("v1_reference", "full", "Ridge"),
}
for r in top_reg.itertuples():
    wf_meta_reg[f"{r.model}_{r.feature_set}"] = ("candidate_top3_val", r.feature_set, r.model)
wf_meta_clf = {
    "v1_ref_Logistic_full": ("v1_reference", "full", "Logistic"),
    "KNN_price_exploratory": ("exploratory_not_top3", "price", "KNN"),
}
for r in top_clf.itertuples():
    wf_meta_clf[f"{r.model}_{r.feature_set}"] = ("candidate_top3_val", r.feature_set, r.model)
pred_parts = []
for task, dct, meta in [("regression", wf_reg_preds, wf_meta_reg),
                        ("classification", wf_clf_preds, wf_meta_clf)]:
    for key, pf in dct.items():
        if key not in meta:
            continue
        row_type, fs_name, model_name = meta[key]
        g = pf.copy()
        g.insert(0, "key", key)
        g.insert(0, "model", model_name)
        g.insert(0, "feature_set", fs_name)
        g.insert(0, "row_type", row_type)
        g.insert(0, "task", task)
        pred_parts.append(g)
save_df(pd.concat(pred_parts, ignore_index=True), TRACK, "wf_predictions_selected.csv")

# 运行摘要
def _grid_json(specs):
    out = {}
    for name, (_, grid) in specs.items():
        out[name] = {
            "n_grid": len(list(ParameterGrid(grid))),
            "params": {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in grid.items()},
        }
    return out


runtime = time.perf_counter() - T0
summary = {
    "track": TRACK,
    "runtime_sec": round(runtime, 1),
    "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                    "numpy": np.__version__, "pandas": pd.__version__},
    "seed": SEED,
    "sample": {"start": str(sample.index.min().date()), "end": str(sample.index.max().date()),
               "months": int(len(sample)), "train": int(len(train)), "val": int(len(val)),
               "test": int(len(test)), "test_up_rate": float(test["target_dir"].mean()),
               "val_up_rate": float(val["target_dir"].mean())},
    "selection_rule": {
        "regression": "训练集拟合；验证集小网格选参（RMSE 最小）；按验证集最优 RMSE 取 top3 做 WF 测试；另按预注册稳健损失/缩尾对照测试 Huber 与 Ridge/HistGBDT 缩尾。",
        "classification": "训练集拟合；验证集小网格选参（AUC 最大）；按验证集最优 AUC 取 top3 做 WF 测试；price·KNN 列第4，仅作探索性补充并标注不可直接采纳。",
        "leakage": "标准化器/目标标准化器在 Pipeline/TransformedTargetRegressor 内仅用训练折拟合；缩尾阈值每折由训练折标签计算；校准器只用 2002-02 之前验证标签拟合；测试集不参与选参/选阈值/选特征。",
    },
    "grids": {"regression": _grid_json(specs_reg), "classification": _grid_json(specs_clf)},
    "top_reg_by_val": top_reg.to_dict("records"),
    "top_clf_by_val": top_clf.to_dict("records"),
    "sanity_checks": sanity,
    "max_prob_diff_vs_v1_logistic": max_prob_diff,
    "calibration_summary": cal_wide.to_dict("records"),
    "files": [
        "experiments/e_models/run.py",
        "experiments/e_models/RESULTS.md",
        "experiments/e_models/results/val_grid_results.csv",
        "experiments/e_models/results/val_best_by_model.csv",
        "experiments/e_models/results/model_pool_summary.csv",
        "experiments/e_models/results/wf_classifier_thresholds.csv",
        "experiments/e_models/results/wf_predictions_selected.csv",
        "experiments/e_models/results/robust_loss_results.csv",
        "experiments/e_models/results/robust_wf_predictions.csv",
        "experiments/e_models/results/winsor_fold_audit.csv",
        "experiments/e_models/results/huber_alpha_val_curve.csv",
        "experiments/e_models/results/calibration_results.csv",
        "experiments/e_models/results/calibration_by_rule.csv",
        "experiments/e_models/results/calibration_predictions.csv",
        "experiments/e_models/results/calibration_diagnostics.csv",
        "experiments/e_models/results/calibration_reliability.csv",
        "experiments/e_models/results/dm_tests.csv",
        "experiments/e_models/results/mcnemar_tests.csv",
        "experiments/e_models/results/bootstrap_ci.csv",
        "experiments/e_models/results/run_summary.json",
    ],
}
save_json(summary, TRACK, "run_summary.json")
print(f"\n[DONE] runtime={runtime:.1f}s; outputs in experiments/e_models/results/")

