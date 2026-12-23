"""模型定义、验证集调参、静态测试、扩展窗口 walk-forward 与评估指标。

防泄露约定
----------
* 调参：仅在训练集拟合，在验证集选参；测试集不参与。
* 静态测试：用训练集+验证集重训，一次性预测测试集。
* 扩展窗口：预测某年时，训练样本截至该年首个测试月的前一个月（标签此时已实现）。
* 标准化器放在 Pipeline 内，仅在当前训练折上拟合。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, binomtest
from sklearn.base import clone
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_SETS, SEED

TASKS = ["regression", "classification"]
TASK_LABELS = {"regression": "回归", "classification": "分类"}
TARGETS = {"regression": "target_log", "classification": "target_dir"}

MODEL_LABELS = {
    "Ridge": "岭回归",
    "RandomForest": "随机森林",
    "HistGBDT": "HistGBDT",
    "Logistic": "逻辑回归",
    "HistMean": "历史均值",
    "Zero": "零收益",
    "AlwaysUp": "永远看涨",
}


# ---------------------------------------------------------------------------
# 模型池与网格
# ---------------------------------------------------------------------------
def model_specs(task: str) -> dict:
    """返回 {模型名: (estimator, 超参数网格)}。"""
    if task == "regression":
        return {
            "Ridge": (
                Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
                {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
            ),
            "RandomForest": (
                RandomForestRegressor(
                    n_estimators=300, random_state=SEED, n_jobs=-1,
                ),
                {"max_depth": [4, 8, None], "min_samples_leaf": [5, 15]},
            ),
            "HistGBDT": (
                HistGradientBoostingRegressor(
                    early_stopping=False, random_state=SEED, min_samples_leaf=20,
                ),
                {
                    "learning_rate": [0.03, 0.05, 0.1],
                    "max_depth": [2, 3],
                    "max_iter": [100, 200],
                },
            ),
        }
    return {
        "Logistic": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(
                    max_iter=2000, solver="lbfgs", random_state=SEED,
                )),
            ]),
            {"model__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=300, random_state=SEED, n_jobs=-1,
            ),
            {"max_depth": [4, 8, None], "min_samples_leaf": [5, 15]},
        ),
        "HistGBDT": (
            HistGradientBoostingClassifier(
                early_stopping=False, random_state=SEED, min_samples_leaf=20,
            ),
            {
                "learning_rate": [0.03, 0.05, 0.1],
                "max_depth": [2, 3],
                "max_iter": [100, 200],
            },
        ),
    }


# ---------------------------------------------------------------------------
# 评估指标
# ---------------------------------------------------------------------------
def reg_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ic_p = pearsonr(y_true, y_pred)[0] if np.std(y_pred) > 0 else np.nan
    ic_s = spearmanr(y_true, y_pred)[0] if np.std(y_pred) > 0 else np.nan
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "IC_Pearson": float(ic_p),
        "IC_Spearman": float(ic_s),
        "DA": float(np.mean((y_pred > 0) == (y_true > 0))),
    }


def clf_metrics(y_true, prob_up, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    prob_up = np.asarray(prob_up, dtype=float)
    pred = (prob_up >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Accuracy": float(accuracy_score(y_true, pred)),
        "BalancedAccuracy": float(balanced_accuracy_score(y_true, pred)),
        "Precision": float(precision_score(y_true, pred, zero_division=0)),
        "Recall": float(recall_score(y_true, pred, zero_division=0)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "AUC": float(roc_auc_score(y_true, prob_up)),
        "Brier": float(brier_score_loss(y_true, prob_up)),
        "PredUpRate": float(pred.mean()),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


# ---------------------------------------------------------------------------
# 验证集调参
# ---------------------------------------------------------------------------
def _predict_est(est, X, task: str):
    if task == "regression":
        return est.predict(X)
    return est.predict_proba(X)[:, 1]


def tune_on_validation(train: pd.DataFrame, val: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """对每个 (任务, 特征集, 模型) 在验证集上穷举小网格。

    选择标准：回归取验证 RMSE 最小；分类取验证 ROC-AUC 最大。
    """
    rows = []
    best_params = {}
    for task in TASKS:
        y_train = train[TARGETS[task]]
        y_val = val[TARGETS[task]]
        for fs_name, cols in FEATURE_SETS.items():
            X_train, X_val = train[cols], val[cols]
            for model_name, (base, grid) in model_specs(task).items():
                best_key = None
                best_score = -np.inf
                best_row = None
                for params in ParameterGrid(grid):
                    est = clone(base).set_params(**params)
                    est.fit(X_train, y_train)
                    pred = _predict_est(est, X_val, task)
                    if task == "regression":
                        m = reg_metrics(y_val, pred)
                        score = -m["RMSE"]
                    else:
                        m = clf_metrics(y_val, pred)
                        score = m["AUC"]
                    row = {
                        "任务": TASK_LABELS[task],
                        "特征集": fs_name,
                        "模型": model_name,
                        "模型中文": MODEL_LABELS[model_name],
                        "参数": str(params),
                        "选择指标": "RMSE(越小越好)" if task == "regression" else "AUC(越大越好)",
                        "是否最优": False,
                    }
                    row.update(m)
                    rows.append(row)
                    if score > best_score:
                        best_score = score
                        best_key = params
                        best_row = row
                best_params[(task, fs_name, model_name)] = best_key
                if best_row is not None:
                    best_copy = dict(best_row)
                    best_copy["是否最优"] = True
                    rows.append(best_copy)
    tune_df = pd.DataFrame(rows)
    tune_df["是否最优"] = tune_df["是否最优"].fillna(False).astype(bool)
    return tune_df, best_params


# ---------------------------------------------------------------------------
# 基线
# ---------------------------------------------------------------------------
def _baseline_rows(task: str, fit_df: pd.DataFrame, pred_index, feature_set="none"):
    """生成静态/单年基线的预测行。"""
    from src.config import FEATURE_GROUPS, FEATURE_SETS

    if task == "regression":
        hist_mean = float(fit_df["target_log"].mean())
        specs = [("HistMean", np.full(len(pred_index), hist_mean)),
                 ("Zero", np.zeros(len(pred_index)))]
        out = []
        for name, pred in specs:
            out.append(pd.DataFrame({
                "task": task, "feature_set": feature_set, "model": name,
                "date": pred_index, "pred": pred,
                "pred_class": (pred > 0).astype(int),
            }))
        return out
    prior = float(fit_df["target_dir"].mean())
    return [pd.DataFrame({
        "task": task, "feature_set": feature_set, "model": "AlwaysUp",
        "date": pred_index, "pred": np.full(len(pred_index), prior),
        "pred_class": np.ones(len(pred_index), dtype=int),
    })]


def _attach_actuals(pred_df: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    out = pred_df.copy()
    out["target_log"] = sample.loc[out["date"], "target_log"].to_numpy()
    out["target_simple"] = sample.loc[out["date"], "target_simple"].to_numpy()
    out["target_dir"] = sample.loc[out["date"], "target_dir"].to_numpy().astype(int)
    out["model_label"] = out["model"].map(MODEL_LABELS).fillna(out["model"])
    out["feature_set_label"] = out["feature_set"].map(
        {"price": "仅价格", "price_val": "价格+估值", "full": "全量", "none": "基线"}
    )
    return out


def baseline_predictions(fit_df: pd.DataFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
    """基线在给定预测集上的预测（用于验证/静态测试）。"""
    parts = []
    for task in TASKS:
        parts.extend(_baseline_rows(task, fit_df, pred_df.index))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# 静态测试
# ---------------------------------------------------------------------------
def run_static(sample, train, val, test, best_params) -> pd.DataFrame:
    """训练+验证重训后，一次性预测测试集。返回长表预测结果。"""
    from src.config import FEATURE_SETS

    fit_df = pd.concat([train, val])
    parts = []
    # 基线
    for task in TASKS:
        parts.extend(_baseline_rows(task, fit_df, test.index))
    # 学习模型
    for task in TASKS:
        y_fit = fit_df[TARGETS[task]]
        for fs_name, cols in FEATURE_SETS.items():
            for model_name, (base, _) in model_specs(task).items():
                params = best_params[(task, fs_name, model_name)]
                est = clone(base).set_params(**params)
                est.fit(fit_df[cols], y_fit)
                pred = _predict_est(est, test[cols], task)
                pred_class = (pred > 0).astype(int) if task == "regression" else (pred >= 0.5).astype(int)
                parts.append(pd.DataFrame({
                    "task": task, "feature_set": fs_name, "model": model_name,
                    "date": test.index, "pred": pred, "pred_class": pred_class,
                }))
    preds = pd.concat(parts, ignore_index=True)
    return _attach_actuals(preds, sample)


# ---------------------------------------------------------------------------
# 扩展窗口 walk-forward
# ---------------------------------------------------------------------------
def run_walk_forward(sample, train, val, test, best_params) -> pd.DataFrame:
    """测试期按自然年重训（扩展窗口）。

    预测 Y 年时，训练样本截至该年首个测试月的前一个月；
    即只使用预测时点已实现标签的全部历史数据。
    """
    from src.config import FEATURE_SETS

    years = sorted(test.index.year.unique())
    parts = []
    for year in years:
        test_year = test[test.index.year == year]
        first_month = test_year.index.min()
        train_end = first_month - pd.DateOffset(months=1)
        fit_df = sample.loc[:train_end]
        pred_index = test_year.index

        # 基线
        for task in TASKS:
            parts.extend(_baseline_rows(task, fit_df, pred_index))

        # 学习模型
        for task in TASKS:
            y_fit = fit_df[TARGETS[task]]
            for fs_name, cols in FEATURE_SETS.items():
                for model_name, (base, _) in model_specs(task).items():
                    params = best_params[(task, fs_name, model_name)]
                    est = clone(base).set_params(**params)
                    est.fit(fit_df[cols], y_fit)
                    pred = _predict_est(est, test_year[cols], task)
                    pred_class = ((pred > 0) if task == "regression" else (pred >= 0.5)).astype(int)
                    parts.append(pd.DataFrame({
                        "task": task, "feature_set": fs_name, "model": model_name,
                        "date": pred_index, "pred": pred, "pred_class": pred_class,
                    }))
    preds = pd.concat(parts, ignore_index=True)
    return _attach_actuals(preds, sample)


# ---------------------------------------------------------------------------
# 汇总评估
# ---------------------------------------------------------------------------
def evaluate_predictions(pred_df: pd.DataFrame, task: str) -> pd.DataFrame:
    """对某任务的预测长表按 (feature_set, model) 汇总指标。"""
    sub = pred_df[pred_df["task"] == task]
    rows = []
    for (fs, model), g in sub.groupby(["feature_set", "model"], sort=False):
        g = g.sort_values("date")
        if task == "regression":
            m = reg_metrics(g["target_log"], g["pred"])
        else:
            m = clf_metrics(g["target_dir"], g["pred"])
        row = {
            "任务": TASK_LABELS[task],
            "特征集": fs,
            "特征集中文": g["feature_set_label"].iloc[0],
            "模型": model,
            "模型中文": g["model_label"].iloc[0],
            "样本月数": len(g),
        }
        row.update(m)
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_all(pred_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return evaluate_predictions(pred_df, "regression"), evaluate_predictions(pred_df, "classification")


# ---------------------------------------------------------------------------
# 最优配置选择（按验证集指标，不看测试集）
# ---------------------------------------------------------------------------
def select_best_configs(tune_df: pd.DataFrame) -> dict:
    """从调参结果中按验证集指标选出最优回归/分类配置（排除基线）。"""
    import ast
    df = tune_df[tune_df["是否最优"]].copy()
    result = {}
    reg = df[df["任务"] == "回归"].copy()
    row = reg.loc[reg["RMSE"].idxmin()]
    result["regression"] = {
        "feature_set": row["特征集"], "model": row["模型"],
        "params": ast.literal_eval(row["参数"]), "val_score": float(row["RMSE"]),
    }
    clf = df[df["任务"] == "分类"].copy()
    row = clf.loc[clf["AUC"].idxmax()]
    result["classification"] = {
        "feature_set": row["特征集"], "model": row["模型"],
        "params": ast.literal_eval(row["参数"]), "val_score": float(row["AUC"]),
    }
    return result


# ---------------------------------------------------------------------------
# 特征重要性 / 系数 / 统计检验
# ---------------------------------------------------------------------------
def permutation_importance_table(train, val, task, fs_name, model_name, params):
    """在验证集上计算置换重要性（不碰测试集）。"""
    from src.config import FEATURE_LABELS

    cols = FEATURE_SETS[fs_name]
    base, _ = model_specs(task)[model_name]
    est = clone(base).set_params(**params)
    est.fit(train[cols], train[TARGETS[task]])
    scoring = "neg_root_mean_squared_error" if task == "regression" else "roc_auc"
    res = permutation_importance(
        est, val[cols], val[TARGETS[task]], scoring=scoring,
        n_repeats=10, random_state=SEED, n_jobs=1,
    )
    df = pd.DataFrame({
        "任务": TASK_LABELS[task],
        "特征": cols,
        "特征中文": [FEATURE_LABELS[c] for c in cols],
        "重要性": res.importances_mean,
        "标准差": res.importances_std,
    }).sort_values("重要性", ascending=False).reset_index(drop=True)
    return df


def linear_coefficients(train, task, fs_name="full"):
    """标准化线性模型系数（训练集拟合，供解释用）。"""
    from src.config import FEATURE_LABELS

    cols = FEATURE_SETS[fs_name]
    if task == "regression":
        est = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))])
        y = train["target_log"]
        name = "Ridge"
    else:
        est = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=2000, solver="lbfgs", random_state=SEED))])
        y = train["target_dir"]
        name = "Logistic"
    est.fit(train[cols], y)
    coefs = est.named_steps["model"].coef_.ravel()
    return pd.DataFrame({
        "任务": TASK_LABELS[task],
        "模型": name,
        "特征": cols,
        "特征中文": [FEATURE_LABELS[c] for c in cols],
        "标准化系数": coefs,
    }).sort_values("标准化系数", key=np.abs, ascending=False).reset_index(drop=True)


def vif_table(sample: pd.DataFrame) -> pd.DataFrame:
    """方差膨胀因子：检查 18 个特征的多重共线性。"""
    from sklearn.linear_model import LinearRegression
    from src.config import FEATURE_SETS

    cols = FEATURE_SETS["full"]
    X = sample[cols].astype(float)
    rows = []
    for col in cols:
        others = [c for c in cols if c != col]
        lr = LinearRegression().fit(X[others], X[col])
        r2 = lr.score(X[others], X[col])
        vif = np.inf if r2 >= 1 else 1.0 / (1.0 - r2)
        rows.append({"特征": col, "VIF": vif, "R2": r2})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def mcnemar_test(y_true, pred_a, pred_b):
    """配对 McNemar 检验：比较两个分类器的正确/错误模式。返回 (b, c, p)。"""
    y_true = np.asarray(y_true)
    a_ok = np.asarray(pred_a) == y_true
    b_ok = np.asarray(pred_b) == y_true
    b = int(np.sum(a_ok & ~b_ok))   # A 对 B 错
    c = int(np.sum(~a_ok & b_ok))   # A 错 B 对
    if b + c == 0:
        return b, c, 1.0
    p = float(binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)
    return b, c, p


def diebold_mariano(y_true, pred_a, pred_b):
    """Diebold-Mariano 检验（1 期水平，平方误差损失）。A 优于 B 时统计量 < 0。"""
    y_true = np.asarray(y_true, dtype=float)
    ea = (y_true - np.asarray(pred_a, dtype=float)) ** 2
    eb = (y_true - np.asarray(pred_b, dtype=float)) ** 2
    d = ea - eb
    n = len(d)
    mean_d = d.mean()
    var_d = d.var(ddof=1)
    if var_d <= 0:
        return float(mean_d), 1.0
    stat = mean_d / np.sqrt(var_d / n)
    from scipy.stats import t as t_dist
    p = float(2 * (1 - t_dist.cdf(abs(stat), df=n - 1)))
    return float(stat), p

def validation_table(tune_df: pd.DataFrame, train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """把验证集最优超参数与基线汇总为一张展示表。"""
    from src.config import FEATURE_SET_LABELS

    rows = []
    best_rows = tune_df[tune_df["是否最优"]].copy()
    for _, r in best_rows.iterrows():
        row = {
            "任务": r["任务"], "特征集": r["特征集"],
            "特征集中文": FEATURE_SET_LABELS[r["特征集"]],
            "模型": r["模型"], "模型中文": r["模型中文"],
            "参数": r["参数"], "样本月数": len(val),
        }
        for c in ["RMSE", "MAE", "R2", "IC_Pearson", "IC_Spearman", "DA",
                  "Accuracy", "BalancedAccuracy", "Precision", "Recall", "F1",
                  "AUC", "Brier", "PredUpRate"]:
            if c in r and pd.notna(r[c]):
                row[c] = r[c]
        rows.append(row)
    hm = train["target_log"].mean()
    prior = train["target_dir"].mean()
    for name, m in {
        "HistMean": reg_metrics(val["target_log"], np.full(len(val), hm)),
        "Zero": reg_metrics(val["target_log"], np.zeros(len(val))),
    }.items():
        rows.append({"任务": "回归", "特征集": "none", "特征集中文": "基线",
                     "模型": name, "模型中文": MODEL_LABELS[name], "参数": "—",
                     "样本月数": len(val), **m})
    m = clf_metrics(val["target_dir"], np.full(len(val), prior))
    rows.append({"任务": "分类", "特征集": "none", "特征集中文": "基线",
                 "模型": "AlwaysUp", "模型中文": MODEL_LABELS["AlwaysUp"], "参数": "—",
                 "样本月数": len(val), **m})
    return pd.DataFrame(rows)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二项比例的 Wilson 95% 置信区间。"""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return (center - half, center + half)

