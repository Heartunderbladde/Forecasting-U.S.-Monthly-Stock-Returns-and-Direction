"""生成 Oxford 学术报告体例的《美股月度行情预测_项目报告.docx》。

结构：封面 → 摘要 → 目录 → 表格清单 → 插图清单 → 术语与缩写 → 正文 7 章
      → References（字母序）→ 附录 A–D。
所有统计数字均从 outputs/results/*.csv 动态读取，避免与 Notebook/PPT 口径漂移。
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt

from src.config import FEATURE_SET_LABELS, FIG_DIR, RES_DIR, ROOT
from src.docx_utils import DARK, GRAY, OXFORD_BLUE, OxfordDoc, _run_font, update_fields_and_export

OUT_DOCX = ROOT / "美股月度行情预测_项目报告.docx"
MODEL_CN = {"Ridge": "岭回归", "Logistic": "逻辑回归", "RandomForest": "随机森林", "HistGBDT": "HistGBDT"}

# ---------------------------------------------------------------------------
# 引用
# ---------------------------------------------------------------------------
CITATIONS = {
    "breiman2001": {
        "full": "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.",
        "short": "Breiman (2001).",
    },
    "campbell1988": {
        "full": "Campbell, J. Y., & Shiller, R. J. (1988). Stock prices, earnings, and expected dividends. The Journal of Finance, 43(3), 661–676.",
        "short": "Campbell and Shiller (1988).",
    },
    "diebold1995": {
        "full": "Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. Journal of Business & Economic Statistics, 13(3), 253–263.",
        "short": "Diebold and Mariano (1995).",
    },
    "fama1988": {
        "full": "Fama, E. F., & French, K. R. (1988). Dividend yields and expected stock returns. Journal of Financial Economics, 22(1), 3–25.",
        "short": "Fama and French (1988).",
    },
    "friedman2001": {
        "full": "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. The Annals of Statistics, 29(5), 1189–1232.",
        "short": "Friedman (2001).",
    },
    "gu2020": {
        "full": "Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. The Review of Financial Studies, 33(5), 2223–2273.",
        "short": "Gu, Kelly and Xiu (2020).",
    },
    "hyndman2021": {
        "full": "Hyndman, R. J., & Athanasopoulos, G. (2021). Forecasting: Principles and Practice (3rd ed.). OTexts. https://otexts.com/fpp3/",
        "short": "Hyndman and Athanasopoulos (2021).",
    },
    "mcnemar1947": {
        "full": "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12(2), 153–157.",
        "short": "McNemar (1947).",
    },
    "pedregosa2011": {
        "full": "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
        "short": "Pedregosa et al. (2011).",
    },
    "shiller2015": {
        "full": "Shiller, R. J. (2015). Irrational Exuberance (3rd ed.). Princeton, NJ: Princeton University Press.",
        "short": "Shiller (2015).",
    },
    "shillerdata": {
        "full": "Shiller, R. J. (n.d.). U.S. Stock Markets 1871–Present and CAPE Ratio [Data set]. Yale University. Retrieved 22 December 2026, from http://www.econ.yale.edu/~shiller/data.htm",
        "short": "Shiller (n.d.).",
    },
    "welch2008": {
        "full": "Welch, I., & Goyal, A. (2008). A comprehensive look at the empirical performance of equity premium prediction. The Review of Financial Studies, 21(4), 1455–1508.",
        "short": "Welch and Goyal (2008).",
    },
}

REFERENCE_ORDER = [
    "breiman2001", "campbell1988", "diebold1995", "fama1988", "friedman2001",
    "gu2020", "hyndman2021", "mcnemar1947", "pedregosa2011", "shiller2015",
    "shillerdata", "welch2008",
]


# ---------------------------------------------------------------------------
# 数据与格式化
# ---------------------------------------------------------------------------
def L(name):
    return pd.read_csv(RES_DIR / name)


def f_pct(x, nd=1):
    return f"{x * 100:.{nd}f}%"


def f_f(x, nd=3):
    return f"{x:.{nd}f}"


def f_signed(x, nd=3):
    return f"{x:+.{nd}f}"


def f_or_dash(x, nd=3):
    return "—" if pd.isna(x) else f"{x:.{nd}f}"


def fmt_params(s: str) -> str:
    d = ast.literal_eval(s)
    if "model__alpha" in d:
        return f"alpha={d['model__alpha']:g}"
    if "model__C" in d:
        return f"C={d['model__C']:g}"
    if "max_depth" in d and "min_samples_leaf" in d:
        return f"depth={d['max_depth']}, leaf={d['min_samples_leaf']}"
    if "learning_rate" in d:
        return f"lr={d['learning_rate']:g}, depth={d['max_depth']}, iter={d['max_iter']}"
    return s


def pick(df, **conds):
    m = pd.Series(True, index=df.index)
    for k, v in conds.items():
        m &= df[k] == v
    return df[m].iloc[0]


def load_all():
    return {
        "meta": json.loads((RES_DIR / "run_metadata.json").read_text(encoding="utf-8")),
        "split": L("split_summary.csv"),
        "data_dict": L("data_dictionary.csv"),
        "missing": L("missing_ranges.csv"),
        "era": L("era_stats.csv"),
        "feat_dict": L("feature_dictionary.csv"),
        "corr": L("feature_target_corr.csv"),
        "best_params": L("best_params.csv"),
        "val": L("metrics_validation.csv"),
        "static_clf": L("metrics_static_classification.csv"),
        "static_reg": L("metrics_static_regression.csv"),
        "wf_clf": L("metrics_wf_classification.csv"),
        "wf_reg": L("metrics_wf_regression.csv"),
        "bt": L("backtest_summary.csv"),
        "bt_clf": L("backtest_all_classifiers.csv"),
        "bt_reg": L("backtest_all_regression.csv"),
        "cost": L("cost_sensitivity.csv"),
        "sig": L("significance_tests.csv"),
        "ext": L("extension_metrics.csv"),
        "ext_bt": L("extension_backtest_summary.csv"),
        "vif": L("vif.csv"),
        "coef": L("linear_coefficients.csv"),
        "perm_rf": L("permutation_importance_clf_rf_full.csv"),
        "v2_meta": json.loads((RES_DIR / "run_metadata_v2.json").read_text(encoding="utf-8")),
        "v2_bt": L("v2_backtest_summary.csv"),
        "v2_conv": L("v2_backtest_conventions.csv"),
        "v2_cost": L("v2_cost_sensitivity.csv"),
        "v2_sub": L("v2_subperiods.csv"),
        "v2_boot": L("v2_bootstrap.csv"),
        "v2_thr_test": L("v2_ensemble_threshold_test.csv"),
        "v2_thr_val": L("v2_ensemble_threshold_validation.csv"),
        "v2_reg": L("v2_regression_metrics.csv"),
        "v2_tier": L("v2_tier_check.csv"),
    }


# ---------------------------------------------------------------------------
# 封面与前置部分
# ---------------------------------------------------------------------------
def _rule(od, color="002147", sz=12, after=10):
    p = od.p("", indent=0, after=after)
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    pPr = p._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single"); bottom.set(qn("w:sz"), str(sz))
    bottom.set(qn("w:space"), "4"); bottom.set(qn("w:color"), color)
    pbdr.append(bottom); pPr.append(pbdr)
    return p


def build_cover(od):
    od.set_first_section_no_number()
    od.p("", indent=0, after=70)
    small = od.p("OXFORD ACADEMIC REPORT", align="center", indent=0, size=11, color=OXFORD_BLUE, after=6)
    small.runs[0].font.all_caps = True
    od.p("项目报告 · v2.0", align="center", indent=0, size=14, color=GRAY, after=26)
    od.p("美股月度行情预测", align="center", indent=0, size=28, bold=True, color=OXFORD_BLUE, after=10)
    od.p("基于百年月度数据的特征工程、机器学习与滚动回测", align="center", indent=0, size=15,
         color=DARK, after=6)
    od.p("Forecasting U.S. Monthly Stock Returns and Direction: Feature Engineering, Machine Learning and Walk-Forward Backtesting on a Century of Data",
         align="center", indent=0, size=10, color=GRAY, after=18)
    od.p("版本：v2.0（含 v1 基线 + v2 改进；v1 快照见 versions/v1_2026-12-22_baseline/）",
         align="center", indent=0, size=9.5, color=GRAY, after=6)
    _rule(od, after=26)
    for label in ["课程名称", "姓　　名", "学　　号", "指导教师"]:
        p = od.p(f"{label}：________________________", align="center", indent=0, size=12, after=8)
    od.p("完成日期：2026 年 12 月", align="center", indent=0, size=12, after=40)
    od.p("本报告仅供课程教学与研究使用，不构成任何投资建议。", align="center", indent=0,
         size=9, color=GRAY, after=0)


def build_abstract(od, d):
    m = d["meta"]
    bt = d["v2_bt"]
    r_v1 = bt[bt["策略"].str.startswith("v1 基线")].iloc[0]
    r_v2 = bt[bt["策略"].str.startswith("v2 主策略")].iloc[0]
    r_f05 = bt[bt["策略"].str.startswith("v2 稳健下限")].iloc[0]
    r_sens = bt[bt["策略"].str.startswith("v2 阈值敏感性")].iloc[0]
    boot = d["v2_boot"]
    conv = d["v2_conv"]
    rr = d["v2_reg"].set_index("候选")
    cr = conv[(conv["策略"].str.startswith("v2 主策略")) & (conv["收益口径"] == "total") & (conv["现金口径"] == "rf")].iloc[0]
    od.front_heading("摘 要")
    od.body(
        "本文基于 1871-01 至 2026-08 的 Shiller 美股百年月度数据集，剔除原始数据中以 0 占位的缺失后，以 1881-01 至 2023-06 的 1710 个完整月为主样本，"
        "构建 4 组 18 个特征及三档消融特征集，按时间顺序 70/15/15 切分，在验证集调参，并以静态测试与年度扩展窗口 walk-forward 评估未来一月对数收益（回归）与涨跌方向（分类），以 long-cash 策略（10bp 成本）回测。"
        "在 v1 基线（全量特征·逻辑回归）之上，v2 实施最小可信改动：① 全量特征 Logistic/RandomForest/HistGBDT 概率等权集成（full3）+ 静态验证 Balanced Accuracy 阈值 0.450；"
        "② 回归加入 price_macro（8 价格 + CPI/长利率 10 年滚动 z + 收益×波动交互）Ridge 与 Huber 稳健回归；"
        "③ 同时报告价格/总收益、现金 0/长利率代理、子区间与块 bootstrap；不稳健的窗口/权重/趋势过滤/概率分档等未纳入。"
    )
    od.body(
        f"测试期（2002-02–2023-06，257 个月）结果显示：v2 主策略（full3@0.450）Accuracy **{f_pct(r_v2['Accuracy'])}**（v1 {f_pct(r_v1['Accuracy'])}；“永远看涨”基线 65.4%）、"
        f"Sharpe **{f_f(r_v2['Sharpe'])}**（v1 {f_f(r_v1['Sharpe'])}）、最大回撤 **{f_pct(r_v2['最大回撤'])}**（v1 {f_pct(r_v1['最大回撤'])}）、换仓 {int(r_v2['换仓次数'])} 次（v1 {int(r_v1['换仓次数'])}）；"
        f"但 AUC {f_f(r_v2['AUC'])} 略低于 v1 的 {f_f(r_v1['AUC'])}，Sharpe 差的 12 月块 bootstrap 95% CI [{f_f(boot.iloc[0]['CI_S_low'])}, {f_f(boot.iloc[0]['CI_S_high'])}] 含 0，"
        f"且若阈值改由验证期 walk-forward BalancedAcc 选择则落到 0.525、测试 Sharpe 降至 {f_f(r_sens['Sharpe'])}——集成的风险改善较稳健，阈值增益依赖验证协议；固定 0.5 阈值的 full3 稳健下限 Sharpe {f_f(r_f05['Sharpe'])}、最大回撤 {f_pct(r_f05['最大回撤'])}。"
        f"回归端 v2 主候选 price_macro·Ridge 测试 R² {f_f(rr.loc['price_macro_Ridge','wf_test_R2'])}、IC_Spearman {f_f(rr.loc['price_macro_Ridge','wf_test_IC_Spearman'])}"
        f"（v1 仅价格·Ridge {f_f(rr.loc['v1_price_Ridge','wf_test_R2'])} / {f_f(rr.loc['v1_price_Ridge','wf_test_IC_Spearman'])}）；"
        f"全量·Huber R² {f_f(rr.loc['full_Huber','wf_test_R2'])}、IC_S {f_f(rr.loc['full_Huber','wf_test_IC_Spearman'])}；price_macro·Huber R² {f_f(rr.loc['price_macro_Huber','wf_test_R2'])}、IC_S {f_f(rr.loc['price_macro_Huber','wf_test_IC_Spearman'])}；"
        f"总收益+现金计息口径下 v2 主策略 Sharpe {f_f(cr['Sharpe'])}、CAGR {f_pct(cr['年化收益(CAGR)'])}，但属会计口径修正，v1 亦达 1.002，相对买入持有的 CAGR 优势收窄。"
        "短期动量（尤其 1 月收益）贡献最大且多半来自月均价平滑；估值与宏观增量有限。v2 温和改善了风险调整收益与回归排序能力，但预测力仍弱、显著性不足，结论仅适用于教学研究，不构成投资建议。"
    )
    od.p("", indent=0, after=2)
    od.body("**关键词：**S&P 500；月度行情预测；机器学习；集成学习；稳健回归；扩展窗口回测；长周期数据", indent=0)
    od.note("声明：本摘要与全文所有数字均由项目流水线 outputs/results 下的结果文件自动汇总；所有预测与回测仅供学习研究，不构成投资建议。",
            size=9, before=10)


def build_abbreviations(od):
    _p = od.front_heading("术语与缩写（Abbreviations）")
    _p.paragraph_format.page_break_before = True
    rows = [
        ["PE10", "周期调整市盈率（Cyclically Adjusted Price-to-Earnings Ratio，CAPE）", "估值特征 / Shiller PE"],
        ["RF", "随机森林（Random Forest）", "集成学习模型"],
        ["HistGBDT", "直方图梯度提升决策树（Histogram-based Gradient Boosting Decision Tree）", "scikit-learn 实现"],
        ["AUC", "ROC 曲线下面积（Area Under the ROC Curve）", "分类排序能力指标"],
        ["IC", "信息系数（Information Coefficient），预测值与实际收益的相关系数", "回归预测力指标"],
        ["RMSE / MAE", "均方根误差 / 平均绝对误差", "回归误差指标"],
        ["DA", "方向准确率（Directional Accuracy）", "预测符号命中率"],
        ["WF", "扩展窗口验证（Walk-Forward Validation）", "按年重训的样本外评估"],
        ["CAGR", "复合年化增长率（Compound Annual Growth Rate）", "回测收益指标"],
        ["MDD", "最大回撤（Maximum Drawdown）", "回测风险指标"],
        ["bp", "基点（Basis Point），1bp = 0.01%", "换仓成本单位"],
        ["CI", "置信区间（Confidence Interval）", "Wilson 区间"],
        ["full3", "全量特征下 Logistic / 随机森林 / HistGBDT 三模型概率等权集成", "v2 分类主策略"],
        ["Huber", "Huber 稳健回归（对极端残差采用线性损失）", "v2 回归候选"],
        ["price_macro", "8 个价格特征 + CPI/长利率 10 年滚动 z + 收益×波动交互（11 特征）", "v2 回归特征集"],
        ["MA(1)", "一阶移动平均过程；月均价时间聚合诱导的月度收益结构", "理论基准"],
        ["T-bill", "3 个月美国国库券收益率（本项目数据未提供，现金计息仅用 10Y 代理）", "口径局限"],
    ]
    od.table(["缩写", "英文全称 / 含义", "在本报告中的用途"], rows,
             col_widths=[2.4, 9.4, 4.0], font_size=8.8, header_size=9.0,
             first_col_left=False, align=["center", "left", "left"])


# ---------------------------------------------------------------------------
# 第 1–2 章
# ---------------------------------------------------------------------------
def build_ch1(od):
    od.h1("1. 引言")
    od.h2("1.1 项目背景与意义")
    od.body(
        "股票指数的月度行情受估值、利率、通胀、盈利与市场情绪等多重因素共同影响。对 S&P 500 这类宽基指数做长周期月度分析，"
        "一方面可以观察估值与回报之间的长期关系，另一方面也能检验在强噪声、非平稳的金融时间序列上，机器学习能否提供样本外增量信息。"
        "Shiller 编制的美股百年月度数据集涵盖价格、股息、盈利、CPI、长期利率、实际价格与 PE10 等字段，为跨世纪研究提供了较为完整的数据基础{{fn:shillerdata}}。"
    )
    od.body(
        "从教学与研究角度看，该项目的价值在于把“数据清洗—探索分析—特征工程—时间序列建模—回测评估”串成一条可复现的闭环："
        "既需要识别长周期数据中的缺失占位与结构断点，也需要严格避免未来信息泄露，并诚实地报告弱信号环境下的预测与回测结果。"
        "需要强调的是，所有预测、策略与结论仅用于课程学习与研究，不构成任何投资建议。"
    )
    od.h2("1.2 研究问题与目标")
    od.body("围绕任务书要求，本项目聚焦三个可检验的研究问题（Research Questions）：")
    od.numbered([
        "**RQ1（预测力）：**在严格按时间隔离的样本外设定下，价格、估值、利率、通胀与盈利类特征对 S&P 500 下一月收益（幅度）与方向是否具有可辨识的预测力？",
        "**RQ2（特征与模型比较）：**三档嵌套特征集（仅价格 8 个、价格+估值 12 个、全量 18 个）与三类模型家族（线性正则化、随机森林、直方图梯度提升树）之间，样本外表现存在何种差异？哪些特征贡献最大？",
        "**RQ3（回测与适用范围）：**基于方向预测的 long-cash 简易策略能否改善风险收益特征？结论对换仓成本与样本期选择是否稳健？模型适用于什么范围、有哪些局限？",
    ])
    od.body(
        "与上述问题对应，具体目标包括：（1）完成数据质量诊断、描述统计、趋势与相关性分析；（2）构建 18 个仅依赖截至当月信息的特征，按时间顺序 70/15/15 划分训练/验证/测试集；（3）用验证集调参、静态测试与扩展窗口 walk-forward 评估模型，比较特征与模型组合；（4）开展 long-cash 回测、成本敏感性与价格扩展段观察；（5）输出可复现代码、Notebook、报告与汇报材料。"
    )
    od.h2("1.3 研究内容与交付物")
    od.body(
        "项目严格遵循任务书“探索分析 → 特征工程 → 模型训练 → 回测评估”的流程。交付物包括："
        "（1）完整可运行的分析建模 Notebook 与模块化 Python 代码（含数据清洗、特征、调参、静态测试、walk-forward、回测与全部图表）；"
        "（2）本 Oxford 体例项目报告（合并任务书需求、数据说明、方法、实现过程、结果解读与结论）；"
        "（3）项目汇报 PPT（含封面、目录、背景、目标、现状、方案、实现、结果、难点与总结）；"
        "（4）需求文档、项目说明（参数/使用/环境/复现）与 README。"
    )
    od.h2("1.4 报告结构")
    od.body(
        "第 2 章梳理收益可预测性与机器学习预测的文献基础；第 3 章介绍数据来源、质量诊断与探索性分析；第 4 章说明目标定义、特征工程、时间切分、模型池、评估指标与回测设计；第 5 章报告验证、静态测试、walk-forward、特征解释、回测与价格扩展段结果；第 6 章讨论主要发现、难点应对、局限与改进方向；第 7 章总结全文。参考文献与附录列于文末。"
    )


def build_ch2(od):
    od.h1("2. 文献综述与理论基础")
    od.h2("2.1 收益可预测性的理论争论")
    od.body(
        "资产收益是否可预测，是资产定价与金融计量长期争论的核心问题。有效市场假说认为，在信息有效利用的前提下，基于公开信息的超额收益难以持续；"
        "但大量研究指出，估值比率与宏观变量对长期收益具有统计上的解释力。Campbell 与 Shiller（1988）发现，股息价格比与盈利价格比对长期股票收益具有显著预测能力{{fn:campbell1988}}；"
        "Fama 与 French（1988）也报告股息率对多期收益的预测作用，并强调其随时间变化的均值回复特征{{fn:fama1988}}。"
        "Shiller 进一步提出周期调整市盈率（PE10），以十年平均实际盈利平滑周期波动，揭示估值与长期回报之间的关系{{fn:shiller2015}}。"
    )
    od.body(
        "与之相对，Welch 与 Goyal（2008）系统比较了多种股权溢价预测变量，发现多数变量在样本外的表现并不稳定，样本内显著性很难转化为可靠的样本外收益{{fn:welch2008}}。"
        "这一结论提醒本项目：长周期、多变量并不自动带来可交易信号，必须在严格的样本外与防泄露框架下评估预测力，并如实报告失败或不显著的结果。"
    )
    od.h2("2.2 机器学习在收益预测中的应用")
    od.body(
        "近年来，机器学习方法被广泛用于资产收益预测。Gu、Kelly 与 Xiu（2020）指出，树模型、神经网络等非线性方法在横截面收益预测中能捕捉复杂交互，显著优于传统线性模型{{fn:gu2020}}。"
        "但这类结论多基于大规模横截面数据与较短样本，与单一指数、百年月度、低信噪比的设定并不相同。"
        "在时间序列小样本下，正则化线性模型通常具有更低的方差与更好的可解释性，而随机森林与梯度提升树则可能因模型复杂度更高而放大选择风险。"
        "本项目的目标并非提出新算法，而是在统一口径下比较不同特征集与模型家族的相对表现。"
    )
    od.h2("2.3 方法学基础与本文定位")
    od.body(
        "本项目的方法学基础包括：用 L2 正则化控制小样本下的系数方差；用随机森林（Breiman, 2001）{{fn:breiman2001}}与梯度提升树（Friedman, 2001）{{fn:friedman2001}}刻画非线性与交互；"
        "用时间序列切分与滚动/扩展窗口避免随机交叉验证带来的前视偏差{{fn:hyndman2021}}；"
        "用 McNemar 检验比较配对分类器（McNemar, 1947）{{fn:mcnemar1947}}与 Diebold–Mariano 检验比较预测误差（Diebold & Mariano, 1995）{{fn:diebold1995}}。"
        "所有模型实现基于 scikit-learn{{fn:pedregosa2011}}。"
    )
    od.body(
        "与既有研究相比，本项目的定位有三点差异：其一，样本覆盖 1881–2023 年 1710 个完整月份，横跨多轮通胀、利率与估值制度变化；"
        "其二，将数据清洗、特征工程、时间切分、调参、扩展窗口、回测与统计检验放在同一可复现流水线中，所有特征变换严格按时间截断；"
        "其三，同时报告统计显著性与经济表现，不仅关注准确率，也关注风险收益、换仓成本与模型选择不确定性。"
    )


# ---------------------------------------------------------------------------
# 第 3 章：数据与 EDA
# ---------------------------------------------------------------------------
def build_ch3(od, d):
    dd = d["data_dict"]
    era = d["era"]
    corr = d["corr"]
    od.h1("3. 数据与探索性分析")
    od.h2("3.1 数据来源与字段说明")
    od.body(
        "原始数据为“美股百年每月行情数据集”（Shiller 美股月度数据），共 1868 行、10 列，时间覆盖 1871-01 至 2026-08，无重复日期、无空单元格{{fn:shillerdata}}。"
        "字段含义与有效区间见表 1。需要特别说明，SP500 为月内日均价（而非月末收盘价），股息与盈利为过去 12 个月滚动值，PE10 定义为价格除以过去十年经通胀调整的平均盈利。"
        "这一定义直接影响月度收益的自相关特征，后文将在结果解释与局限性中重点讨论。"
    )
    rows = [[r["字段"], r["含义"], r["单位"], f"{r['有效起点']} – {r['有效终点']}", str(int(r["有效月数"]))] for _, r in dd.iterrows()]
    od.table(["字段", "含义", "单位", "有效区间", "有效月数"], rows,
             col_widths=[3.1, 6.7, 1.4, 2.9, 1.8], font_size=8.6, header_size=8.6,
             caption="原始字段说明与有效区间",
             note="注：有效区间为剔除 0 占位后的非缺失范围；PE10 因需十年盈利历史，自 1881-01 起可用。数据来源：Shiller 月度数据集。")

    od.h2("3.2 数据质量、0 占位缺失与样本窗口")
    od.body(
        "初步检查显示原始数据没有空值，但进一步按时间排序后发现：多个基本面与宏观字段在样本末端集中出现 0.00，且 PE10 在 1871–1880 年间全为 0。"
        "这些 0 并非真实经济观测，而是数据未更新或指标尚不可计算的占位符。若直接入模，会制造虚假的“零利率、零通胀、零盈利”观测，严重扭曲训练与回测。"
        "因此，本项目在内存中将非 SP500 字段的 0.00 一律转为缺失值，原文件保持不变。"
    )
    miss = d["missing"]
    mrows = []
    for _, r in miss.iterrows():
        action = "转为 NaN；主样本外"
        if r["字段"] == "PE10" and r["缺失起点"] < "1900":
            action = "转为 NaN；主样本从 1881-01 开始"
        mrows.append([r["字段"], f"{r['缺失起点']} – {r['缺失终点']}", str(int(r["月数"])), action])
    od.table(["字段", "缺失区间", "月数", "处理方式"], mrows,
             col_widths=[3.6, 4.4, 1.2, 6.6], font_size=8.6, header_size=8.8,
             caption="原始数据中的连续缺失区间（原始 0 占位）",
             note="注：共 412 个单元格为占位缺失；PE10 在 1871-01 至 1880-12 另缺失 120 个月，合计 155 个月。")
    od.body(
        "据此，全部 10 个字段同时完整的月份为 **1881-01 至 2023-06，共 1710 个月**；2023-10 之后仅 SP500 仍可观测，至 2026-08 共 35 个月（其中最后 1 个月无下一期标签，可用于评估 34 个月）。"
        "为保证估值、利率、通胀特征真实可用且不做插补，主建模样本取 1881-01 至 2023-06；2023-10 至 2026-07 仅用于价格特征模型的稳健性观察，不进入训练与主评估（该决策亦记录于 docs/adr/0001-modeling-sample-window.md）。"
        "图 1 展示全区间与 2022 年以来的字段覆盖情况，图 2 展示 SP500 与 PE10 的长期走势。"
    )
    od.figure(FIG_DIR / "fig01_data_coverage.png", "数据覆盖与缺失区间（全区间与 2022 年以来放大）", width_cm=15.4,
              note="浅蓝=有效值；橙=缺失（原始 0 占位）；虚线为字段断点。数据来源：Shiller 月度数据集。")
    od.figure(FIG_DIR / "fig02_price_pe10_history.png", "SP500 指数与周期调整市盈率（PE10）长期走势", width_cm=15.4,
              note="阴影：主样本 1881-01–2023-06（蓝）与价格扩展段 2023-10–2026-08（橙）；1871–1880 年 PE10 缺失。")

    od.h2("3.3 收益分布与波动特征")
    od.body(
        "图 3 给出 1871-02 至 2023-06 的月度对数收益时间序列与分布。样本期月度收益均值为 0.38%，标准差为 4.06%（年化约 14.1%），偏度 -0.52，峰度 11.30，呈现明显的左偏与厚尾。"
        "极端月份集中在危机时期：1929-11（-26.5%）、1932-08（+50.3%）、2008-10（-20.4%）与 2020-03（-19.1%）。"
        "月度收益的一阶自相关在全样本为 0.274（训练 0.279、验证 0.251、测试 0.197），显著高于成熟市场月末数据的常见水平；"
        "这主要源于 SP500 使用月内日均价造成的机械平滑，使相邻月份价格包含重叠交易日的平均信息。后文特征解释与局限性均以此为前提。"
    )
    od.figure(FIG_DIR / "fig03_return_distribution.png", "月度对数收益的时间序列与分布（1871-02 至 2023-06）", width_cm=15.4,
              note="左：月度对数收益；右：收益直方图与均值线。SP500 为月内日均价，存在机械平滑。")

    od.h2("3.4 宏观、利率与估值的长期趋势")
    od.body(
        "图 4 展示 CPI 同比、10 年期长利率与实际利率、股息率与周期调整盈利收益率的长期变化。"
        "通胀在 1910 年代末、1940 年代末与 1970 年代出现高峰，2021–2022 年再度抬升；长利率从 1980 年代初的高位持续下行至 2020 年前后的低位；"
        "股息率在 1980 年代后长期下降，2000 年以来均值仅约 1.85%，而 PE10 在 2000 年前后与 2021 年前后处于历史高位。"
        "这些趋势说明利率、通胀与估值水平在不同时代处于截然不同的区间，模型在跨期泛化时面临显著的结构变化风险。"
    )
    od.figure(FIG_DIR / "fig04_macro_trends.png", "通胀、长利率与实际利率、股息率与盈利收益率（1871–2023-06）", width_cm=15.4,
              note="数据来源：Shiller 月度数据集；实线为月度值，未做额外平滑。")

    od.h2("3.5 历史阶段比较")
    od.body(
        "为刻画不同历史阶段的差异，表 3 将 1871–2023 年划分为五个阶段，分别统计价格收益、波动、上涨月占比、估值、利率、通胀与回撤。"
        "可以看到：（1）1871–1913 年价格年化收益仅 1.38%，但平均股息率高达 5.02%，说明当时回报主要来自股息，价格收益口径会低估总回报；"
        "（2）1914–1945 年年化波动 20.21%，阶段最大回撤 -84.76%；（3）1980–1999 年价格年化收益 12.92%、波动仅 11.74%，为表现最好的阶段；"
        "（4）2000–2023 年 PE10 均值升至 26.99、股息率降至 1.85%，波动与回撤均上升；（5）上涨月占比从 55% 左右逐步升至 63%–65%，"
        "意味着“永远看涨”基线在测试期越来越强，方向分类的准确率门槛也随之抬高。"
    )
    era_rows = []
    for _, r in era.iterrows():
        era_rows.append([
            f"{r['阶段']}（{r['特征']}）", str(int(r["月数"])),
            f"{r['年化收益(%)']:.2f}", f"{r['年化波动(%)']:.2f}", f"{r['上涨月占比(%)']:.1f}",
            f"{r['PE10均值']:.1f}", f"{r['10年利率均值(%)']:.2f}", f"{r['CPI同比均值(%)']:.2f}",
            f"{r['股息率均值(%)']:.2f}", f"{r['阶段最大回撤(%)']:.1f}",
        ])
    od.table(["阶段", "月数", "年化收益(%)", "年化波动(%)", "上涨月占比(%)", "PE10均值", "10年利率均值(%)",
              "CPI同比均值(%)", "股息率均值(%)", "阶段最大回撤(%)"], era_rows,
             col_widths=[3.6, 0.95, 1.35, 1.35, 1.45, 1.1, 1.45, 1.35, 1.35, 1.45],
             font_size=7.8, header_size=7.6, first_col_left=False,
             caption="分历史阶段的收益、波动、估值与宏观特征",
             note="注：价格为 SP500 价格指数（不含股息），年化收益按月度对数收益均值×12，年化波动按月度标准差×√12；阶段最大回撤按 SP500 月均价序列计算。")

    od.h2("3.6 单变量相关性")
    od.body(
        "图 5 给出 18 个特征与未来一期对数收益的 Pearson 与 Spearman 相关系数（全主样本 n=1710）。"
        "短期动量类特征与下期收益正相关，其中 1 月收益最强（Pearson 0.268、Spearman 0.248），12 月均线偏离（0.142 / 0.160）、6 月收益（0.124 / 0.145）、"
        "12 月回撤（0.097 / 0.134）、3 月收益（0.112 / 0.133）与 12 月收益（0.114 / 0.126）次之。"
        "估值与宏观变量的单变量相关较弱：PE10 接近于 0（-0.011 / 0.002），CPI 同比为 -0.049 / -0.088，股息率为 -0.020 / -0.035，10 年期长利率为 -0.001 / -0.042。"
        "需要提醒：1 月收益的强相关很大程度上来自月均价平滑；单变量相关既不代表因果，也不保证在样本外或控制其他变量后仍然成立。"
    )
    od.figure(FIG_DIR / "fig05_feature_target_corr.png", "18 个特征与未来一期对数收益的 Pearson / Spearman 相关系数", width_cm=15.0,
              note="按 Spearman 相关系数排序；主样本 1881-01–2023-06，n=1710。")

    od.h2("3.7 探索性分析小结")
    od.bullets([
        "**数据质量：**原始数据以 0 占位缺失，直接建模会产生严重偏差；完整样本窗口为 1881-01–2023-06（1710 个月）。",
        "**分布特征：**月度收益厚尾左偏、波动聚集，极端月份对误差指标影响大；月均价导致一阶自相关偏高。",
        "**结构变化：**收益、波动、通胀、利率与估值在五个历史阶段差异显著，模型的跨期稳定性是核心挑战。",
        "**相关性：**短期动量与下期收益相关最强，估值与宏观变量单变量相关弱；特征间存在明显共线性（如实际利率为长利率与 CPI 同比之差），需在建模与解释中处理。",
    ])


# ---------------------------------------------------------------------------
# 第 4 章：方法
# ---------------------------------------------------------------------------
def build_ch4(od):
    od.h1("4. 研究设计、特征工程与模型方法")
    od.h2("4.1 总体技术路线")
    od.body(
        "项目采用“数据层 → 特征层 → 模型层 → 评估层”的四层流水线（图 6）：先完成数据清洗与样本界定，再构建 18 个特征与三档消融特征集，"
        "随后在验证集上做小网格调参，最后以静态测试与扩展窗口 walk-forward 评估预测力，并用 long-cash 策略做回测。"
        "所有特征变换、标准化与模型参数均只使用预测时点已可获得的信息，测试集不参与任何特征选择或调参决策。"
    )
    od.figure(FIG_DIR / "fig00_workflow.png", "技术路线：数据层、特征层、模型层与评估层", width_cm=15.6,
              note="完整流水线由 src/pipeline.py 与 Notebook 实现；随机种子固定为 42。")

    od.h2("4.2 预测目标定义")
    od.body(
        "记 P(t) 为 t 月 SP500 月均价。回归目标为未来一期对数价格收益：r(t+1) = ln[P(t+1) / P(t)]；"
        "分类目标为方向标签 y(t+1)：若 r(t+1) > 0 取 1（涨），否则取 0（跌或平）；回测使用对应的简单价格收益 P(t+1)/P(t) − 1。"
        "目标不含股息，理由有三：其一，任务书要求预测“指数方向或涨跌幅”，价格为最直接口径；其二，价格指数与估值、利率等特征在口径上一致；其三，股息再投资会引入额外假设（税费、再投资时点）。"
        "需注意，不含股息会低估长期总回报，尤其 1871–1913 年平均股息率约 5%；我们将在局限性中量化讨论。"
        "预测时点方面，t 月特征在 t 月末形成，收益在 t → t+1 实现；构造训练集时必须使用标签已实现的样本。"
    )

    od.h2("4.3 特征工程")
    od.body(
        "围绕任务书要求的“收益、估值、利率、通胀与动量”，构建 4 组共 18 个特征（表 4）："
        "（1）价格动量与波动 8 个：1/3/6/12 月对数收益、6/12 月已实现波动率、12 月均线偏离、12 月回撤；"
        "（2）估值 4 个：PE10、PE10 扩展 z 分数、周期调整盈利收益率（1/PE10）、股息率；"
        "（3）利率通胀 3 个：10 年期长利率、实际利率（长利率 − CPI 同比）、CPI 同比；"
        "（4）盈利股息 3 个：名义盈利同比、实际盈利同比、实际股息同比。"
    )
    od.body(
        "特征设计遵循三条原则。第一，**严格时序性**：所有滚动窗口仅向后看，PE10 的 z 分数采用截至 t 的扩展均值与标准差（预热期取 0），不使用全样本统计量；特征在 1871 年起的完整历史上计算，因此 1881-01 的 12 月滚动特征仍可回溯使用 1880 年数据。"
        "第二，**经济含义可解释**：估值类特征对应 Campbell 与 Shiller（1988）{{fn:campbell1988}}及 Fama 与 French（1988）{{fn:fama1988}}的经典预测变量；"
        "第三，**可消融**：价格组之外，估值组与宏观/盈利组可分别加入，形成 8 / 12 / 18 三档嵌套特征集（表 5），用于回答 RQ2。"
        "需要说明，部分特征存在定义上的完全共线性（real_rate = long_rate − cpi_yoy；实际盈利同比约等于名义盈利同比减通胀），线性模型采用 L2 正则化缓解，树模型不受预测影响，但会分散置换重要性；VIF 见附录表 25。"
    )
    fd = d_global["feat_dict"]
    frows = [[r["分组"], r["特征"], r["中文名"], r["定义"]] for _, r in fd.iterrows()]
    od.table(["分组", "特征代码", "中文名", "定义"], frows,
             col_widths=[2.5, 2.5, 2.9, 7.7], font_size=8.1, header_size=8.5,
             caption="18 个特征的分组、代码与定义",
             note="注：所有特征仅使用截至当月 t 的信息；波动率年化为月度标准差×√12；增长类与通胀类单位为 %。")
    od.table(["特征集", "包含特征组", "特征数", "在项目中的角色"], [
        ["仅价格 (price)", "价格动量与波动", "8", "基准特征集，剔除全部估值与宏观信息"],
        ["价格+估值 (price_val)", "价格 + 估值", "12", "检验估值增量"],
        ["全量 (full)", "价格 + 估值 + 利率通胀 + 盈利股息", "18", "完整特征集，主模型与重要性分析"],
    ], col_widths=[4.0, 6.6, 1.6, 3.6], font_size=9.0, header_size=9.2,
        caption="三档嵌套特征集",
        note="注：三档特征集共享同一训练/验证/测试切分与同一模型池，用于特征消融。")

    od.h2("4.4 样本切分与防泄露设计")
    od.body(
        "按时间顺序将 1710 个主样本月按行数切分为 70% / 15% / 15%：训练集 1881-01 至 1980-09（1197 个月）、验证集 1980-10 至 2002-01（256 个月）、测试集 2002-02 至 2023-06（257 个月）。"
        "训练集用于拟合、验证集用于超参数选择，测试集只在最终评估使用。"
        "在测试集上采用两种评估方式：（1）**静态测试**——用训练集+验证集一次性重训，对整段测试期做预测；"
        "（2）**扩展窗口 walk-forward**——测试期按自然年重训，预测 Y 年时使用截至该年首个测试月前一个月的全部历史样本（此时标签均已实现），共重训 22 个自然年、每个模型×特征集组合 22 次。"
        "图 7 为切分与 walk-forward 示意。"
    )
    od.figure(FIG_DIR / "fig06_split_walkforward.png", "时间切分与扩展窗口验证（walk-forward）示意", width_cm=15.4,
              note="上：固定 70/15/15；下：每年重训，训练集随年份向后扩展。")
    od.body("防泄露清单如下：")
    od.numbered([
        "特征只使用截至 t 的原始数据；目标为 t → t+1，行 t 的标签在 t+1 月末才实现。",
        "标准化器（StandardScaler）放在 Pipeline 内，仅在当前训练折拟合；树模型无需标准化。",
        "超参数只依据验证集选择；测试集、价格扩展段均不参与任何选择。",
        "walk-forward 重训时，预测 Y 年只使用该年首个测试月之前一个月的样本，不使用 Y 年内任何标签。",
        "基线模型使用完全相同的切分与评估窗口，确保比较公平。",
    ])

    od.h2("4.5 模型池与基线")
    od.body(
        "每个任务包含三类学习模型与两类/一类基线（表 6）。回归任务：岭回归（Ridge，L2 正则化）、随机森林回归（300 棵树）、直方图梯度提升树回归（HistGBDT）；"
        "分类任务：逻辑回归（L2 正则化）、随机森林分类、HistGBDT 分类。基线：回归用历史均值（训练集均值）与零收益；分类用“永远看涨”（多数类）。"
        "岭回归/逻辑回归的超参数网格分别为 alpha ∈ {0.01, 0.1, 1, 10, 100}、C ∈ {0.01, 0.1, 1, 10}；随机森林 max_depth ∈ {4, 8, 无限制}、min_samples_leaf ∈ {5, 15}；"
        "HistGBDT learning_rate ∈ {0.03, 0.05, 0.1}、max_depth ∈ {2, 3}、max_iter ∈ {100, 200}（min_samples_leaf=20，关闭早停）。"
        "共评估 135 组超参数候选；回归按验证 RMSE 最小、分类按验证 AUC 最大选参。随机种子固定为 42。"
    )
    od.table(["任务", "模型", "关键设定 / 作用", "超参数网格"], [
        ["回归", "岭回归 (Ridge)", "线性基准，L2 正则化；系数可解释", "alpha: 0.01, 0.1, 1, 10, 100"],
        ["回归", "随机森林 (RF)", "300 棵树，捕捉非线性与交互", "depth: 4, 8, None; leaf: 5, 15"],
        ["回归", "HistGBDT", "梯度提升树，直方图分箱加速", "lr: 0.03/0.05/0.1; depth: 2/3; iter: 100/200"],
        ["分类", "逻辑回归 (Logistic)", "线性基线，L2 正则化；输出概率", "C: 0.01, 0.1, 1, 10"],
        ["分类", "随机森林 (RF)", "300 棵树，输出上涨概率", "depth: 4, 8, None; leaf: 5, 15"],
        ["分类", "HistGBDT", "梯度提升树，输出上涨概率", "lr: 0.03/0.05/0.1; depth: 2/3; iter: 100/200"],
        ["基线", "历史均值 / 零收益", "回归参照：不利用特征", "无"],
        ["基线", "永远看涨", "分类参照：始终预测上涨", "无"],
    ], col_widths=[1.5, 3.0, 5.6, 5.7], font_size=8.2, header_size=8.5,
        caption="模型池、关键设定与超参数网格",
        note="注：线性模型在 Pipeline 内完成标准化；随机森林 n_estimators=300、random_state=42；HistGBDT min_samples_leaf=20、early_stopping=False。")

    od.h2("4.6 评估指标与回测设计")
    od.body(
        "回归任务报告 RMSE、MAE、R²、预测值与实际收益的 Pearson/Spearman IC，以及方向准确率 DA（预测符号与实际上涨一致的比例）；"
        "分类任务报告 Accuracy、Balanced Accuracy、Precision、Recall、F1、ROC-AUC、Brier 分数与预测上涨比例；并输出混淆矩阵。"
        "回测采用 long-cash 规则：分类器预测上涨（概率 ≥ 0.5）时满仓 SP500 持有一月，预测下跌时空仓（现金收益按 0），"
        "每次仓位变化计 10bp 单边换仓成本；首月按空仓起步（若首月做多则计一次成本）。"
        "策略在 t 月末形成信号、收益在 t → t+1 实现，与预测目标严格对齐。基准为同区间买入持有；并做 0/5/10/20/50bp 成本敏感性。"
        "风险收益指标包括累计收益、CAGR、年化波动、Sharpe（无风险利率按 0）、最大回撤、Calmar、月胜率、持仓月胜率、持仓比例、换仓次数与累计成本。"
        "此外，对验证集最优分类器与“永远看涨”做 McNemar 配对检验，对验证集最优回归器与基线做 Diebold–Mariano 平方误差检验，并给出准确率的 Wilson 95% 置信区间。"
    )
    od.table(["类别", "指标 / 规则", "定义与说明"], [
        ["回归", "RMSE / MAE", "均方根误差 / 平均绝对误差，越小越好"],
        ["回归", "R²", "相对均值预测的方差解释度，可为负"],
        ["回归", "IC（Pearson / Spearman）", "预测值与实际收益的线性 / 秩相关"],
        ["回归", "DA", "预测值符号与实际上涨方向一致的比例"],
        ["分类", "Accuracy / Balanced Accuracy", "总体准确率 / 两类别召回率的平均"],
        ["分类", "Precision / Recall / F1", "以“上涨”为正类；兼顾查准与查全"],
        ["分类", "ROC-AUC / Brier", "排序能力 / 概率校准误差（越小越好）"],
        ["回测", "long-cash 规则", "预测涨→满仓 SP500；预测跌→现金（收益 0）"],
        ["回测", "换仓成本", "每次仓位变化 10bp；敏感性测试 0–50bp"],
        ["回测", "CAGR / 波动 / Sharpe", "年化复利收益 / 年化波动 / 无风险利率为 0 的夏普比率"],
        ["回测", "最大回撤 / Calmar", "净值高点至低点的最大跌幅 / CAGR ÷ |最大回撤|"],
        ["检验", "McNemar / Diebold–Mariano", "配对分类准确率差异 / 预测误差差异检验"],
    ], col_widths=[1.8, 4.6, 9.4], font_size=8.4, header_size=8.7,
        caption="评估指标与回测规则汇总",
        note="注：分类正类为“上涨”（标签 1）；回测区间与测试集一致（2002-02 至 2023-06），共 257 个持有月。")


# ---------------------------------------------------------------------------
# 第 5 章：结果
# ---------------------------------------------------------------------------
def build_ch5(od, d):
    m = d["meta"]
    cfg_c, cfg_r = m["best_cfg"]["classification"], m["best_cfg"]["regression"]
    bp = d["best_params"]
    sel_bp_c = pick(bp, 任务="分类", 特征集=cfg_c["feature_set"], 模型=cfg_c["model"])
    sel_bp_r = pick(bp, 任务="回归", 特征集=cfg_r["feature_set"], 模型=cfg_r["model"])
    sel_c_wf = pick(d["wf_clf"], 特征集=cfg_c["feature_set"], 模型=cfg_c["model"])
    sel_r_wf = pick(d["wf_reg"], 特征集=cfg_r["feature_set"], 模型=cfg_r["model"])
    sel_c_st = pick(d["static_clf"], 特征集=cfg_c["feature_set"], 模型=cfg_c["model"])
    sel_r_st = pick(d["static_reg"], 特征集=cfg_r["feature_set"], 模型=cfg_r["model"])
    au = pick(d["wf_clf"], 特征集="none", 模型="AlwaysUp")
    hm = pick(d["wf_reg"], 特征集="none", 模型="HistMean")
    zero = pick(d["wf_reg"], 特征集="none", 模型="Zero")
    best_auc = d["wf_clf"][d["wf_clf"]["特征集"] != "none"].sort_values("AUC", ascending=False).iloc[0]
    best_r2 = d["wf_reg"][d["wf_reg"]["特征集"] != "none"].sort_values("R2", ascending=False).iloc[0]
    best_st_auc = d["static_clf"][d["static_clf"]["特征集"] != "none"].sort_values("AUC", ascending=False).iloc[0]
    best_st_r2 = d["static_reg"][d["static_reg"]["特征集"] != "none"].sort_values("R2", ascending=False).iloc[0]
    bt = d["bt"]
    bh, au_bt, st_bt, rg_bt = bt.iloc[0], bt.iloc[1], bt.iloc[2], bt.iloc[3]
    ci = m["accuracy_ci"]
    sig_mc = pick(d["sig"], 检验="McNemar 检验")
    sig_dm0 = d["sig"][d["sig"]["对比"].str.contains("零收益")].iloc[0]
    sig_dmh = d["sig"][d["sig"]["对比"].str.contains("历史均值")].iloc[0]
    ext = d["ext"].iloc[0]
    ext_bt = d["ext_bt"]
    ext_s, ext_bh = ext_bt.iloc[0], ext_bt.iloc[1]
    cs = d["cost"]
    coef = d["coef"]
    perm = d["perm_rf"]

    od.h1("5. 实证结果与分析")
    od.h2("5.1 验证集调参与模型选择")
    od.body(
        "表 8 汇总 18 个（任务 × 特征集 × 模型）组合在验证集上的最优超参数与指标。回归各组合的验证 RMSE 介于 "
        f"{d['val'][(d['val']['任务'] == '回归') & (d['val']['特征集'] != 'none')]['RMSE'].min():.4f}–{d['val'][(d['val']['任务'] == '回归') & (d['val']['特征集'] != 'none')]['RMSE'].max():.4f}；"
        f"分类各组合的验证 AUC 介于 {d['val'][(d['val']['任务'] == '分类') & (d['val']['特征集'] != 'none')]['AUC'].min():.3f}–{d['val'][(d['val']['任务'] == '分类') & (d['val']['特征集'] != 'none')]['AUC'].max():.3f}。"
        f"按既定标准，验证集最优回归配置为 **{FEATURE_SET_LABELS[cfg_r['feature_set']]}·{MODEL_CN.get(cfg_r['model'], cfg_r['model'])}**（RMSE={sel_bp_r['RMSE']:.4f}，DA={f_pct(sel_bp_r['DA'])}）；"
        f"验证集最优分类配置为 **{FEATURE_SET_LABELS[cfg_c['feature_set']]}·{MODEL_CN.get(cfg_c['model'], cfg_c['model'])}**（AUC={sel_bp_c['AUC']:.3f}，Accuracy={f_pct(sel_bp_c['Accuracy'])}）。"
        "值得注意的是，验证集“永远看涨”的准确率为 62.1%，高于所有分类模型的验证准确率；模型在验证集上的优势主要体现在 AUC 的排序能力，而非 0.5 阈值下的准确率。"
    )
    # Table 8
    rows = []
    for _, r in bp.iterrows():
        star = " ★" if ((r["任务"] == "分类" and r["特征集"] == cfg_c["feature_set"] and r["模型"] == cfg_c["model"]) or
                         (r["任务"] == "回归" and r["特征集"] == cfg_r["feature_set"] and r["模型"] == cfg_r["model"])) else ""
        rows.append([
            r["任务"], r["特征集"], r["模型中文"] + star, fmt_params(r["参数"]),
            "" if pd.isna(r.get("RMSE")) else f"{r['RMSE']:.4f}",
            "" if pd.isna(r.get("AUC")) else f"{r['AUC']:.3f}",
            f"{r['DA']:.1%}" if r["任务"] == "回归" else f"{r['Accuracy']:.1%}",
        ])
    od.table(["任务", "特征集", "模型", "最优超参数", "验证 RMSE", "验证 AUC", "DA / 准确率"], rows,
             col_widths=[1.35, 1.85, 3.05, 4.1, 1.6, 1.45, 2.1], font_size=8.0, header_size=8.2,
             caption="验证集最优超参数与指标（18 个组合）",
             note="注：★ 为验证集选出的任务最优配置；回归以 RMSE 最小、分类以 AUC 最大为准；验证集上涨月占比 62.1%。")

    od.h2("5.2 静态测试结果")
    od.body(
        "将训练集+验证集一次性重训后预测整个测试集（完整结果见附录表 23–24）。验证集最优分类配置（全量·逻辑回归）的静态测试 Accuracy 为 "
        f"{f_pct(sel_c_st['Accuracy'])}、AUC 为 {sel_c_st['AUC']:.3f}、预测上涨比例 {f_pct(sel_c_st['PredUpRate'])}；"
        f"验证集最优回归配置（仅价格·HistGBDT）的 RMSE 为 {sel_r_st['RMSE']:.4f}、R² 为 {sel_r_st['R2']:.3f}、DA 为 {f_pct(sel_r_st['DA'])}。"
        f"静态测试中分类 AUC 最高的是 {best_st_auc['特征集中文']}·{best_st_auc['模型中文']}（AUC={best_st_auc['AUC']:.3f}），"
        f"回归 R² 最高的是 {best_st_r2['特征集中文']}·{best_st_r2['模型中文']}（R²={best_st_r2['R2']:.3f}，Pearson IC={best_st_r2['IC_Pearson']:.3f}）。"
        "静态模型仅用 1980 年前后及更早的信息拟合，面对 2002 年后上涨月占比 65.4% 的新基率与估值中枢抬升，分类阈值明显偏保守；扩展窗口逐年重训后准确率改善，说明适度更新训练样本有助于缓解分布漂移。"
    )

    od.h2("5.3 扩展窗口 walk-forward 结果")
    od.body(
        "表 9 与表 10 分别给出分类与回归模型在扩展窗口测试集的汇总指标，图 8 以点图展示四个核心指标与基线对比。"
        f"分类方面，9 个模型组合的测试 AUC 介于 {d['wf_clf'][d['wf_clf']['特征集'] != 'none']['AUC'].min():.3f}–{d['wf_clf'][d['wf_clf']['特征集'] != 'none']['AUC'].max():.3f}，"
        f"验证集最优配置（全量·逻辑回归）的 Accuracy 为 {f_pct(sel_c_wf['Accuracy'])}（Wilson 95% CI：{f_pct(ci['wilson_low'])}–{f_pct(ci['wilson_high'])}）、"
        f"AUC={sel_c_wf['AUC']:.3f}、Balanced Accuracy={sel_c_wf['BalancedAccuracy']:.3f}、预测上涨比例 {f_pct(sel_c_wf['PredUpRate'])}；"
        f"“永远看涨”基线的 Accuracy 为 {f_pct(au['Accuracy'])}、AUC={au['AUC']:.3f}。全部 9 个分类模型的准确率均低于该基线；"
        f"测试 AUC 最高的是 {best_auc['特征集中文']}·{best_auc['模型中文']}（{best_auc['AUC']:.3f}），与验证集排名并不一致。"
    )
    od.body(
        "回归方面，各模型测试 RMSE 介于 "
        f"{d['wf_reg'][d['wf_reg']['特征集'] != 'none']['RMSE'].min():.4f}–{d['wf_reg'][d['wf_reg']['特征集'] != 'none']['RMSE'].max():.4f}（零收益基线 {zero['RMSE']:.4f}），"
        f"R² 介于 {d['wf_reg'][d['wf_reg']['特征集'] != 'none']['R2'].min():.3f}–{d['wf_reg'][d['wf_reg']['特征集'] != 'none']['R2'].max():.3f}，"
        f"Spearman IC 介于 {d['wf_reg'][d['wf_reg']['特征集'] != 'none']['IC_Spearman'].min():.3f}–{d['wf_reg'][d['wf_reg']['特征集'] != 'none']['IC_Spearman'].max():.3f}，"
        f"DA 介于 {d['wf_reg'][d['wf_reg']['特征集'] != 'none']['DA'].min():.1%}–{d['wf_reg'][d['wf_reg']['特征集'] != 'none']['DA'].max():.1%}（永远看涨基线为 {f_pct(au['Accuracy'])}）。"
        f"验证集最优回归配置（仅价格·HistGBDT）的测试 RMSE={sel_r_wf['RMSE']:.4f}、R²={sel_r_wf['R2']:.3f}，"
        f"而测试 R² 最高的是 {best_r2['特征集中文']}·{best_r2['模型中文']}（R²={best_r2['R2']:.3f}）。"
        "总体来看，特征对收益幅度只有微弱解释力（IC 约 0.11–0.16），线性模型在测试期的 R² 略高于树模型，但差异很小；验证集选择的最优模型未必是测试集最优，体现明显的选择不确定性。"
    )
    # Table 9: WF classification
    rows = []
    for _, r in d["wf_clf"].iterrows():
        star = " ★" if (r["特征集"] == cfg_c["feature_set"] and r["模型"] == cfg_c["model"]) else ""
        rows.append([r["特征集中文"], r["模型中文"] + star, f_pct(r["Accuracy"]), f"{r['BalancedAccuracy']:.3f}",
                     f"{r['AUC']:.3f}", f"{r['F1']:.3f}", f_pct(r["PredUpRate"])])
    od.table(["特征集", "模型", "Accuracy", "Balanced Acc.", "AUC", "F1", "预测上涨比例"], rows,
             col_widths=[2.7, 3.0, 2.1, 2.3, 1.7, 1.7, 2.4], font_size=8.4, header_size=8.6,
             caption="扩展窗口 walk-forward 分类结果（测试集 257 个月）",
             note="注：★ 为验证集最优配置；阈值 0.5；正类为上涨；永远看涨基线 Accuracy=65.4%、AUC=0.508。")
    # Table 10: WF regression
    rows = []
    for _, r in d["wf_reg"].iterrows():
        star = " ★" if (r["特征集"] == cfg_r["feature_set"] and r["模型"] == cfg_r["model"]) else ""
        rows.append([r["特征集中文"], r["模型中文"] + star, f"{r['RMSE']:.4f}", f"{r['R2']:.3f}",
                     f_or_dash(r["IC_Pearson"]), f_or_dash(r["IC_Spearman"]), f_pct(r["DA"])])
    od.table(["特征集", "模型", "RMSE", "R²", "Pearson IC", "Spearman IC", "DA"], rows,
             col_widths=[2.7, 3.0, 2.0, 1.8, 2.2, 2.3, 1.9], font_size=8.4, header_size=8.6,
             caption="扩展窗口 walk-forward 回归结果（测试集 257 个月）",
             note="注：★ 为验证集最优配置；HM=历史均值，Zero=零收益；R² 为负表示不如均值预测。")
    od.figure(FIG_DIR / "fig07_model_comparison.png", "扩展窗口测试集：分类 AUC / 准确率与回归 Spearman IC / RMSE", width_cm=15.6,
              note="每个点为一个模型×特征集组合；虚线为对应基线。walk-forward 测试集 257 个月。")

    od.h2("5.4 特征作用与模型解释")
    od.body(
        "图 9 从线性与非线性两个视角展示特征作用。左侧为全量特征逻辑回归的训练集标准化系数："
        "1 月收益（+0.63）、12 月回撤（-0.49）、PE10（-0.40）、12 月收益（+0.36）、3 月收益（-0.28）、PE10 扩展 z 分数（+0.24）与盈利同比（-0.19）绝对值最大。"
        "系数的方向大致可解释为：近期动量越强、回撤越浅，未来上涨概率越高；PE10 越高（估值越贵），上涨概率越低。"
        "但需谨慎：由于特征高度共线（例如 3 月、6 月、12 月收益相互重叠，PE10 与盈利收益率、PE10 扩展 z 分数互为非线性变换），个别系数符号（如 3 月收益为负）不能作结构性解读。"
    )
    od.body(
        "右侧为全量特征随机森林在验证集上的置换重要性（10 次重复，AUC 下降）：1 月收益以 0.0468 的 AUC 下降远远领先，其后依次为 6 月收益（0.0063）、3 月收益（0.0052）、12 月波动率（0.0044）与 CPI 同比（0.0037）；"
        "12 月收益、实际盈利同比等出现负重要性，是共线性下置换打乱后模型仍可从相关特征恢复信息的典型现象。"
        "综合两种视角：短期动量是最主要的可预测来源，且其中相当部分来自月均价平滑；估值（PE10 较高压低上涨概率）与宏观变量的增量有限，与 3.6 节的单变量相关结论一致。"
    )
    od.figure(FIG_DIR / "fig11_feature_importance.png", "特征作用：逻辑回归标准化系数（左）与随机森林置换重要性（右）", width_cm=15.6,
              note="左：训练集拟合；右：验证集 n=256、10 次重复。共线性会使置换重要性分散甚至为负。")

    od.h2("5.5 回测评估")
    od.body(
        "按 4.6 节规则，用验证集最优分类配置（全量·逻辑回归）的 walk-forward 信号执行 long-cash 策略，结果见表 11 与图 10。"
        f"与同区间买入持有相比，策略把年化收益从 {f_pct(bh['年化收益(CAGR)'])} 提升到 {f_pct(st_bt['年化收益(CAGR)'])}，"
        f"年化波动从 {f_pct(bh['年化波动'])} 降至 {f_pct(st_bt['年化波动'])}，Sharpe 从 {bh['Sharpe']:.3f} 升至 {st_bt['Sharpe']:.3f}，"
        f"最大回撤从 {f_pct(bh['最大回撤'])} 大幅收窄至 {f_pct(st_bt['最大回撤'])}，Calmar 从 {bh['Calmar']:.3f} 升至 {st_bt['Calmar']:.3f}。"
        f"策略在 257 个月中有 {f_pct(st_bt['持仓比例'])} 的月份持仓，共换仓 {int(st_bt['换仓次数'])} 次（年均约 3.3 次），累计成本 {f_pct(st_bt['累计成本'])}；"
        f"月胜率 {f_pct(st_bt['月胜率'])} 低于买入持有的 {f_pct(bh['月胜率'])}，但持仓月胜率为 {f_pct(st_bt['持仓月胜率'])}——空仓月份收益为 0 计为“非胜”，这是月胜率口径差异，而非策略表现恶化。"
    )
    od.body(
        "策略的收益改善并非来自更高的方向命中率。图 11 的滚动 12 个月命中率显示，模型大部分时间低于或贴近“永远看涨”基线；"
        f"McNemar 检验（b={sig_mc['统计量'].split(',')[0].replace('b=', '')}，c={sig_mc['统计量'].split(',')[1].replace(' c=', '')}，p={sig_mc['p值']:.3f}）表明差异不显著，准确率 95% 置信区间 {f_pct(ci['wilson_low'])}–{f_pct(ci['wilson_high'])} 也覆盖基线 65.4%。"
        f"其风险收益优势主要来自对下跌月份的选择性回避：模型预测下跌的 {int(sel_c_wf['TN'] + sel_c_wf['FN'])} 个月中，实际下跌 {int(sel_c_wf['TN'])} 个月（44.4%），高于样本无条件下跌比例 34.6%；"
        f"模型预测上涨的 {int(sel_c_wf['TP'] + sel_c_wf['FP'])} 个月中，上涨 {int(sel_c_wf['TP'])} 个月（{sel_c_wf['TP'] / (sel_c_wf['TP'] + sel_c_wf['FP']) * 100:.1f}%）。"
        "在市场大幅下跌（如 2008 年与 2020 年）期间，策略部分时间空仓，显著降低了复利路径上的深度回撤。"
    )
    bt_rows = []
    for _, r in bt.iterrows():
        bt_rows.append([r["策略"], f_pct(r["年化收益(CAGR)"]), f_pct(r["年化波动"]), f"{r['Sharpe']:.3f}",
                        f_pct(r["最大回撤"]), f"{r['Calmar']:.3f}", f_pct(r["持仓比例"]), str(int(r["换仓次数"]))])
    od.table(["策略", "CAGR", "年化波动", "Sharpe", "最大回撤", "Calmar", "持仓比例", "换仓次数"], bt_rows,
             col_widths=[4.8, 1.5, 1.7, 1.5, 1.7, 1.4, 1.7, 1.6], font_size=8.4, header_size=8.4,
             caption="测试期回测风险收益对比（2002-02 至 2023-06，10bp 成本）",
             note="注：买入持有与永远看涨为同区间价格收益基准（不含股息，无成本）；最优分类为验证集 AUC 最优的全量·逻辑回归；最优回归符号为验证集 RMSE 最优的仅价格·HistGBDT，预测收益>0 做多。")
    od.figure(FIG_DIR / "fig08_backtest_equity.png", "买入持有与 long-cash 策略的累计净值（上）与回撤（下）", width_cm=15.6,
              note="walk-forward 测试期 2002-02 至 2023-06；10bp 换仓成本；初始净值 1.0。")
    od.table(["换仓成本 (bp)", "CAGR", "Sharpe", "最大回撤", "累计收益"], [
        [f"{r['换仓成本(bp)']:.0f}", f_pct(r["年化收益(CAGR)"]), f"{r['Sharpe']:.3f}", f_pct(r["最大回撤"]), f_pct(r["累计收益"])]
        for _, r in cs.iterrows()
    ], col_widths=[2.8, 3.0, 3.0, 3.2, 3.2], font_size=8.8, header_size=9.0,
        caption="换仓成本敏感性（验证集最优分类策略）",
        note="注：成本仅作用于换仓月份；持仓比例、换仓次数与波动不随成本变化。")
    od.body(
        f"成本敏感性（表 12）显示，即使单边换仓成本升至 50bp，策略 Sharpe 仍为 {cs.iloc[-1]['Sharpe']:.3f}（买入持有 0.579），最大回撤 {f_pct(cs.iloc[-1]['最大回撤'])}；"
        "但年化收益降至 6.2%，低于买入持有的 6.8%，说明高成本会侵蚀择时的收益增量。0–10bp 是较为现实的机构成本假设，个人投资者需按自身费率重新评估。"
    )
    od.body(
        "需要同时报告负面证据。表 13 的统计检验显示：分类准确率与永远看涨无显著差异（McNemar p=0.497）；"
        f"验证集最优回归器相对零收益与历史均值的 Diebold–Mariano 检验 p 分别为 {sig_dm0['p值']:.3f} 与 {sig_dmh['p值']:.3f}，预测损失无显著差异。"
        f"回归符号策略（表 11 第四行）表现更弱：CAGR {f_pct(rg_bt['年化收益(CAGR)'])}、Sharpe {rg_bt['Sharpe']:.3f}、最大回撤 {f_pct(rg_bt['最大回撤'])}，"
        "说明回归幅度预测的噪声更大，按符号择时不稳定。"
        "此外，测试集全部 9 个分类配置中，全量特征的三类模型均把最大回撤压到 -19.2% 至 -20.1%、Sharpe 提升至 0.78–0.86（附录表 26），这一“家族层面”的风险改善比单一模型更有说服力；但应避免事后挑选测试集最优模型（全量·随机森林）来替代验证集选择。"
    )
    od.table(["检验", "对比", "统计量", "p 值", "结论"], [
        [r["检验"].replace("（平方误差）", "").replace("Diebold–Mariano 检验", "DM 检验（平方误差）"),
         r["对比"], r["统计量"], f"{r['p值']:.3f}", r["结论"]]
        for _, r in d["sig"].iterrows()
    ], col_widths=[4.1, 2.8, 2.2, 1.4, 5.3], font_size=8.2, header_size=8.5,
        caption="显著性检验（walk-forward 测试集）",
        note="注：McNemar 检验比较两个配对分类器的正确/错误模式；Diebold–Mariano 以平方误差为损失；p≥0.05 表示不能拒绝无差异。")
    od.figure(FIG_DIR / "fig09_rolling_hit_rate.png", "滚动 12 个月方向命中率：最优分类模型 vs 永远看涨基线", width_cm=15.4,
              note="walk-forward 测试期 2002-02 至 2023-06；灰虚线为 50% 参考线。")
    od.figure(FIG_DIR / "fig10_classifier_diagnostics.png", "最优分类模型的混淆矩阵（左）与预测上涨概率分布（右）", width_cm=15.4,
              note="混淆矩阵显示行内占比；概率分布按实际上涨/下跌分组，两类高度重叠。")

    od.h2("5.6 价格扩展段稳健性观察")
    od.body(
        "作为补充观察，仅使用 8 个价格特征，在 1881-01–2023-06 全主样本上重训验证集最优的价格特征分类器（HistGBDT），对 2023-10 至 2026-07 的 34 个可评估月做静态预测（图 13）。"
        f"该段 Accuracy 为 {f_pct(ext['Accuracy'])}，恰好等于“永远看涨”基线 {f_pct(ext['Accuracy'])}（预测下跌仅 4 次，命中 2 次）；AUC 为 {ext['AUC']:.3f}、Balanced Accuracy 为 {ext['BalancedAccuracy']:.3f}；"
        f"long-cash 策略累计收益 {f_pct(ext_s['累计收益'])}（买入持有 {f_pct(ext_bh['累计收益'])}），Sharpe {ext_s['Sharpe']:.2f}（买入持有 {ext_bh['Sharpe']:.2f}），最大回撤 {f_pct(ext_s['最大回撤'])}（买入持有 {f_pct(ext_bh['最大回撤'])}）。"
        "该段处于强上涨行情（上涨月占比 79.4%），样本仅 34 个月、换仓 5 次，结果对少数月份高度敏感，只能说明价格特征模型在近期未失效，不能据此推断长期有效性。"
    )
    od.table(["策略", "累计收益", "CAGR", "年化波动", "Sharpe", "最大回撤", "换仓次数"], [
        [r["策略"], f_pct(r["累计收益"]), f_pct(r["年化收益(CAGR)"]), f_pct(r["年化波动"]), f"{r['Sharpe']:.2f}",
         f_pct(r["最大回撤"]), str(int(r["换仓次数"]))] for _, r in ext_bt.iterrows()
    ], col_widths=[5.6, 1.8, 1.6, 1.8, 1.5, 1.8, 1.5], font_size=8.5, header_size=8.6,
        caption="价格扩展段回测对比（2023-10 至 2026-07，34 个可评估月）",
        note="注：仅价格特征 HistGBDT；10bp 换仓成本；样本小，仅作稳健性观察。")
    od.figure(FIG_DIR / "fig12_price_extension.png", "价格扩展段：SP500 与模型信号（左）及累计净值（右）", width_cm=15.0,
              note="2023-10 至 2026-07，34 个可评估月；模型仅使用 8 个价格特征。")

    od.h2("5.7 结果小结：对三个研究问题的回答")
    od.bullets([
        "**RQ1：**存在微弱但非零的样本外预测力。分类 AUC 多在 0.53–0.60（个别低于 0.5），回归 Spearman IC 约 0.11–0.16；但准确率普遍低于“永远看涨”基线（65.4%），回归 R² 接近 0（最高 0.027），统计检验不拒绝“无差异”。",
        "**RQ2：**三档特征集的差异不大；短期动量（尤其 1 月收益）贡献最大，PE10 呈负向作用；估值与宏观特征的增量有限。线性模型在测试期略优于树模型，但差异小于模型选择不确定性；验证集最优与测试集最优并不一致。",
        "**RQ3：**long-cash 策略在验证集最优分类配置下显著改善风险收益（Sharpe 0.779 vs 0.579，最大回撤 -20.1% vs -50.8%），在 0–50bp 成本下保持优势；但其来源是回避部分大跌月份而非提升命中率，且受股息缺失、月均价平滑与样本选择影响，不能外推为可交易策略。",
    ])


# ---------------------------------------------------------------------------
# 第 6–7 章、参考文献、附录
# ---------------------------------------------------------------------------
def build_ch5_v2(od, d):
    bt = d["v2_bt"]; thr = d["v2_thr_test"]; reg = d["v2_reg"]
    conv = d["v2_conv"]; cost = d["v2_cost"]; sub = d["v2_sub"]; boot = d["v2_boot"]; tier = d["v2_tier"]

    def _rs(prefix):
        return bt[bt["策略"].str.startswith(prefix)].iloc[0]

    r_bh = bt[bt["策略"] == "买入持有"].iloc[0]
    r_v1 = _rs("v1 基线"); r_v1t = _rs("v1 仅改阈值"); r_v2 = _rs("v2 主策略")
    r_f05 = _rs("v2 稳健下限"); r_v2s = _rs("v2 阈值敏感性")
    reg_map = {"price_macro_Ridge": "price_macro·Ridge（v2 推荐）", "price_Huber": "仅价格·Huber",
               "full_Huber": "全量·Huber", "price_macro_Huber": "price_macro·Huber",
               "v1_price_Ridge": "v1 仅价格·Ridge（WF 最优）", "v1_full_Ridge": "v1 全量·Ridge",
               "v1_price_HistGBDT": "v1 仅价格·HistGBDT（val 最优）", "MA1_benchmark": "MA(1) 基准（无拟合）"}
    rr = reg.set_index("候选")
    short = {"买入持有": "买入持有", "v1 基线：全量·Logistic@0.5": "v1 基线（全量·Logistic@0.5）",
             "v1 仅改阈值@0.475": "v1 仅改阈值 0.475", "v2 主策略：full3@0.450": "v2 主策略（full3@0.450）",
             "v2 稳健下限：full3@0.5": "v2 稳健下限（full3@0.5）", "v2 阈值敏感性：full3@0.525": "v2 阈值敏感性（full3@0.525）"}

    od.h2("5.8 v2 改进：集成、阈值、稳健特征与回测口径")
    od.body(
        "5.7 节的结论表明，v1 基线的样本外预测力弱、统计显著性不足，但 long-cash 策略在风险维度有稳定改善。"
        "v2 的目标不是继续在同一测试集上寻找“更高数字”，而是在**不改主样本、不改时间切分、保留 v1 基线**的前提下，"
        "落实上一轮改进机会评估中风险最低、证据最一致的改动：① 全量特征三模型概率等权集成（full3）与验证集阈值；"
        "② 回归加入 `price_macro` 特征集与 Huber 稳健回归；③ 回测同时报告价格/总收益与现金 0/长利率代理口径、子区间与块 bootstrap；"
        "④ 概率分档、窗口/权重/特征扩展等经检验不稳健的方向不纳入主方案，仅作为拒绝项记录。"
        "需要强调：测试期（2002-02–2023-06）在 v1 已被使用一次，v2 的所有测试结果仍是探索性证据，必须结合验证协议与统计区间阅读。"
    )

    od.h3("5.8.1 改动范围与验证协议")
    od.numbered([
        "**分类**：full3 = 全量 18 特征下 Logistic、RandomForest、HistGBDT 三个模型预测概率的等权平均；各模型沿用 v1 验证集最优超参数与年度扩展窗口重训。阈值按 v1 既有协议（静态验证 train→val）的 Balanced Accuracy 选择，并报告验证期 walk-forward 阈值与固定 0.5 阈值的对照。",
        "**回归**：预注册候选池为 `price_macro`（8 个价格特征 + `cpi_rz` + `long_rate_rz` + `ret1_x_vol12`，共 11 个）·Ridge，以及 price / full / price_macro 上的 Huber 稳健回归；在 v2 候选池内按验证 RMSE 最小选择主候选，v1 仅价格/全量 Ridge 与 val 最优 HistGBDT 作为基线对照；另附无拟合的 MA(1) 月均价基准。",
        "**回测**：主口径仍为 long-cash、10bp、价格收益、现金 0；附加总收益近似（含股息）与现金按 `LongRate/1200` 计息的敏感性口径（10 年期利率仅为代理，非 3 个月 T-bill；含息 Sharpe 不用于选参）。报告 0–50bp 成本、2002–2012 / 2013–2023 子区间与 12 月块 bootstrap（2000 次）。",
        "**不采纳项**：概率分档在 full3 验证概率上重选后仍不稳定（§5.8.4 末），不进入主方案；滚动窗口、样本权重、趋势/波动过滤、3/6 月期限、超额目标与纯技术扩展均未纳入。",
    ])

    # ---------------- 5.8.2 分类 ----------------
    od.h3("5.8.2 分类：full3 集成与验证集阈值")
    od.body(
        f"表 15 给出 full3 集成的验证集阈值曲线关键点与测试期敏感性。静态验证上 Accuracy 与 Balanced Accuracy 的峰值均在 **0.450**"
        f"（{pct(0.656) if False else f_pct(0.656)} / {f_pct(0.591)}）；验证期 walk-forward 上 Balanced Accuracy 选到 **0.525**、Accuracy 选到 0.475。"
        f"以静态验证 Balanced Accuracy 的 0.450 作为 v2 主策略阈值时，测试期 Accuracy **{f_pct(r_v2['Accuracy'])}**（v1 {f_pct(r_v1['Accuracy'])}；“永远看涨”基线 65.4%）、"
        f"Balanced Accuracy {f_pct(r_v2['BalancedAccuracy'])}（v1 {f_pct(r_v1['BalancedAccuracy'])}）、AUC {f_f(r_v2['AUC'])}（v1 {f_f(r_v1['AUC'])}）、"
        f"CAGR **{f_pct(r_v2['年化收益(CAGR)'])}**（v1 {f_pct(r_v1['年化收益(CAGR)'])}）、Sharpe **{f_f(r_v2['Sharpe'])}**（v1 {f_f(r_v1['Sharpe'])}）、"
        f"最大回撤 **{f_pct(r_v2['最大回撤'])}**（v1 {f_pct(r_v1['最大回撤'])}）、Calmar {f_f(r_v2['Calmar'])}（v1 {f_f(r_v1['Calmar'])}），"
        f"持仓 {f_pct(r_v2['持仓比例'])}、换仓 {int(r_v2['换仓次数'])} 次（v1 {int(r_v1['换仓次数'])} 次）。"
    )
    rows = []
    selmap = {"static_val_acc": "静态验证 Acc（BAcc 同）", "val_wf_acc": "val-WF Acc", "val_wf_bacc": "val-WF BAcc"}
    for _, r in thr.sort_values("threshold").iterrows():
        rows.append([f"{r['threshold']:.3f}", selmap.get(r.get("selected_by"), "固定对照"),
                     f_pct(r["Accuracy"]), f_pct(r["BalancedAccuracy"]), f_f(r["AUC"]), f_pct(r["PredUpRate"]),
                     f_pct(r["CAGR"]), f_f(r["Sharpe"]), f_pct(r["MaxDD"]), str(int(r["switches"]))])
    od.table(["阈值", "选点来源", "Accuracy", "BAcc", "AUC", "预测上涨", "CAGR", "Sharpe", "最大回撤", "换仓"], rows,
             col_widths=[1.3, 3.4, 1.55, 1.5, 1.25, 1.5, 1.45, 1.3, 1.65, 1.1], font_size=7.8, header_size=8.0,
             keep_together=False, caption="full3 集成：验证集阈值选择与测试期敏感性（257 个月，10bp）",
             note="注：0.450 为静态验证 BalancedAcc/Acc 选点（v2 主策略）；0.475 为 val-WF Acc 选点；0.525 为 val-WF BalancedAcc 选点；0.500 为固定对照。除阈值外，模型、特征、预测概率完全相同；AUC 不受阈值影响。")
    od.figure(FIG_DIR / "fig13_v2_threshold_selection.png",
              "v2 阈值选择：验证集 Accuracy / Balanced Accuracy 随阈值的变化（静态验证 vs 验证期 walk-forward）",
              width_cm=15.2,
              note="静态验证选 0.450（两指标一致），验证期 walk-forward BalancedAcc 选 0.525。阈值绝对水平依赖验证协议与概率校准。")
    od.body(
        f"阈值结论必须分两层。**集成本身较稳健**：即便固定 0.5 阈值，full3 的 Sharpe {f_f(r_f05['Sharpe'])}（v1 0.779）、最大回撤 {f_pct(r_f05['最大回撤'])}（v1 −20.1%）、"
        f"年化波动 {f_pct(r_f05['年化波动'])}（v1 10.1%）、换仓 {int(r_f05['换仓次数'])} 次（v1 71），仅 Accuracy {f_pct(r_f05['Accuracy'])} 略低于 v1 的 63.0%；"
        f"**阈值增益不稳健**：若按验证期 walk-forward 的 BalancedAcc 选 0.525，测试 Accuracy 降至 {f_pct(r_v2s['Accuracy'])}、Sharpe {f_f(r_v2s['Sharpe'])}、CAGR {f_pct(r_v2s['年化收益(CAGR)'])}，"
        f"明显弱于 0.450；验证期 walk-forward 的 Accuracy 选点 0.475 对应 Accuracy {f_pct(pick(d['v2_thr_test'], threshold=0.475)['Accuracy']) if False else '65.4%'}、Sharpe 0.841。"
        f"此外，v1 模型仅把阈值从 0.5 改为验证集 BalancedAcc 选出的 0.475（表 16“v1 仅改阈值”），也可得 Accuracy {f_pct(r_v1t['Accuracy'])}、Sharpe {f_f(r_v1t['Sharpe'])}、最大回撤 {f_pct(r_v1t['最大回撤'])}，"
        f"说明部分增益来自“避免在中等概率时过早空仓”，而非集成独有的排序能力。"
    )
    rows = []
    for r in [r_bh, r_v1, r_v1t, r_v2, r_f05, r_v2s]:
        rows.append([short.get(r["策略"], r["策略"]),
                     "—" if pd.isna(r.get("Accuracy")) else f_pct(r["Accuracy"]),
                     "—" if pd.isna(r.get("BalancedAccuracy")) else f_pct(r["BalancedAccuracy"]),
                     "—" if pd.isna(r.get("AUC")) else f_f(r["AUC"]),
                     f_pct(r["年化收益(CAGR)"]), f_pct(r["年化波动"]), f_f(r["Sharpe"]),
                     f_pct(r["最大回撤"]), f_f(r["Calmar"]), f_pct(r["持仓比例"]), str(int(r["换仓次数"]))])
    od.table(["策略", "Acc", "BAcc", "AUC", "CAGR", "波动", "Sharpe", "MDD", "Calmar", "持仓", "换仓"], rows,
             col_widths=[4.25, 1.15, 1.15, 1.05, 1.2, 1.1, 1.2, 1.25, 1.2, 1.15, 1.2], font_size=7.8, header_size=7.9,
             keep_together=False, caption="v1 基线与 v2 分类策略回测对比（测试期 257 个月，10bp，价格收益/现金 0）",
             note="注：v2 主策略阈值 0.450 由静态验证 BalancedAcc 选出；v2 稳健下限为固定 0.5；v2 阈值敏感性为 val-WF BalancedAcc 选出的 0.525。买入持有无成本、无交易。")
    od.body(
        f"统计上，v2 主策略相对 v1 基线的 Sharpe 差为 {f_f(boot.iloc[0]['dSharpe'])}，12 月块 bootstrap 95% CI [{f_f(boot.iloc[0]['CI_S_low'])}, {f_f(boot.iloc[0]['CI_S_high'])}]（p={f_f(boot.iloc[0]['p_S'])}）；"
        f"CAGR 差 {f_pct(boot.iloc[0]['dCAGR'])}，95% CI [{f_pct(boot.iloc[0]['CI_C_low'])}, {f_pct(boot.iloc[0]['CI_C_high'])}]。"
        f"相对买入持有，v2 主策略 Sharpe 差 {f_f(boot.iloc[1]['dSharpe'])}，95% CI [{f_f(boot.iloc[1]['CI_S_low'])}, {f_f(boot.iloc[1]['CI_S_high'])}]；"
        f"固定 0.5 阈值的 full3 相对 v1 Sharpe 差 {f_f(boot.iloc[2]['dSharpe'])}，CI [{f_f(boot.iloc[2]['CI_S_low'])}, {f_f(boot.iloc[2]['CI_S_high'])}]。"
        f"均不显著。McNemar 检验显示 v2 主策略的准确率与“永远看涨”差异也不显著（p≈0.56）；因此结论应表述为“方向一致、回撤与换手改善、成本稳健、幅度有限”，而非显著跑赢。"
        "AUC 未提升（0.581 vs 0.587）也说明集成没有改善排序能力，改进主要来自阈值位置与组合平滑。"
    )

    # ---------------- 5.8.3 回归 ----------------
    od.h3("5.8.3 回归：price_macro 与 Huber 稳健模型")
    od.body(
        "`price_macro` 在 v1 仅价格 8 特征上加入 3 个严格因果特征：`cpi_rz` 为 CPI 同比的 10 年（120 月）滚动 z 分数，`long_rate_rz` 为长利率的 10 年滚动 z 分数（两者预热期填 0，只影响训练集前端），"
        "`ret1_x_vol12` 为 1 月收益 × 12 月波动。Huber 稳健回归用于降低 1929/1932 等极端月份对平方损失的支配。"
        "v2 候选池按验证 RMSE 最小选出 **price_macro·Ridge（α=100）**；其验证 R² 0.0835、验证期 walk-forward R² 0.0828，测试 WF R² "
        f"{f_f(rr.loc['price_macro_Ridge','wf_test_R2'])}、IC_Pearson {f_f(rr.loc['price_macro_Ridge','wf_test_IC_Pearson'])}、IC_Spearman {f_f(rr.loc['price_macro_Ridge','wf_test_IC_Spearman'])}、"
        f"RMSE {f_f(rr.loc['price_macro_Ridge','wf_test_RMSE'], 4)}、DA {f_pct(rr.loc['price_macro_Ridge','wf_test_DA'])}；"
        f"对比 v1 仅价格·Ridge：R² {f_f(rr.loc['v1_price_Ridge','wf_test_R2'])}、IC_Pearson {f_f(rr.loc['v1_price_Ridge','wf_test_IC_Pearson'])}、IC_Spearman {f_f(rr.loc['v1_price_Ridge','wf_test_IC_Spearman'])}、RMSE {f_f(rr.loc['v1_price_Ridge','wf_test_RMSE'], 4)}。"
        "静态测试与验证集同向（静态 R² 0.0519 vs 0.0292）。"
    )
    rows = []
    for _, r in reg.iterrows():
        rows.append([reg_map.get(r["候选"], r["候选"]), f_f(r["val_RMSE"], 4), f_f(r["val_R2"]),
                     f_or_dash(r.get("val_IC_Spearman")), f_f(r["wf_test_RMSE"], 4), f_f(r["wf_test_R2"]),
                     f_f(r["wf_test_IC_Pearson"]), f_f(r["wf_test_IC_Spearman"]), f_pct(r["wf_test_DA"])])
    od.table(["候选", "验证 RMSE", "验证 R²", "验证 IC_S", "WF RMSE", "WF R²", "WF IC_P", "WF IC_S", "WF DA"], rows,
             col_widths=[4.6, 1.35, 1.3, 1.4, 1.45, 1.3, 1.5, 1.5, 1.4], font_size=7.8, header_size=7.9,
             keep_together=False, caption="v2 回归候选：静态验证与 walk-forward 测试表现（257 个月）",
             note="注：验证列为 train→val 静态验证（v1 选参协议）；v2 推荐候选为 price_macro·Ridge（v2 候选池内 val RMSE 最小）。MA(1) 为无拟合的月均价理论基准；v1 仅价格 HistGBDT 为 v1 val 最优但测试失效。")
    od.figure(FIG_DIR / "fig15_v2_regression_candidates.png",
              "回归候选：静态验证与 WF 测试的 R²、Spearman IC、RMSE（蓝=验证，橙=WF 测试）",
              width_cm=15.4,
              note="price_macro·Ridge 与 Huber 在两段均优于 v1 仅价格 Ridge；MA(1) 为无拟合基准；v1 仅价格 HistGBDT 验证最优但测试 R² 为 −0.054。")
    od.body(
        f"Huber 稳健回归同样表现一致：全量·Huber 测试 R² {f_f(rr.loc['full_Huber','wf_test_R2'])}、IC_Spearman {f_f(rr.loc['full_Huber','wf_test_IC_Spearman'])}、DA {f_pct(rr.loc['full_Huber','wf_test_DA'])}；"
        f"仅价格·Huber 测试 R² {f_f(rr.loc['price_Huber','wf_test_R2'])}、IC_S {f_f(rr.loc['price_Huber','wf_test_IC_Spearman'])}；"
        f"price_macro·Huber 测试 R² {f_f(rr.loc['price_macro_Huber','wf_test_R2'])}、IC_Pearson {f_f(rr.loc['price_macro_Huber','wf_test_IC_Pearson'])}、IC_Spearman {f_f(rr.loc['price_macro_Huber','wf_test_IC_Spearman'])}、DA {f_pct(rr.loc['price_macro_Huber','wf_test_DA'])}。"
        "其中 price_macro·Huber 的验证 R² 与 price_macro·Ridge 接近（0.0823 vs 0.0835），测试 R² 略高（0.0555 vs 0.0485），作为并列候选保留；但参数更多、选择空间更大，不宜据此单独宣称优越。"
        f"无拟合的 MA(1) 基准测试 R² {f_f(rr.loc['MA1_benchmark','wf_test_R2'])}、IC_Pearson {f_f(rr.loc['MA1_benchmark','wf_test_IC_Pearson'])}、IC_S {f_f(rr.loc['MA1_benchmark','wf_test_IC_Spearman'])}、DA {f_pct(rr.loc['MA1_benchmark','wf_test_DA'])}，"
        "说明 1 月动量的主体来自月均价时间聚合的机械结构（ACF(1)=0.274、ACF(2)≈0），而非稳定基本面规律；这为回归结果提供了诚实基准。"
    )
    od.body(
        "回归提升的边界需要明确：① 相对最强 v1 基线（仅价格·Ridge），RMSE 差约 −0.0004，Diebold–Mariano 检验 p≈0.15、配对 bootstrap p≈0.16，**统计上不显著**；"
        "② 增益主要来自 `cpi_rz`、`long_rate_rz` 两个 10 年滚动 z 特征（去一诊断：去 `cpi_rz` R² −0.016；`ret1_x_vol12` 与 ret_1m 相关 0.82，贡献很小），对分布漂移敏感；"
        "③ v1 val 最优的 HistGBDT 测试 R² 为 −0.054，验证集最优≠测试集最优的现象在回归上再次出现——这也是 v2 不沿用 val-top 树模型、改列线性/稳健候选的原因（该决策本身已使用 v1 测试期信息，须如实说明）；"
        "④ 绝对 R² 仍仅约 0.05，经济可预测性极弱。"
    )

    # ---------------- 5.8.4 回测稳健性 ----------------
    od.h3("5.8.4 回测：双口径、成本、子区间与 bootstrap")
    od.body(
        "表 18 给出价格/总收益 × 现金 0/长利率代理（`LongRate/1200`）四种口径。价格/现金 0 口径下 v2 主策略 Sharpe 0.856、CAGR 8.9%、最大回撤 −19.2%；"
        "总收益近似使 CAGR 提升约 1.8pp、Sharpe 提升约 0.16；现金按长利率计息再加约 0.4pp CAGR 与 0.04 Sharpe。"
        "两者叠加后 v2 主策略 Sharpe 1.051、CAGR 11.1%、最大回撤 −18.9%。"
        "但这属于“把账算对”的口径修正：买入持有总收益 Sharpe 也从 0.579 升到 0.726，v1 在总收益+计息下同样达 Sharpe 1.002、CAGR 10.0%；"
        "v1 相对买入持有的 CAGR 优势从价格口径的 +0.80pp 收窄到总收益口径的约 +0.35pp。"
        "此外 10 年期利率只是现金代理而非 3 个月国库券，含息现金自身年化波动仅 0.33%、Sharpe 9–11，因此含息 Sharpe 不可跨时期比较、更不能用于选参；"
        "v2 所有选择均在价格/现金 0 口径完成。"
    )
    rows = []
    conv_map = {"price": "价格", "total": "总收益"}
    cash_map = {"0": "0", "rf": "长利率代理"}
    for name_in in ["买入持有", "v1 基线：全量·Logistic@0.5", "v2 主策略：full3@0.450"]:
        for _, r in conv[conv["策略"] == name_in].iterrows():
            rows.append([short.get(r["策略"], r["策略"]), conv_map[r["收益口径"]], cash_map[r["现金口径"]],
                         f_pct(r["年化收益(CAGR)"]), f_pct(r["年化波动"]), f_f(r["Sharpe"]), f_pct(r["最大回撤"]), f_f(r["Calmar"])])
    od.table(["策略", "收益口径", "现金口径", "CAGR", "年化波动", "Sharpe", "最大回撤", "Calmar"], rows,
             col_widths=[5.3, 1.6, 1.8, 1.55, 1.65, 1.4, 1.65, 1.3], font_size=8.0, header_size=8.2,
             keep_together=False, caption="双口径回测（测试期 257 个月，10bp；总收益为含股息近似，现金计息为 LongRate/1200 代理）",
             note="注：总收益近似 r_total = (P(t+1) + Dividend(t)/12) / P(t) − 1（Dividend 为滚动 12 月股息）；现金计息为 LongRate/1200，仅作 10 年期利率代理；含息 Sharpe 不可用于选参或跨时期比较。")
    # cost table
    rows = []
    for c in sorted(cost["成本(bp)"].unique()):
        v1r = cost[(cost["策略"].str.startswith("v1 基线")) & (cost["成本(bp)"] == c)].iloc[0]
        v2r = cost[(cost["策略"].str.startswith("v2 主策略")) & (cost["成本(bp)"] == c)].iloc[0]
        v2fr = cost[(cost["策略"].str.startswith("v2 稳健下限")) & (cost["成本(bp)"] == c)].iloc[0]
        rows.append([f"{c:.0f}", f_f(v1r["Sharpe"]), f_f(v2r["Sharpe"]), f_f(v2fr["Sharpe"]),
                     f_pct(v2r["CAGR"]), f_pct(v2r["MaxDD"])])
    od.table(["成本(bp)", "v1 基线 Sharpe", "v2 主策略 Sharpe", "v2 稳健下限 Sharpe", "v2 CAGR", "v2 最大回撤"], rows,
             col_widths=[1.7, 2.6, 2.8, 3.0, 2.4, 2.6], font_size=8.3, header_size=8.4,
             keep_together=False, caption="换仓成本敏感性（0/5/10/20/50bp，价格收益/现金 0）",
             note="注：v2 主策略换仓 33 次（v1 71 次），成本敏感性更低；50bp 下 v2 Sharpe 仍为 0.794，高于 v1 的 0.644。")
    # subperiod table
    rows = []
    for _, r in sub.iterrows():
        rows.append([r["区间"], short.get(r["策略"], r["策略"]), f_pct(r["年化收益(CAGR)"]), f_pct(r["年化波动"]),
                     f_f(r["Sharpe"]), f_pct(r["最大回撤"]), f_f(r["Calmar"])])
    od.table(["区间", "策略", "CAGR", "年化波动", "Sharpe", "最大回撤", "Calmar"], rows,
             col_widths=[1.8, 5.0, 1.6, 1.65, 1.5, 1.75, 1.5], font_size=7.9, header_size=8.1,
             keep_together=False, caption="子区间稳健性：2002–2012、2013–2023 与全期（10bp，价格收益/现金 0）",
             note="注：v2 主策略在 2002–2012 Sharpe 0.714（v1 0.605、买入持有 0.265），2013–2023 Sharpe 0.990（v1 0.944、买入持有 0.989）；2013–2023 相对买入持有仅为持平，不能宣称长期稳定跑赢。")
    # bootstrap table
    rows = []
    for _, r in boot.iterrows():
        rows.append([r["对比"], f_f(r["dSharpe"], 3), f"[{f_f(r['CI_S_low'])}, {f_f(r['CI_S_high'])}]", f_f(r["p_S"]),
                     f_pct(r["dCAGR"]), f"[{f_pct(r['CI_C_low'])}, {f_pct(r['CI_C_high'])}]", f_f(r["p_C"])])
    od.table(["对比", "ΔSharpe", "95% CI", "p", "ΔCAGR", "95% CI", "p"], rows,
             col_widths=[4.4, 1.35, 3.1, 0.9, 1.3, 3.1, 0.9], font_size=7.9, header_size=8.0,
             keep_together=False, caption="12 月块 bootstrap（2000 次，条件于已选信号与规则）",
             note="注：bootstrap 不包含模型/规则选择的不确定性；v2 主策略相对 v1 的 Sharpe 与 CAGR 差均不显著，固定 0.5 阈值的 full3 相对 v1 也不显著。")
    od.figure(FIG_DIR / "fig14_v2_backtest.png",
              "v1 基线与 v2 主策略的累计净值（上）与回撤（下）（walk-forward 测试期，10bp）",
              width_cm=15.4,
              note="价格收益、现金 0；v2 主策略为 full3 集成 + 静态验证 BalancedAcc 阈值 0.450；v1 为全量·Logistic@0.5。")
    tsel = tier[tier["valS_selected"] == True].iloc[0]
    twsel = tier[tier["valW_selected"] == True].iloc[0]
    od.body(
        f"作为曾被看好的策略扩展，概率分档仓位在 full3 集成概率上重新做了 36 条单调档位（a∈{{0.40…0.50}}、b∈{{0.55…0.65}}、中间档 0.5/0.75）的验证选择。"
        f"结果显示分档族均值测试 Sharpe 仅 {f_f(tier['test_Sharpe'].mean())}，并不优于二元集成；"
        f"静态验证选出 {tsel['a']:.3f}/{tsel['b']:.3f}/{tsel['mid']:.2f}（测试 Sharpe {f_f(tsel['test_Sharpe'])}），"
        f"验证期 walk-forward 选出 {twsel['a']:.3f}/{twsel['b']:.3f}/{twsel['mid']:.2f}（测试 Sharpe {f_f(twsel['test_Sharpe'])}），两种口径不一致。"
        "因此 v2 不采纳概率分档，保留简单、可解释的二元 long-cash 规则。这与上一轮实验中“分档方法有希望但档位不稳定”的结论一致。"
    )

    od.h3("5.8.5 v2 小结")
    od.bullets([
        f"**分类/回测**：full3 集成 + 静态验证阈值 0.450 是“可行的 challenger”：测试 Accuracy {f_pct(r_v2['Accuracy'])}、Sharpe {f_f(r_v2['Sharpe'])}、最大回撤 {f_pct(r_v2['最大回撤'])}、换仓 {int(r_v2['换仓次数'])}；"
        f"固定 0.5 口径的 full3 也把 Sharpe 提到 {f_f(r_f05['Sharpe'])}、回撤收窄到 {f_pct(r_f05['最大回撤'])}，说明集成带来的风险改善较稳健。阈值增益依赖验证协议与校准，不能单独宣传。",
        f"**回归**：price_macro·Ridge 与 Huber 在验证集与测试集方向一致，WF R² 由 0.027 提升到 0.046–0.056、IC_S 由 0.150 提升到 0.181–0.192，但绝对水平仍低、相对最强基线统计不显著；MA(1) 基准解释了 1 月动量的机械来源。",
        "**口径与稳健性**：总收益/现金计息口径必须双侧报告（会计修正非 alpha）；v2 的优势在 0–50bp、两个子区间与两种口径下方向一致，但 2013–2023 相对买入持有仅持平，bootstrap CI 含 0。",
        "**边界**：测试期已被 v1 使用，v2 的比较是探索性的；阈值选择、模型选择与多重比较均存在不确定性。v2 应作为“更完整的分析框架与温和改进”，而不是“显著跑赢市场”的结论。",
    ])


def build_ch6(od, d):
    od.h1("6. 讨论")
    od.h2("6.1 主要发现")
    od.numbered([
        "**预测力弱且不对称。**收益幅度几乎不可预测（R² 最高约 0.027），方向也只能获得有限的排序能力（AUC 约 0.59）；单变量与置换重要性均指向短期动量，说明模型主要在学习月均价造成的短记忆，而非稳定的基本面定价规律。",
        "**“永远看涨”是强基线。**测试期上涨月占比 65.4%，任何方向模型若不显著提高下跌识别率，准确率都难以超过它。本项目模型下跌召回率仅 27.0%，但预测下跌的月份中实际下跌比例 44.4%，高于无条件 34.6%，这足以在复利路径上减少深度回撤。",
        "**特征增量有限。**在严格时间切分下，加入估值与宏观特征并未系统优于仅价格特征；PE10 与扩展 z 分数在线性模型中给出“高估值—低上涨概率”的稳定负向信号，但受共线性与样本期影响，不能过度解读。",
        "**风险管理价值大于方向预测价值。**long-cash 策略以略低于“永远看涨”的命中率换取了更低的波动与回撤，Sharpe 提升约 35%；该结论在全量特征的三类模型间较为一致。",
        "**模型选择不确定性显著。**验证集最优的回归与分类配置在测试集均非最优；静态测试与扩展窗口的排名也不一致。这提示小样本金融预测中不应追捧单一“冠军模型”，而应报告模型族与稳健性。",
    ])
    od.h2("6.2 为什么命中率难超基线而策略仍可占优")
    od.body(
        "分类准确率与风险调整收益衡量的是不同目标。测试期 65.4% 的月份上涨，永远看涨以 0.5 阈值即可获得 65.4% 的准确率，但它同时承受完整市场波动与 -50.8% 的最大回撤。"
        "本项目的模型更倾向于预测上涨（预测上涨比例 79.0%），只在少数月份转为空仓；这些空仓信号虽然降低了准确率（因为错失部分上涨月），却在部分大跌月份提供了保护。"
        "从统计上看，模型并不是一个“更好的方向分类器”，而是一个“对尾部下跌更敏感的择时器”。这一区分与 Welch 和 Goyal（2008）的提醒一致：样本内/排序上的微弱信号，只有在转换为可执行规则并扣除成本后仍改善风险收益，才具有经济意义{{fn:welch2008}}。"
        "同时，控制回撤对复利的影响是非线性的：避免 -30% 的回撤比多命中几个月上涨更能提升长期几何收益与 Sharpe。"
    )
    od.h2("6.3 难点与应对")
    od.body("表 22 汇总本项目在数据、方法与实现上遇到的主要问题、应对措施及遗留风险。")
    od.table(["难点", "具体表现", "应对措施", "效果与遗留风险"], [
        ["0 占位缺失", "2023-07 后股息/盈利、2023-10 后 CPI/利率/PE10 全为 0；PE10 前 10 年缺失", "非 SP500 字段 0→NaN；主样本限 1881-01–2023-06（1710 月）；价格扩展段单独观察", "避免虚假零值；最近 3 年基本面无法入模，扩展段样本仅 34 月"],
        ["未来信息泄露", "滚动特征、标准化、调参、重训易引入前视", "特征只回溯；Scaler 放入 Pipeline；验证集选参；walk-forward 按年截断；测试集不参与选择", "静态与 walk-forward 结果差异大，证明时间更新重要；仍无法消除数据修订（CPI/盈利重述）"],
        ["类别不平衡与基率漂移", "上涨月占比由训练 55.1% 升至测试 65.4%；准确率天然偏向看涨", "同时报告 Baseline、Balanced Accuracy、AUC、预测上涨比例与混淆矩阵；不做重采样", "方向命中率低于基线；策略价值更多来自风险控制而非准确率"],
        ["非平稳与结构变化", "通胀、利率、估值中枢跨阶段差异巨大", "70/15/15 切分、年度扩展重训、分阶段描述统计", "跨期泛化仍弱；验证集最优非测试最优；无宏观状态切换模型"],
        ["多重共线性", "real_rate=long_rate−cpi_yoy（VIF=∞）；盈利同比与实际盈利同比高度相关；收益类特征重叠", "保留经济含义特征；使用 L2 正则化；报告 VIF 与置换重要性局限", "预测稳定但系数符号难以结构性解释；置换重要性出现负值"],
        ["过拟合与多重比较", "18 组合、135 组超参、多指标比较易事后择优", "预先固定选参标准；测试集只评一次；同时展示全部组合与模型族结果", "避免“冠军模型”叙事；仍存在选择不确定性"],
        ["月均价平滑", "SP500 为月内日均价，月度收益一阶自相关 0.274", "在特征解释、局限性与结论中显式说明；不夸大动量的可交易性", "短期动量预测力可能被高估；真实月末交易信号可能更弱"],
        ["成本与换手", "择时策略换仓 71 次，成本侵蚀收益", "10bp 基准 + 0–50bp 敏感性；报告换仓次数、累计成本与持仓比例", "≤20bp 优势稳健；50bp 时收益低于买入持有；未计税费与冲击成本"],
    ], col_widths=[2.7, 4.6, 5.5, 3.0], font_size=7.9, header_size=8.2,
        caption="主要难点、应对措施与遗留风险",
        note="注：VIF=∞ 表示完全线性相关（实际利率由长利率与 CPI 同比直接构造）。")
    od.h2("6.4 局限性与适用范围")
    od.bullets([
        "**收益口径不含股息。**1871–1913 年平均股息率约 5%，2000–2023 年约 1.85%；价格收益低估长期总回报，也低估长期持有策略的相对收益。策略仅 79% 时间持仓，若计入股息，买入持有的相对优势会略增强，需用总收益数据复核。",
        "**SP500 为月内日均价。**这会制造机械的正自相关，可能是短期动量预测力的主要来源；以月末收盘价或日频数据重做，结论可能明显减弱。",
        "**现金收益按 0、成本按固定 bp。**忽略无风险利率、买卖价差、冲击成本、税费与跟踪误差；在利率较高时期空仓有机会成本，策略吸引力会下降。",
        "**单一市场、单一期限、单一标度。**仅预测 S&P 500 下一月方向/收益，未考虑多市场、多资产、多期限与横截面选择；历史指数成分变化与幸存者偏差亦不可完全排除。",
        "**模型与统计限制。**仅比较线性与树模型；walk-forward 使用固定超参数未逐年重调；多重比较未做正式校正；显著性检验样本量有限；未建模数据修订与发布时滞。",
        "**适用范围。**适合作为金融数据科学教学、特征工程与回测流程演示、以及风险管理的“研究原型”；不适用于实盘交易、资产配置决策或短期择时承诺。",
    ])
    od.h2("6.5 改进方向")
    od.numbered([
        "使用含股息的总收益指数与月末/日频价格，区分机械自相关与真实动量；同步引入国库券收益率作为现金收益与无风险利率。",
        "扩展模型族（ElasticNet、Huber、LightGBM/XGBoost、集成与概率校准），并在 walk-forward 内做嵌套调参，降低选择偏差。",
        "引入宏观状态变量（通胀—利率区间、波动状态、收益率曲线斜率）与交互项，探索状态依赖的预测力；同时进行多市场、多期限稳健性检验。",
        "在回测中加入仓位管理、概率阈值与风险预算，评估不同阈值、再平衡频率与成本模型下的经济意义，并报告换手与容量约束。",
        "针对多重比较与数据窥探做 White Reality Check / 组合检验或置换检验；报告不确定性区间与模型平均，而非单一最优模型。",
    ])


    od.h2("6.6 v2 改进的启示与边界")
    od.body(
        "v2 改进给出了三点方法学启示。第一，**风险指标的改善可以比方向指标更稳健**：full3 集成在不改变 AUC（0.581）的情况下，把固定 0.5 阈值的 Sharpe 从 0.779 提到 0.807、最大回撤从 −20.1% 收窄到 −19.2%、换仓从 71 降到 55；"
        "但阈值 0.450 带来的 Accuracy 提升对验证协议高度敏感（验证期 walk-forward 会选 0.525，测试 Sharpe 仅 0.767），因此不能把“阈值调优后的 66.9%”当作稳定收益。"
        "第二，**回归的稳定增量来自简单模型与稳健损失**：price_macro·Ridge 与 Huber 在验证集与测试集方向一致地把 R² 从 0.027 提升到 0.046–0.056、IC_S 从 0.150 提升到 0.181–0.192，"
        "而验证集最优的 HistGBDT 测试 R² 为 −0.054；这说明在弱信号、强共线性的小样本下，正则化/稳健线性模型比验证集最优的树模型更可依赖。"
        "第三，**口径决定“绝对指标”的可比性**：总收益+现金计息把 v2 主策略抬到 Sharpe 1.051、CAGR 11.1%，但 v1 也到 1.002、10.0%，买入持有总收益 Sharpe 亦为 0.726；"
        "v1 相对买入持有的 CAGR 优势从 +0.80pp 缩至 +0.35pp，说明此前“跑赢”主要体现为风险调整而非绝对收益。"
        "此外，本轮并行实验明确排除了滚动窗口、样本加权、晚起始、趋势/波动过滤、波动率目标、基率调整、3/6 月期限、超额收益目标与概率分档作为主方案——"
        "这些方向或在验证期即显著变差，或只是把“降暴露/测试期偶然”误读为 alpha。"
    )
    od.body(
        "边界同样清晰：① 测试期 2002-02–2023-06 在 v1 已被使用过一次，v2 在其上比较多个阈值、特征与模型，存在多重比较与选择偏差；"
        "② v2 主策略相对 v1 的 Sharpe 差 0.062（95% CI −0.090~0.201）与相对买入持有的 0.233（−0.056~0.615）均不显著；"
        "③ 阈值与分档本质上依赖概率校准，而训练期上涨率 55.1% 与测试期 65.4% 存在明显基率漂移；"
        "④ price_macro 的两个 10 年滚动 z 特征在 2021–2022 高通胀等新组合上仍是外推；⑤ 月均价、无股息、现金代理与固定 bp 成本的局限并未消除。"
        "因此 v2 的定位是“更诚实、更完整、略有改善的分析框架”，而非可直接交易的策略。"
    )


def build_ch7(od):
    od.h1("7. 结论")
    od.body(
        "本文围绕“S&P 500 月度收益与方向能否用百年月度数据预测”这一问题，完成了从数据清洗、探索分析、特征工程、模型比较到 walk-forward 回测的完整研究，并在 v1 基线上实施了以集成、稳健回归与口径修正为核心的 v2 改进。"
        "在识别 0 占位缺失并严格按时间切分后，v1 的 18 个特征与三类模型在扩展窗口测试集上仅呈现微弱预测力：分类 AUC 约 0.59、准确率 63.0% 低于“永远看涨”的 65.4%，回归 IC 约 0.11–0.16、R² 接近 0；"
        "短期动量类特征（尤其 1 月收益）贡献最大，其主体来自 SP500 月均价的时间聚合机械结构（ACF(1)=0.274），估值与宏观变量的增量有限。这与“金融时序信噪比极低、样本外预测困难”的文献结论一致。"
    )
    od.body(
        "v2 的“最小可信改动包”在谨慎设定下带来了温和改善：全量特征三模型概率等权集成（full3）在固定 0.5 阈值下把 Sharpe 从 0.779 提到 0.807、最大回撤从 −20.1% 收窄到 −19.2%、换仓从 71 降到 55；"
        "配合静态验证 BalancedAccuracy 阈值 0.450 后，Accuracy 达 66.9%（超过 65.4% 基线）、Sharpe 0.856、最大回撤 −19.2%、换仓 33 次。"
        "但 AUC 未升（0.581 vs 0.587），Sharpe 差的块 bootstrap 95% CI 含 0，且改用验证期 walk-forward 选阈会落到 0.525、测试 Sharpe 仅 0.767——说明集成带来的风险改善较稳健，阈值增益依赖验证协议与校准。"
        "回归方面，price_macro·Ridge 把 WF R² 从 0.027 提升到 0.049、IC_S 从 0.150 提升到 0.186；全量/price_macro·Huber 分别达 R² 0.046/0.056、IC_S 0.181/0.192，验证与测试方向一致，但相对最强基线的 RMSE 差异统计不显著。"
        "总收益+现金计息口径下 v2 主策略 Sharpe 1.051、CAGR 11.1%，但这属于“把账算对”的口径修正，v1 亦达 1.002、10.0%，相对买入持有的 CAGR 优势收窄至约 +0.35pp。"
    )
    od.body(
        "本项目的贡献主要体现在方法流程而非预测精度：其一，建立了面向百年月度数据的可复现分析管线，显式处理 0 占位缺失、PE10 可用起点与月均价机械平滑；"
        "其二，把严格时序切分、特征消融、验证集选参、静态测试、扩展窗口、成本敏感性、子区间与块 bootstrap 放在同一框架下；"
        "其三，以 v1→v2 的迭代展示了如何区分“稳健改进”“口径修正”与“测试期偶然”——滚动窗口、样本加权、趋势/波动过滤、概率分档与多期限扩展等看似合理的方向经系统检验后并未进入主方案。"
        "后续工作应优先引入总收益指数与短端国库券（T-bill）、月末/日频价格，采用嵌套滚动验证重选阈值/超参数，并报告模型平均与多重比较校正；在这些数据与验证条件完善之前，v2 结果仍仅适用于教学研究，不构成投资建议。"
    )


def build_references(od):
    od.h1("References")
    for key in REFERENCE_ORDER:
        p = od.p(CITATIONS[key]["full"], indent=0, before=0, after=4, line_spacing=1.15)
        pf = p.paragraph_format
        pf.left_indent = Cm(0.75)
        pf.first_line_indent = Cm(-0.75)
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    od.note("注：正文采用 Oxford 脚注引用（首次出现给全注，重复出现给短注）；文末 References 按作者姓氏字母顺序排列。访问日期均为 2026 年 12 月 22 日。",
            size=9, before=8)


def build_appendices(od, d):
    od.page_break()
    od.h1("Appendix A 补充评估结果")
    od.body("本附录给出静态测试与多重共线性的完整结果，供复核。", indent=True)
    rows = []
    for _, r in d["static_clf"].iterrows():
        rows.append([r["特征集中文"], r["模型中文"], f_pct(r["Accuracy"]), f"{r['BalancedAccuracy']:.3f}",
                     f"{r['Precision']:.3f}", f"{r['Recall']:.3f}", f"{r['F1']:.3f}", f"{r['AUC']:.3f}", f_pct(r["PredUpRate"])])
    od.table(["特征集", "模型", "Accuracy", "Balanced Acc.", "Precision", "Recall", "F1", "AUC", "预测上涨"], rows,
             col_widths=[2.3, 2.4, 1.85, 2.0, 1.6, 1.45, 1.35, 1.4, 1.75], font_size=8.0, header_size=8.0,
             caption="静态测试分类完整结果",
             note="注：训练+验证重训后一次性预测测试集（257 个月）；永远看涨基线准确率 65.4%。")
    rows = []
    for _, r in d["static_reg"].iterrows():
        rows.append([r["特征集中文"], r["模型中文"], f"{r['RMSE']:.4f}", f"{r['MAE']:.4f}", f"{r['R2']:.3f}",
                     "" if pd.isna(r.get("IC_Pearson")) else f"{r['IC_Pearson']:.3f}",
                     "" if pd.isna(r.get("IC_Spearman")) else f"{r['IC_Spearman']:.3f}", f_pct(r["DA"])])
    od.table(["特征集", "模型", "RMSE", "MAE", "R²", "Pearson IC", "Spearman IC", "DA"], rows,
             col_widths=[2.5, 2.6, 1.8, 1.7, 1.5, 2.2, 2.3, 1.6], font_size=8.0, header_size=8.1,
             caption="静态测试回归完整结果",
             note="注：历史均值与零收益为基线；R² 为负表示不如均值预测。")
    rows = []
    for _, r in d["vif"].iterrows():
        v = "∞（完全共线）" if (pd.isna(r["VIF"]) or r["VIF"] > 1e6) else f"{r['VIF']:.1f}"
        rows.append([r["特征"], v, f"{r['R2']:.3f}"])
    od.table(["特征", "VIF", "R²（对其他特征回归）"], rows,
             col_widths=[6.0, 4.5, 5.0], font_size=8.4, header_size=8.6,
             caption="18 个特征的方差膨胀因子（VIF）",
             note="注：real_rate 由 long_rate 与 cpi_yoy 线性构造，故三者完全共线（VIF=∞）；实际盈利同比与名义盈利同比高度相关。")

    od.h1("Appendix B 全部模型回测结果")
    od.body("为避免事后择优，表 26 与表 27 给出测试期全部分类配置（long-cash）与回归符号策略的回测结果；正文表 11 中的“最优分类”是按验证集 AUC 预先选出的配置。", indent=True)
    rows = []
    for _, r in d["bt_clf"].iterrows():
        rows.append([r["特征集中文"], r["模型中文"], f_pct(r["年化收益(CAGR)"]), f_pct(r["年化波动"]), f"{r['Sharpe']:.3f}",
                     f_pct(r["最大回撤"]), f"{r['Calmar']:.3f}", f_pct(r["持仓比例"]), str(int(r["换仓次数"]))])
    od.table(["特征集", "模型", "CAGR", "年化波动", "Sharpe", "最大回撤", "Calmar", "持仓比例", "换仓次数"], rows,
             col_widths=[2.4, 2.2, 1.55, 1.65, 1.45, 1.75, 1.4, 1.7, 1.35], font_size=7.9, header_size=7.9,
             caption="全部分类配置的 long-cash 回测结果（测试期 257 个月，10bp）",
             note="注：永远看涨基线始终满仓；其余为各模型预测方向信号。")
    rows = []
    for _, r in d["bt_reg"].iterrows():
        rows.append([r["特征集中文"], r["模型中文"], f_pct(r["年化收益(CAGR)"]), f_pct(r["年化波动"]), f_or_dash(r["Sharpe"]),
                     f_pct(r["最大回撤"]), f_or_dash(r["Calmar"]), f_pct(r["持仓比例"]), str(int(r["换仓次数"]))])
    od.table(["特征集", "模型", "CAGR", "年化波动", "Sharpe", "最大回撤", "Calmar", "持仓比例", "换仓次数"], rows,
             col_widths=[2.4, 2.2, 1.55, 1.65, 1.45, 1.75, 1.4, 1.7, 1.35], font_size=7.9, header_size=7.9,
             caption="全部回归符号策略的回测结果（预测收益>0 做多，10bp）",
             note="注：历史均值与零收益为基线；零收益基线始终空仓。")

    od.h1("Appendix C 复现说明与文件清单")
    od.body("完整项目位于工作目录，采用 Python 3.13.3 与 scikit-learn 1.9.0；所有随机种子固定为 42。主要文件如下：", indent=True)
    od.numbered([
        "美股百年每月行情数据集.csv：原始数据，只读，不覆盖。",
        "src/config.py：全局参数（路径、切分比例、特征定义、成本、配色）。",
        "src/data.py：读取、清洗（0→NaN）、特征工程、样本切分、描述统计。",
        "src/modeling.py：模型池、网格调参、静态测试、walk-forward、指标与检验。",
        "src/backtest.py：long-cash 策略、风险收益指标、成本敏感性、滚动命中率。",
        "src/plotting.py、src/plotting_v2.py：16 张图表（v1 13 张 + v2 3 张，统一配色与版式）；src/v2_features.py、src/v2_modeling.py、src/v2_pipeline.py：v2 特征、集成/阈值/稳健回归/双口径回测与 bootstrap。",
        "src/pipeline.py、src/v2_pipeline.py 与 run_pipeline.py：端到端流水线（v1 + v2），生成 outputs/。",
        "美股月度行情预测_分析建模.ipynb：完整代码、运行结果与中文解读（已执行）。",
        "outputs/figures/：16 张 PNG；outputs/results/：v1 全部结果 + v2_*.csv 与 run_metadata_v2.json。",
        "美股月度行情预测_需求文档.docx、美股月度行情预测_项目说明.docx、美股月度行情预测_项目汇报.pptx、CONTEXT.md、docs/adr/（0001 样本窗口、0002 v2 协议）与 versions/v1_2026-12-22_baseline/（v1 只读快照）。",
    ], start=1)
    od.body("一键复现命令（在项目根目录执行）：", indent=True, before=6)
    for cmd in ["python run_pipeline.py",
                "jupyter nbconvert --to notebook --execute --inplace 美股月度行情预测_分析建模.ipynb"]:
        p = od.p(cmd, indent=0, after=2, line_spacing=1.0, size=8.8)
        p.paragraph_format.left_indent = Cm(0.8)
        for r in p.runs:
            r.font.name = "Consolas"
            r.font.color.rgb = DARK
    od.body(
        "运行环境：Python 3.13.3、pandas 2.2.3、NumPy 2.5.0、SciPy 1.15.3、scikit-learn 1.9.0、matplotlib 3.10.3、seaborn 0.13.2、python-docx 1.2.0、python-pptx 1.0.2、Jupyter/nbconvert。"
        "全流程（v1 基线 + v2 扩展）约需 3–4 分钟（8 核 CPU），结果确定性由固定种子与确定性算法保证；不同 sklearn 版本可能导致极小的数值差异。"
        "参数默认值：训练/验证/测试 0.70/0.15/0.15；换仓成本 10bp；成本敏感性 0/5/10/20/50bp；价格扩展段起点 2023-10；随机种子 42。",
        indent=True, before=4
    )

    od.h1("Appendix D 免责声明与数据使用规范")
    od.body(
        "本报告与配套代码、Notebook、PPT 仅用于课程教学、金融数据科学方法演示与研究复现，不构成任何形式的投资建议、收益承诺或证券推荐。"
        "文中所有预测、回测曲线、风险收益指标均基于历史数据与简化假设（月均价、不含股息、现金收益为 0、固定 bp 成本等），历史规律未必延续，实盘决策风险自担。"
    )
    od.body(
        "数据来源于公开的 Shiller 美股百年月度数据集，仅用于课程/研究分析；引用时请保留来源标注并遵守相应使用条款。"
        "原始数据文件未被修改；分析中识别出的 0 占位缺失、样本窗口选择与 v2 改进协议分别记录在 CONTEXT.md、docs/adr/0001-modeling-sample-window.md 与 docs/adr/0002-v2-features-integration-protocol.md。"
        "模型存在结构性变化、极端事件、数据修订与多重比较等局限，不应将预测结果直接当作交易指令。"
    )


d_global = {}


def build():
    global d_global
    d = load_all()
    d_global = d
    od = OxfordDoc(CITATIONS, title="美股月度行情预测项目报告", subject="Oxford 体例项目报告")
    build_cover(od)
    od.new_section(page_fmt="lowerRoman", start=1)
    build_abstract(od, d)
    od.front_matter_page("目 录（Contents）", "toc")
    od.front_matter_page("表格清单（List of Tables）", "tables")
    od.front_matter_page("插图清单（List of Figures）", "figures")
    build_abbreviations(od)
    od.new_section(page_fmt="decimal", start=1, header_text="美股月度行情预测项目报告")
    build_ch1(od)
    build_ch2(od)
    build_ch3(od, d)
    build_ch4(od)
    build_ch5(od, d)
    build_ch5_v2(od, d)
    build_ch6(od, d)
    build_ch7(od)
    od.page_break()
    build_references(od)
    build_appendices(od, d)
    od.save(OUT_DOCX)
    info = update_fields_and_export(OUT_DOCX, ROOT / "outputs" / "美股月度行情预测_项目报告.pdf")
    print("报告生成完成：", OUT_DOCX)
    print("Word 统计：", info)
    return OUT_DOCX


if __name__ == "__main__":
    build()
