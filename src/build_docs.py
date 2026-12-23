"""生成《需求文档》《项目说明》两份 docx，以及 README.md 与 requirements.txt。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx.shared import Cm

from src.config import FIG_DIR, RES_DIR, ROOT
from src.docx_utils import DARK, GRAY, OXFORD_BLUE, OxfordDoc, _run_font, update_fields_and_export

REQ_DOCX = ROOT / "美股月度行情预测_需求文档.docx"
GUIDE_DOCX = ROOT / "美股月度行情预测_项目说明.docx"


def _meta():
    return json.loads((RES_DIR / "run_metadata.json").read_text(encoding="utf-8"))


def _rule(od, after=14):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    p = od.p("", indent=0, after=after)
    pPr = p._p.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single"); bottom.set(qn("w:sz"), "12")
    bottom.set(qn("w:space"), "4"); bottom.set(qn("w:color"), "002147")
    pbdr.append(bottom); pPr.append(pbdr)
    return p


def _cover(od, doc_type, subtitle, meta_rows):
    od.set_first_section_no_number()
    od.p("", indent=0, after=80)
    od.p("PROJECT DOCUMENTATION", align="center", indent=0, size=11, color=OXFORD_BLUE, after=8)
    od.p(doc_type, align="center", indent=0, size=26, bold=True, color=OXFORD_BLUE, after=10)
    od.p("美股月度行情预测项目", align="center", indent=0, size=17, color=DARK, after=6)
    od.p(subtitle, align="center", indent=0, size=11, color=GRAY, after=18)
    _rule(od, after=28)
    for k, v in meta_rows:
        od.p(f"{k}：{v}", align="center", indent=0, size=11.5, after=7)
    od.p("", indent=0, after=30)
    od.p("本文件仅供课程教学与研究使用，不构成任何投资建议。", align="center", indent=0,
         size=9, color=GRAY, after=0)


def _code_block(od, lines, size=9.2):
    for line in lines:
        p = od.p(line, indent=0, after=1, line_spacing=1.05, size=size)
        p.paragraph_format.left_indent = Cm(0.45)
        for r in p.runs:
            r.font.name = "Consolas"


# ===========================================================================
# 需求文档
# ===========================================================================
def build_requirements():
    m = _meta()
    od = OxfordDoc({}, title="美股月度行情预测项目需求文档", subject="项目需求文档")
    _cover(od, "需求文档", "项目背景 · 目标 · 数据说明 · 解决思路 · 落地计划 ｜ v1 基线 + v2 改进",
           [("版本", "v2.0（定稿）"), ("日期", "2026 年 12 月 22 日"),
            ("适用项目", "美股月度行情预测（S&P 500 月度收益与方向）"),
            ("文档状态", "已交付"), ("配套材料", "项目报告、分析建模 Notebook、汇报 PPT、项目说明；v1 快照 versions/v1_2026-12-22_baseline/")])
    od.new_section(page_fmt="decimal", start=1, header_text="美股月度行情预测项目 · 需求文档")

    od.h1("1. 项目概述")
    od.h2("1.1 项目背景")
    od.body(
        "股票指数月度行情受估值、利率、通胀与企业盈利等宏观变量影响。对 S&P 500 等宽基指数进行月度分析与预测，"
        "有助于理解市场周期并服务投研教学；但金融时序噪声强、非平稳，且长周期数据存在缺失、口径与结构变化等问题，对建模提出较高要求。"
        "本项目以 Shiller 美股百年每月行情数据集为对象，在 Python 环境下开展探索分析、特征工程、机器学习预测与滚动回测评估。"
    )
    od.h2("1.2 项目意义")
    od.bullets([
        "**业务价值：**形成可复现的美股月度行情分析与预测方案，辅助投研学习与策略验证，不作为实盘交易依据。",
        "**技术价值：**实践长周期金融时序的数据清洗、特征工程、回归/分类预测、扩展窗口验证与滚动回测评估方法。",
        "**社会价值：**提升金融数据科学教学效果，帮助理解市场波动与估值逻辑，并明确模型局限（非投资建议）。",
    ])
    od.h2("1.3 项目范围")
    od.bullets([
        "**数据：**1871-01 至 2026-08 的美股百年月度行情数据集（10 字段、1868 个月）；主建模样本 1881-01–2023-06（1710 个月），2023-10–2026-07 为价格特征扩展观察段。",
        "**任务：**预测 S&P 500 未来一月的对数价格收益（回归）与涨跌方向（分类），并评估 long-cash 简易择时策略。",
        "**边界：**仅价格收益、不含股息；单市场、单期限；仅使用所给数据集，不引入外部数据；结论仅用于教学与研究。",
    ])

    od.h2("1.4 参考依据")
    od.body(
        "需求依据为《美股月度行情预测项目任务书》与本项目启动阶段确认的口径：（1）主样本 1881-01–2023-06，另做价格扩展段；（2）单月双任务（回归+分类）；"
        "（3）70/15/15 时间切分 + 年度扩展窗口 walk-forward；（4）18 特征 / 4 组 / 3 档消融；（5）线性 + 随机森林 + HistGBDT + 基线；（6）long-cash 策略、10bp 换仓成本；"
        "（7）全套交付物放当前目录，项目报告采用 Oxford 学术报告体例（结构 + 排版 + 脚注引用）。"
        "在 v1 基线之上，v2 依据改进机会评估增加：full3 三模型概率等权集成 + 验证集阈值；price_macro 特征集与 Huber 稳健回归；价格/总收益与现金 0/长利率代理双口径、子区间与块 bootstrap；不稳健的窗口/权重/分档等不纳入主方案（详见 ADR-0002）。"
    )

    od.h1("2. 项目目标与验收标准")
    od.h2("2.1 总体目标")
    od.body(
        "基于 Python 对美股百年月度行情数据进行分析与机器学习建模，完成特征构建与模型训练，预测未来一期指数方向或涨跌幅，"
        "并通过回测与误差指标评估模型表现，形成代码、Notebook、报告与汇报材料齐全的可复现项目。"
    )
    od.h2("2.2 目标分解与交付物")
    od.table(["序号", "任务内容", "主要交付物", "验收标准"], [
        ["1", "数据理解与探索性分析（EDA）", "字段说明表、缺失区间表、分阶段统计、趋势/分布/相关性图表", "识别 0 占位缺失；说明样本窗口；图表不少于 5 张且可复现"],
        ["2", "特征工程与数据集划分", "18 特征字典、3 档特征集、时间切分与 walk-forward 方案", "特征仅使用截至当月信息；无未来信息泄露；切分比例 70/15/15"],
        ["3", "模型训练与验证", "模型池与超参数网格、验证集选参结果、静态/walk-forward 指标表", "3 模型家族 × 3 特征集 × 2 任务 + 基线；仅用训练/验证选参"],
        ["4", "回测评估与结论", "long-cash 回测曲线与风险收益表、成本敏感性、价格扩展段、显著性检验", "含 10bp 成本与 0–50bp 敏感性；给出适用范围与局限"],
        ["5", "报告与答辩材料", "Notebook、项目报告 docx、汇报 PPT、需求文档、项目说明", "文件齐全、可运行、数据一致、版式规范"],
        ["6", "v2 改进与稳健性（迭代）", "full3 集成+阈值、price_macro/Huber、双口径回测、bootstrap、v2 章节与图表", "所有规则只在验证集选择；测试只报告；阈值敏感性与口径修正如实披露"],
    ], col_widths=[1.0, 3.5, 5.6, 5.7], font_size=8.6, header_size=8.8,
        caption="任务分解、交付物与验收标准",
        note="注：对应任务书“四、项目任务分解”与“五、预期输出”；全部任务已完成。")
    od.h2("2.3 关键验收指标")
    od.numbered([
        "**可运行与可复现：**在给定环境执行 `python run_pipeline.py` 或 Notebook 全量运行成功；固定随机种子 42；输出文件与报告数字一致。",
        "**无未来函数：**特征仅回溯；标准化在 Pipeline 内按折拟合；超参数仅用验证集选择；walk-forward 按年截断；测试集不参与选择。",
        "**评估完整：**同时报告回归（RMSE/MAE/R²/IC/DA）与分类（Accuracy/Balanced Accuracy/Precision/Recall/F1/AUC/Brier）指标，并给出基线与统计检验。",
        "**回测透明：**明确信号时点、持仓规则、成本、现金收益与基准；报告 CAGR、年化波动、Sharpe、最大回撤、Calmar、换手与成本敏感性。",
        "**诚实汇报：**明确弱预测力、模型选择不确定性、月均价平滑、股息缺失与成本假设等局限，不将结果包装为投资建议。",
        "**v2 口径：**报告 v1 基线与 v2 challenger 并列；阈值选择协议（静态验证）与验证期 walk-forward 敏感性同时披露；双口径（价格/总收益、现金 0/代理）并列；用 12 月块 bootstrap 给出区间。",
    ])

    od.h1("3. 数据说明")
    od.h2("3.1 数据来源与规模")
    od.body(
        "原始数据文件为 `美股百年每月行情数据集.csv`（Shiller 美股百年月度数据），共 1868 行、10 列，覆盖 1871-01 至 2026-08；"
        "无重复日期、无空单元格。SP500 为月内日均价；Dividend 与 Earnings 为过去 12 个月滚动值；PE10 为价格除以过去十年平均实际盈利；"
        "Long Interest Rate 为长期国债利率；Real Price / Real Dividend / Real Earnings 为经 CPI 调整的实际值。"
    )
    od.h2("3.2 数据质量约束（0 占位缺失）")
    od.body(
        "原始数据中基本面与宏观字段在样本末端集中为 0.00，PE10 在 1871–1880 年全为 0；这些 0 为缺失占位而非真实观测。"
        "项目在内存中将非 SP500 字段的 0.00 一律转为 NaN（不修改原文件）；全部 10 字段同时完整的月份为 1881-01 至 2023-06（1710 个月）。"
        "2023-10 至 2026-08 仅 SP500 可观测，仅用于价格特征扩展观察。"
    )
    od.h2("3.3 目标与切分口径")
    od.bullets([
        "**回归目标：**r(t+1) = ln[P(t+1) / P(t)]，未来一月对数价格收益（不含股息）。",
        "**分类目标：**r(t+1) > 0 记为 1（涨），否则为 0（跌）。",
        "**时间切分：**训练 1881-01–1980-09（1197 月）、验证 1980-10–2002-01（256 月）、测试 2002-02–2023-06（257 月）。",
        "**验证方式：**验证集小网格选参；测试集做静态测试与年度扩展窗口 walk-forward（22 个自然年）。",
    ])

    od.h1("4. 解决思路与技术方案")
    od.h2("4.1 总体流程")
    od.body(
        "采用“探索分析 → 特征工程 → 模型训练 → 回测评估”的四层流水线：数据层（清洗、样本窗口、缺失处理）→ 特征层（v1 18 特征 + v2 price_macro 3 特征）→ "
        "模型层（线性正则化、随机森林、HistGBDT、Huber + 基线，v2 增加 full3 集成，验证集调参）→ 评估层（静态测试、walk-forward、long-cash 回测、双口径、成本敏感性、bootstrap 与价格扩展段）。"
        "所有环节由同一流水线生成结果 CSV 与图表，报告/Notebook/PPT 引用同一结果源，避免口径不一致。"
    )
    od.figure(FIG_DIR / "fig00_workflow.png", "技术路线：数据层、特征层、模型层与评估层（详见项目报告图 6）", width_cm=15.2,
              note="数据来源：Shiller 月度数据集；仅供教学研究。")
    od.h2("4.2 特征工程")
    od.body(
        "构建 4 组共 18 个特征：价格动量与波动 8 个（1/3/6/12 月收益、6/12 月波动、12 月均线偏离、12 月回撤）；估值 4 个（PE10、PE10 扩展 z 分数、盈利收益率、股息率）；"
        "利率通胀 3 个（10 年期长利率、实际利率、CPI 同比）；盈利股息 3 个（名义盈利同比、实际盈利同比、实际股息同比）。"
        "三档嵌套特征集为仅价格（8）、价格+估值（12）、全量（18）。所有特征仅用截至当月信息；波动率与同比按回溯窗口计算；PE10 的 z 分数使用扩展统计量，避免全样本泄露。"
        "v2 新增 price_macro 特征集（11 个）：8 个价格特征 + cpi_rz（CPI 同比 120 月滚动 z）+ long_rate_rz（长利率 120 月滚动 z）+ ret1_x_vol12（1 月收益 × 12 月波动）。"
    )
    od.h2("4.3 模型与评估")
    od.bullets([
        "**模型池：**回归 Ridge / 随机森林 / HistGBDT；分类 Logistic / 随机森林 / HistGBDT；基线为历史均值、零收益（回归）与永远看涨（分类）；v2 增加 HuberRegressor（price/full/price_macro，α×ε 网格）与 full3 集成（全量三模型概率等权）。",
        "**调参：**小网格搜索；回归按验证 RMSE 最小、分类按验证 AUC 最大选参；v2 阈值按静态验证 Balanced Accuracy 选（0.450），并报告验证期 walk-forward 阈值（0.525）与固定 0.5 的敏感性；随机种子 42。",
        "**回测：**long-cash：预测涨满仓 SP500，预测跌空仓；每次换仓 10bp；主口径价格收益/现金 0，另报总收益近似与现金按 LongRate/1200 代理；0/5/10/20/50bp 成本敏感性；2002–2012 / 2013–2023 子区间与 12 月块 bootstrap。",
        "**检验：**McNemar 配对检验、Diebold–Mariano 平方误差检验、Wilson 95% 置信区间；v2 增加块 bootstrap 区间与分档拒绝项检查。",
    ])

    od.h1("5. 落地计划")
    od.body("项目按 4 周排布实施，实际已全部完成；各阶段产出与当前交付物对应如下。")
    od.table(["阶段", "时间", "主要任务", "产出 / 交付物"], [
        ["第 1 周", "需求确认与数据准备", "需求梳理；数据读取与质量诊断；0 占位识别；样本窗口 ADR；EDA", "字段说明、缺失区间、分阶段统计、EDA 图表、ADR-0001"],
        ["第 2 周", "特征工程与模型训练", "18 特征与 3 档消融；70/15/15 切分；模型池与网格调参", "特征字典、切分方案、调参结果、验证集指标"],
        ["第 3 周", "评估与回测", "静态测试；walk-forward；long-cash 回测；成本敏感性；价格扩展段；显著性检验", "指标表、预测 CSV、回测曲线、稳健性结果"],
        ["第 4 周", "文档与答辩", "Notebook 整理与执行；Oxford 报告；PPT；需求/说明文档；一致性校验", "Notebook、项目报告、汇报 PPT、需求文档、项目说明、README"],
        ["第 5 周", "v2 改进与复核", "full3 集成+阈值、price_macro/Huber、双口径与 bootstrap；拒绝项记录；同步更新所有交付物", "v2 代码与结果 CSV、三张新图、报告 v2 章节、PPT v2、Notebook §10、ADR-0002、v1 快照"],
    ], col_widths=[1.5, 2.6, 6.0, 5.7], font_size=8.5, header_size=8.7,
        caption="实施计划与阶段产出",
        note="注：任务书五项任务（数据理解、特征工程、模型训练、回测结论、报告答辩）均已覆盖。")

    od.h1("6. 风险、合规与免责声明")
    od.table(["风险", "可能影响", "应对措施", "合规 / 使用要求"], [
        ["0 占位缺失与 PE10 缺失", "虚假零值导致训练与回测失真", "0→NaN；主样本限 1881-01–2023-06；价格扩展段单独观察", "不改原始文件；在文档中显式披露"],
        ["未来信息泄露", "指标虚高、回测失真", "特征只回溯；Scaler 入 Pipeline；验证集选参；walk-forward 按年截断", "测试集不参与选择；代码可审计"],
        ["过拟合与选择偏差", "验证集/测试集排名不一致", "固定选参标准；同时展示全部模型；报告模型族与不确定性", "避免事后择优；不夸大样本外表现"],
        ["非平稳与结构变化", "跨期泛化弱", "分阶段统计；年度重训；扩展段与成本敏感性", "明确适用范围与局限"],
        ["月均价、无股息、成本简化", "高估/低估收益与风险", "显式披露；10bp 与 0–50bp 敏感性；v2 增报总收益近似与现金代理双口径", "不构成投资建议"],
        ["阈值/验证协议敏感", "同一集成不同验证协议的阈值不同，测试表现差异大", "主口径沿用 v1 静态验证；同时报告 val-WF 阈值与固定 0.5 对照；分层报告集成稳健性与阈值敏感", "不把阈值最优读数当稳定收益"],
        ["测试集复用与多重比较", "v2 在已用过的测试期上比较多个阈值/特征/模型", "明确标注探索性；用块 bootstrap 区间；建议后续用嵌套滚动验证", "不将测试结果外推为未来收益"],
        ["投资建议与数据使用", "误用预测结果为交易指令", "全文标注教学研究用途与免责声明；引用 Shiller 数据来源", "遵守数据使用规范；实盘风险自担"],
    ], col_widths=[3.0, 4.0, 5.4, 3.4], font_size=8.2, header_size=8.4,
        caption="项目风险、应对与合规要求",
        note="注：所有预测与回测仅供学习研究，不构成投资建议；历史规律未必延续。")

    od.h1("7. 交付清单与状态")
    od.table(["交付物", "文件 / 位置", "状态"], [
        ["分析建模 Notebook（v2，55 单元、16 图，已执行）", "美股月度行情预测_分析建模.ipynb", "已完成"],
        ["模块化 Python 代码（v1 + v2）", "src/（含 v2_features.py / v2_modeling.py / v2_pipeline.py / plotting_v2.py）、run_pipeline.py", "已完成"],
        ["项目报告（Oxford 体例，50 页，27 编号表 + 16 图，含 v2 章节）", "美股月度行情预测_项目报告.docx", "已完成"],
        ["项目汇报 PPT（20 页，含讲稿备注，v2）", "美股月度行情预测_项目汇报.pptx", "已完成"],
        ["需求文档", "美股月度行情预测_需求文档.docx", "本文档"],
        ["项目说明（参数/使用/环境/复现）", "美股月度行情预测_项目说明.docx、README.md", "已完成"],
        ["图表与结果", "outputs/figures/（16 图）、outputs/results/（v1 + v2_*.csv + run_metadata_v2.json）", "已完成"],
        ["术语表与架构决策记录", "CONTEXT.md、docs/adr/0001-modeling-sample-window.md、docs/adr/0002-v2-features-integration-protocol.md", "已完成"],
        ["v1 基线快照", "versions/v1_2026-12-22_baseline/（73 文件 + SHA256 + zip）", "已完成"],
        ["依赖清单", "requirements.txt", "已完成"],
    ], col_widths=[6.2, 7.7, 2.0], font_size=8.6, header_size=8.8,
        caption="交付物清单与完成状态",
        note="注：全部文件位于项目工作目录；运行与复现方式见《项目说明》。")

    od.save(REQ_DOCX)
    info = update_fields_and_export(REQ_DOCX, ROOT / "outputs" / "美股月度行情预测_需求文档.pdf")
    print("需求文档完成：", REQ_DOCX, info)


# ===========================================================================
# 项目说明
# ===========================================================================
def build_guide():
    m = _meta()
    od = OxfordDoc({}, title="美股月度行情预测项目说明", subject="参数、使用、环境与复现说明")
    _cover(od, "项目说明", "参数说明 · 使用方式 · 运行环境 · 复现步骤（v2）",
           [("版本", "v2.0"), ("日期", "2026 年 12 月 22 日"),
            ("适用环境", "Windows 11 + Python 3.13.3"), ("复现耗时", "约 3–4 分钟（8 核 CPU）"),
            ("配套材料", "分析建模 Notebook、项目报告、汇报 PPT、需求文档；v1 快照")])
    od.new_section(page_fmt="decimal", start=1, header_text="美股月度行情预测项目 · 项目说明")

    od.h1("1. 项目简介")
    od.body(
        "本项目基于 Shiller 美股百年月度数据集，对 S&P 500 未来一月的对数价格收益（回归）与涨跌方向（分类）进行建模与评估，"
        "并以 long-cash 策略做简易回测。主样本为 1881-01 至 2023-06 的 1710 个月，采用 70/15/15 时间切分、验证集调参、静态测试与年度扩展窗口 walk-forward，"
        "覆盖 3 类模型家族、3 档消融特征集、2 个预测任务与基线模型。v2 在 v1 基线上增加 full3 集成 + 验证集阈值、price_macro 特征集与 Huber 稳健回归、双口径回测与 bootstrap；v1 基线快照保存于 versions/v1_2026-12-22_baseline/。"
    )
    od.body(
        "本说明面向需要运行、复现或二次开发本项目的读者，内容包括目录结构、环境依赖、快速开始、参数说明、代码模块、输出文件与常见问题。"
        "完整方法、结果与讨论见《美股月度行情预测_项目报告.docx》；逐步代码与运行结果见《美股月度行情预测_分析建模.ipynb》。"
    )

    od.h1("2. 目录结构")
    _code_block(od, [
        "数据/",
        "├─ 美股百年每月行情数据集.csv        # 原始数据（只读）",
        "├─ 美股月度行情预测_分析建模.ipynb  # 主 Notebook（v2，55 单元、16 图，已执行）",
        "├─ 美股月度行情预测_项目报告.docx    # Oxford 体例项目报告（v2，50 页）",
        "├─ 美股月度行情预测_项目汇报.pptx    # 汇报 PPT（v2，20 页，含讲稿备注）",
        "├─ 美股月度行情预测_需求文档.docx    # 本需求文档",
        "├─ 美股月度行情预测_项目说明.docx    # 本文件",
        "├─ README.md / requirements.txt",
        "├─ CONTEXT.md                        # 领域术语表",
        "├─ docs/adr/0001-modeling-sample-window.md",
        "├─ docs/adr/0002-v2-features-integration-protocol.md",
        "├─ versions/v1_2026-12-22_baseline/  # v1 只读快照（含 SHA256 清单与 zip）",
        "├─ experiments/                      # 改进机会实验沙盒（报告/矩阵/5 条 track）",
        "├─ run_pipeline.py                   # 一键运行入口（v1 + v2）",
        "├─ src/                              # 模块化源码",
        "│  ├─ config.py  data.py  modeling.py  backtest.py  plotting.py",
        "│  ├─ pipeline.py  docx_utils.py",
        "│  ├─ v2_features.py  v2_modeling.py  v2_pipeline.py  plotting_v2.py",
        "│  └─ build_report.py  build_docs.py  build_ppt.py  build_notebook.py",
        "└─ outputs/",
        "   ├─ figures/                       # 16 张 PNG 图表（v1 13 + v2 3）",
        "   ├─ results/                       # v1 全部结果 + v2_*.csv + run_metadata_v2.json",
        "   └─ *.pdf                          # 报告/需求文档/说明的 PDF 渲染件（用于质检）",
    ])

    od.h1("3. 运行环境与依赖")
    od.body(
        "开发与验证环境：Windows 11、Python 3.13.3、8 核 CPU；核心依赖见 requirements.txt。"
        "建议在独立虚拟环境中安装：python -m pip install -r requirements.txt。"
    )
    od.table(["组件", "版本", "用途"], [
        ["Python", "3.13.3", "运行环境"],
        ["pandas", "2.2.3", "数据处理、时间序列与 CSV 读写"],
        ["numpy", "2.5.0", "数值计算与随机数"],
        ["scipy", "1.15.3", "相关性、统计检验、分布计算"],
        ["scikit-learn", "1.9.0", "Ridge/Logistic/RF/HistGBDT、指标与置换重要性"],
        ["matplotlib", "3.10.3", "图表绘制（中文使用 Microsoft YaHei / SimHei）"],
        ["python-docx", "1.2.0", "Word 报告、需求文档、项目说明生成"],
        ["python-pptx", "1.0.2", "汇报 PPT 生成"],
        ["pillow", "11.2.1", "图像处理（python-docx/pptx 依赖）"],
        ["nbformat / nbclient / nbconvert", "5.10.4 / 0.10.2 / 7.16.6", "Notebook 构建与执行"],
        ["ipykernel", "6.29.5", "Jupyter 内核"],
        ["pywin32（可选）", "已安装", "Windows 下用 Word COM 更新目录/导出 PDF（仅文档构建需要）"],
    ], col_widths=[4.4, 3.0, 8.5], font_size=8.4, header_size=8.6,
        caption="环境与依赖",
        note="注：分析、建模与图表仅依赖前六项；文档重建依赖 python-docx/python-pptx 与 pywin32 + Microsoft Word。")

    od.h1("4. 快速开始")
    od.h2("4.1 一键运行分析流水线")
    _code_block(od, ["cd 数据", "python run_pipeline.py"])
    od.body(
        "运行约 3–4 分钟，将依次完成 v1 基线（数据清洗、特征、调参、静态/WF、回测、扩展段、13 图）与 v2 扩展（full3 集成+阈值、price_macro/Huber、双口径回测、bootstrap、3 图），"
        "并覆盖写入 outputs/results/（含 v2_*.csv 与 run_metadata_v2.json）与 outputs/figures/（16 张）。终端会打印 v1 与 v2 的关键指标。"
    )
    od.h2("4.2 运行 Notebook")
    _code_block(od, ["jupyter nbconvert --to notebook --execute --inplace 美股月度行情预测_分析建模.ipynb"])
    od.body(
        "Notebook 内嵌完整模块源码与分节中文说明，可直接在 Jupyter Lab / VS Code 中打开并逐步运行；"
        "首次执行约 3–4 分钟，输出与 run_pipeline.py 完全一致。若只需浏览结果，直接打开已执行的 .ipynb（共 55 单元、16 图）即可。"
    )
    od.h2("4.3 重建报告与文档（可选）")
    _code_block(od, [
        "python -m src.build_report          # 重新生成项目报告 docx + PDF（需 Word）",
        "python -m src.build_docs            # 重新生成需求文档与项目说明",
        "python -m src.build_ppt             # 重新生成汇报 PPT",
    ])

    od.h1("5. 参数说明")
    od.body("所有全局参数集中在 src/config.py，报告、Notebook 与文档共享同一口径；修改后需重跑流水线与文档构建。")
    od.table(["参数", "默认值", "说明"], [
        ["SEED", "42", "所有随机过程的种子（RF、HistGBDT、置换重要性等）"],
        ["RAW_CSV", "美股百年每月行情数据集.csv", "原始数据路径，只读"],
        ["SAMPLE_START / SAMPLE_END", "1881-01-01 / 2023-06-01", "主样本起止（PE10 可用起点至股息/盈利止点）"],
        ["TRAIN_FRAC / VAL_FRAC", "0.70 / 0.15", "按行数时间切分；剩余 0.15 为测试集"],
        ["PRICE_EXT_START / END", "2023-10-01 / 2026-08-01", "价格扩展段数据区间（可评估 34 个目标月）"],
        ["SWITCH_COST", "0.001", "单边换仓成本 10bp"],
        ["COST_GRID", "[0, 0.0005, 0.001, 0.002, 0.005]", "成本敏感性：0/5/10/20/50bp"],
        ["FEATURE_SETS", "price 8 / price_val 12 / full 18", "v1 三档嵌套消融特征集"],
        ["V2_FEATURE_SETS", "price_macro 11（price + 3 新特征）", "cpi_rz、long_rate_rz、ret1_x_vol12；120 月滚动 z，预热期填 0"],
        ["模型池/网格", "见 modeling.py 与 v2_modeling.py", "v1：Ridge/Logistic/RF/HistGBDT；v2：Huber（α 0.1–30000 × ε 1.35/1.5）与 full3 集成；测试集不参与"],
        ["选参标准", "回归 RMSE 最小；分类 AUC 最大", "基于验证集；v2 阈值按静态验证 BalancedAcc（0.450），同时报告 val-WF（0.525）与 0.5 对照"],
        ["回测规则", "long-cash；现金收益 0", "预测涨满仓 SP500，预测跌空仓；v2 另报总收益近似与现金 LongRate/1200 代理；块 bootstrap 12 月×2000 次"],
        ["图表配色", "dataviz 验证调色板", "浅色底、细线、无双轴；中文 Microsoft YaHei"],
    ], col_widths=[4.0, 4.6, 7.3], font_size=8.3, header_size=8.5,
        caption="全局参数与默认值",
        note="注：修改切分比例或样本窗口会改变全部结果，请同步更新报告、Notebook 与文档。")

    od.h1("6. 数据与特征口径")
    od.h2("6.1 数据清洗与样本")
    od.bullets([
        "原始 CSV：1868 行 × 10 列（含 Date），1871-01 至 2026-08；无重复日期、无空单元格。",
        "清洗：非 SP500 字段的 0.00 一律转为 NaN（缺失占位），不修改原始文件；共 412 个占位缺失单元格。",
        "主样本：1881-01 至 2023-06，1710 个月，10 字段与 18 特征完整；目标为 t → t+1。",
        "价格扩展段：2023-10 至 2026-07，34 个可评估月，仅用 8 个价格特征；不参与主样本训练。",
        "目标：target_log = ln(P(t+1)/P(t))；target_dir = 1(target_log > 0)；target_simple 用于回测。",
    ])
    od.h2("6.2 特征与模型")
    od.body(
        "18 个特征分 4 组：价格动量与波动（ret_1m、ret_3m、ret_6m、ret_12m、vol_6m、vol_12m、ma_gap_12m、drawdown_12m）；"
        "估值（pe10、pe10_z、earnings_yield、dividend_yield）；利率通胀（long_rate、real_rate、cpi_yoy）；盈利股息（earnings_yoy、real_earnings_yoy、real_dividend_yoy）。"
        "完整定义见 outputs/results/feature_dictionary.csv 与报告表 4。模型池为 Ridge/Logistic、随机森林（300 棵树）、HistGBDT 及基线；"
        "v2 增加 price_macro 的 3 个特征、Huber 稳健回归与 full3 概率等权集成；v2 参数与结果见 outputs/results/v2_tuning_results.csv、v2_best_params.csv、v2_regression_metrics.csv、v2_backtest_*.csv。"
    )

    od.h1("7. 代码模块")
    od.table(["文件", "职责", "关键函数 / 类"], [
        ["src/config.py", "路径、种子、切分、成本、特征定义与配色", "常量"],
        ["src/data.py", "读取、清洗、特征工程、切分、描述统计、相关性", "load_raw, clean_raw, build_features, get_main_sample, split_sample, era_stats"],
        ["src/modeling.py", "模型池、调参、静态/walk-forward、指标、检验、重要性", "model_specs, tune_on_validation, run_static, run_walk_forward, clf_metrics, reg_metrics"],
        ["src/backtest.py", "long-cash 策略与风险收益指标、成本敏感性、滚动命中率", "build_strategy, strategy_summary, cost_sensitivity, rolling_hit_rate"],
        ["src/plotting.py / plotting_v2.py", "16 张图表（v1 13 + v2 3；统一配色与版式）", "plot_workflow, plot_history, plot_model_comparison, plot_v2_threshold, plot_v2_backtest, plot_v2_regression …"],
        ["src/pipeline.py", "v1 端到端流水线与结果落盘", "prepare_data, run_modeling, run_backtests, run_extension, make_figures, run_all"],
        ["src/v2_features.py / v2_modeling.py / v2_pipeline.py", "v2 特征（price_macro、MA(1)）、Huber/集成/阈值、双口径回测与 bootstrap", "build_v2_features, ma1_walkforward_forecast, tune_v2_regression, build_full3_ensemble, run_v2_backtest, run_v2"],
        ["src/docx_utils.py", "Oxford 版式 Word 工具层（脚注/TOC/SEQ/页码/三线表）", "OxfordDoc, update_fields_and_export, pdf_to_pngs"],
        ["src/build_report.py / build_docs.py / build_ppt.py / build_notebook.py", "报告、说明、PPT 与 Notebook 的构建脚本", "build / run_all"],
        ["run_pipeline.py", "一键运行入口（v1 + v2）", "调用 src.pipeline.run_all 与 src.v2_pipeline.run_v2"],
    ], col_widths=[4.6, 5.6, 5.7], font_size=8.0, header_size=8.2,
        caption="代码模块与职责",
        note="注：所有模块均可被 Notebook 直接复用；随机种子统一为 42。")

    od.h1("8. 输出文件说明")
    od.h2("8.1 图表（outputs/figures/）")
    fig_rows = [
        ["fig00_workflow.png", "技术路线：数据层 → 特征层 → 模型层 → 评估层"],
        ["fig01_data_coverage.png", "数据覆盖与缺失区间（全区间 + 2022 年以来放大）"],
        ["fig02_price_pe10_history.png", "SP500（对数）与 PE10 长期走势"],
        ["fig03_return_distribution.png", "月度对数收益时间序列与分布"],
        ["fig04_macro_trends.png", "CPI 同比、长/实际利率、股息率与盈利收益率"],
        ["fig05_feature_target_corr.png", "18 特征与下期收益的 Pearson/Spearman 相关"],
        ["fig06_split_walkforward.png", "70/15/15 切分与扩展窗口示意"],
        ["fig07_model_comparison.png", "walk-forward 分类/回归核心指标对比"],
        ["fig08_backtest_equity.png", "long-cash 策略净值与回撤"],
        ["fig09_rolling_hit_rate.png", "滚动 12 个月方向命中率 vs 永远看涨"],
        ["fig10_classifier_diagnostics.png", "混淆矩阵与预测上涨概率分布"],
        ["fig11_feature_importance.png", "逻辑回归系数与随机森林置换重要性"],
        ["fig12_price_extension.png", "价格扩展段 SP500、信号与净值"],
        ["fig13_v2_threshold_selection.png", "v2 阈值选择：验证集 Accuracy/BalancedAcc（静态 vs val-WF）"],
        ["fig14_v2_backtest.png", "v1 基线与 v2 主策略净值与回撤对比"],
        ["fig15_v2_regression_candidates.png", "v2 回归候选 val/WF 的 R²、IC、RMSE 对比"],
    ]
    od.table(["文件", "内容"], fig_rows, col_widths=[5.6, 10.2], font_size=8.3, header_size=8.5,
             caption="图表文件清单（共 16 张）", note="注：全部为 200 dpi PNG，可直接用于报告与 PPT。")
    od.h2("8.2 结果文件（outputs/results/）")
    od.table(["文件 / 组", "内容"], [
        ["data_dictionary.csv / missing_ranges.csv / descriptive_stats_raw.csv", "原始字段说明、连续缺失区间、描述统计"],
        ["era_stats.csv / feature_target_corr.csv / feature_dictionary.csv / vif.csv", "分阶段统计、特征相关性、18 特征定义、方差膨胀因子"],
        ["split_summary.csv", "训练/验证/测试集起止与月数"],
        ["tuning_results.csv / best_params.csv / metrics_validation.csv", "135 组调参候选、18 组最优、验证集指标（含基线）"],
        ["predictions_static.csv / predictions_walkforward.csv", "全部模型与基线的逐月预测（静态与 walk-forward）"],
        ["metrics_static_*.csv / metrics_wf_*.csv", "静态测试与 walk-forward 的分类/回归汇总指标"],
        ["backtest_summary.csv / backtest_all_*.csv / backtest_selected_*.csv", "选定策略与全部配置的回测指标及逐月序列"],
        ["cost_sensitivity.csv / rolling_hit_rate.csv / significance_tests.csv", "成本敏感性、滚动命中率、McNemar 与 DM 检验"],
        ["linear_coefficients.csv / permutation_importance_*.csv", "线性系数、随机森林与 HistGBDT 置换重要性"],
        ["extension_*.csv / run_metadata.json", "价格扩展段指标与预测、v1 运行元数据与核心结果"],
        ["v2_tuning_results.csv / v2_best_params.csv / v2_regression_metrics.csv", "v2 回归候选调参、最优参数与 val/WF 指标（含 v1 基线与 MA(1) 基准）"],
        ["v2_ensemble_threshold_validation.csv / v2_ensemble_threshold_test.csv", "full3 阈值验证曲线与测试期敏感性"],
        ["v2_backtest_summary.csv / v2_backtest_conventions.csv / v2_cost_sensitivity.csv", "v2 回测主表、双口径、成本敏感性"],
        ["v2_subperiods.csv / v2_bootstrap.csv / v2_tier_check.csv", "子区间、12 月块 bootstrap、分档拒绝项检查"],
        ["v2_regression_predictions_*.csv / v2_price_macro_coefficients.csv / run_metadata_v2.json", "v2 预测、price_macro 系数、v2 元数据"],
    ], col_widths=[7.6, 8.2], font_size=8.2, header_size=8.4,
        caption="结果文件清单（CSV 均为 UTF-8-SIG，可直接用 Excel 打开）",
        note="注：所有文档与图表均从这些文件读取数字，确保口径一致。")

    od.h1("9. 复现步骤与校验基线")
    od.numbered([
        "安装依赖：python -m pip install -r requirements.txt（建议虚拟环境）。",
        "确认数据：确保 `美股百年每月行情数据集.csv` 位于项目根目录且未被修改。",
        "运行流水线：python run_pipeline.py；预期 3–4 分钟完成，生成 16 张图与 v1+v2 全部 CSV。",
        "运行 Notebook（可选）：jupyter nbconvert --to notebook --execute --inplace 美股月度行情预测_分析建模.ipynb。",
        "对照校验基线：检查 outputs/results/run_metadata.json、run_metadata_v2.json 与下表一致；查看报告/PPT 数字是否一致。",
        "重建文档（可选）：python -m src.build_report / build_docs / build_ppt（需 Word 与 pywin32）。",
    ])
    od.table(["校验项", "预期值"], [
        ["主样本 / 切分", "1710 月；训练 1197（1881-01–1980-09）、验证 256（1980-10–2002-01）、测试 257（2002-02–2023-06）"],
        ["验证集最优配置", "回归：仅价格·HistGBDT（RMSE=0.0330）；分类：全量·逻辑回归（AUC=0.610）"],
        ["walk-forward 选中分类模型", "Accuracy=63.0%、AUC=0.587、Balanced Accuracy=0.546、预测上涨比例=79.0%"],
        ["walk-forward 基线", "永远看涨 Accuracy=65.4%、AUC=0.508；零收益 RMSE=0.0386"],
        ["回测（10bp）", "CAGR=7.6%、年化波动=10.1%、Sharpe=0.779、最大回撤=-20.1%、换仓 71 次"],
        ["买入持有（同区间）", "CAGR=6.8%、年化波动=12.9%、Sharpe=0.579、最大回撤=-50.8%"],
        ["价格扩展段（n=34）", "Accuracy=79.4%、AUC=0.683；策略累计收益 89.0% vs 买入持有 80.6%"],
        ["显著性检验", "McNemar p=0.497；DM vs 零收益 p=0.631；DM vs 历史均值 p=0.478"],
        ["v2 主策略（full3@0.450）", "Accuracy=66.9%、Sharpe=0.856、MDD=-19.2%、CAGR=8.9%、换仓 33；固定 0.5 下限 Sharpe=0.807；val-WF 阈值 0.525 → Sharpe=0.767"],
        ["v2 回归主候选（price_macro·Ridge）", "WF R²=0.0485、IC_P=0.232、IC_S=0.186、RMSE=0.0373、DA=62.3%；全量 Huber R²=0.0462、IC_S=0.181"],
        ["v2 双口径（10bp）", "价格/现金0：8.9%/0.856/−19.2%；总收益+现金代理：11.1%/1.051/−18.9%；bootstrap ΔSharpe vs v1 +0.062 [−0.090, 0.201]"],
        ["产物数量", "图表 16 张；结果 CSV 约 45 个 + 2 个 JSON；报告 50 页、27 个编号表格、16 条脚注；PPT 20 页；Notebook 55 单元"],
    ], col_widths=[4.4, 11.4], font_size=8.2, header_size=8.4,
        caption="复现校验基线（与当前输出一致）",
        note="注：不同 sklearn 版本可能造成极小数值差异；随机种子与确定性算法保证同环境结果一致。")

    od.h1("10. 常见问题（FAQ）")
    od.bullets([
        "**CSV 用 Excel 打开中文乱码？** 所有结果 CSV 使用 UTF-8-SIG 编码；Excel 可直接识别。若仍乱码，请用“数据→从文本/CSV”并选择 UTF-8。",
        "**图表中文显示方框？** 需安装 Microsoft YaHei 或 SimHei；plotting.py 已按顺序回退。Linux 可改用 Noto Sans CJK 并在 rcParams 中添加。",
        "**运行太慢？** 主要耗时在随机森林与 HistGBDT 的年度 walk-forward（约 75 秒）。可减少 n_estimators 或网格，但会改变结果。",
        "**报告目录/图表清单显示为域代码或需更新？** 报告已用 Word 更新并保存；若在 WPS/其他软件中显示异常，全选后按 F9 更新域。",
        "**没有 Microsoft Word 能否重建报告？** 可生成 docx，但 TOC 更新与 PDF 导出需 Word + pywin32；否则请在 Word 中手动更新域。",
        "**为什么分类准确率低于“永远看涨”？** 测试期上涨月占比 65.4%，上涨基线极强；模型的 AUC 与风险控制价值不能由准确率单独衡量（详见报告 6.2 节）。",
        "**为什么 1 月收益系数这么大？** SP500 为月内日均价，月度收益存在机械自相关（全样本 0.274）；这是数据口径带来的局限，已在报告与图表中披露。",
        "**v2 的阈值 0.450 是固定的吗？** 不是。它由静态验证 BalancedAcc 选出；验证期 walk-forward 会选 0.525（测试 Sharpe 0.767），固定 0.5 则为 0.807。因此报告同时给出三者，强调集成稳健、阈值敏感；v2 后续应使用嵌套滚动阈值。",
        "**v2 的指标为什么仍不算“显著跑赢”？** 测试期 2002–2023 已被 v1 使用过一次，v2 在其上比较多个阈值/特征/模型；块 bootstrap 的 Sharpe 差 CI 含 0，且 2013–2023 相对买入持有仅持平。",
    ])

    od.h1("11. 免责声明")
    od.body(
        "本项目的代码、数据、图表、预测与回测仅用于课程教学、金融数据科学方法演示与研究复现，不构成任何投资建议、收益承诺或证券推荐。"
        "所有结果基于历史数据与简化假设（SP500 月均价、不含股息、现金收益为 0、固定 bp 换仓成本等），历史规律未必延续，实盘决策风险自担。"
        "数据来源于公开的 Shiller 美股百年月度数据集，引用时请保留来源标注并遵守相应使用条款。"
    )

    od.save(GUIDE_DOCX)
    info = update_fields_and_export(GUIDE_DOCX, ROOT / "outputs" / "美股月度行情预测_项目说明.pdf")
    print("项目说明完成：", GUIDE_DOCX, info)


# ===========================================================================
# README 与 requirements
# ===========================================================================
def build_readme():
    m = _meta()
    text = f"""# 美股月度行情预测项目（v2）

基于 Shiller 美股百年月度数据集（1871-01 至 2026-08，10 字段、1868 个月），对 S&P 500 未来一月的对数价格收益（回归）与涨跌方向（分类）进行建模与滚动回测。**v1 基线**（1881-01 至 2023-06 主样本、18 特征、3 类模型家族、年度扩展窗口 + long-cash 回测）保存在 `versions/v1_2026-12-22_baseline/`；**v2** 在不改样本、不改时间切分、不覆盖 v1 结果的前提下，加入 full3 概率等权集成 + 验证集阈值、price_macro 特征集 + Huber 稳健回归、双口径回测与块 bootstrap。仅供课程教学与研究，不构成投资建议。

## 核心口径

- **主样本**：1881-01 至 2023-06，共 1710 个月（PE10 需十年盈利历史；2023-07 后股息/盈利、2023-10 后宏观字段为 0 占位）。
- **目标**：`r(t+1) = ln[P(t+1)/P(t)]`（不含股息）；方向标签 `r(t+1) > 0` 为 1。
- **特征**：v1 为 4 组 18 个（价格动量/波动 8、估值 4、利率通胀 3、盈利股息 3），三档消融集 8 / 12 / 18；v2 增加 `price_macro`（11 个 = 8 价格 + `cpi_rz` + `long_rate_rz` + `ret1_x_vol12`）。
- **切分**：70/15/15 时间切分（训练 1881-01–1980-09，验证 1980-10–2002-01，测试 2002-02–2023-06）+ 年度扩展窗口 walk-forward（22 次重训）；v2 沿用同一划分。
- **模型**：回归 Ridge / 随机森林 / HistGBDT；分类 Logistic / 随机森林 / HistGBDT；基线为历史均值、零收益、永远看涨；v2 增加 HuberRegressor（price / full / price_macro）与 full3 集成（全量三模型概率等权）。验证集调参，随机种子 42。
- **回测**：long-cash（预测涨满仓 SP500，预测跌空仓），10bp 换仓成本，0–50bp 敏感性；v2 另报总收益近似与现金按 LongRate/1200 代理双口径、2002–2012 / 2013–2023 子区间与 12 月块 bootstrap；另做 2023-10–2026-07 价格扩展段观察。

## 关键结果（walk-forward 测试集，257 个月，10bp）

| 指标 | v1 基线 | v2 改进 |
|---|---|---|
| 验证集最优配置 | 回归仅价格·HistGBDT；分类全量·逻辑回归（AUC 0.610） | 回归 price_macro·Ridge（验证 RMSE 最小）；分类 full3 + 静态验证阈值 0.450 |
| 分类模型 | Accuracy 63.0%、AUC 0.587、BAcc 0.546 | full3@0.450：Accuracy 66.9%、AUC 0.581、BAcc 0.552；固定 0.5 下限 Sharpe 0.807；val-WF 阈值 0.525 → Sharpe 0.767 |
| 永远看涨基线 | Accuracy 65.4%、AUC 0.508 | 同左 |
| 回归测试 | Spearman IC 0.11–0.16；R² 最高 0.027（验证选中配置 -0.054） | price_macro·Ridge WF R² 0.049、IC_S 0.186；full Huber R² 0.046、IC_S 0.181；price_macro Huber R² 0.056、IC_S 0.192；MA(1) 基准 R² 0.036 |
| long-cash 策略（价格/现金0） | CAGR 7.6%、Sharpe 0.779、MDD −20.1% | full3@0.450：CAGR 8.9%、Sharpe 0.856、MDD −19.2%、换仓 33 次 |
| 买入持有（同区间） | CAGR 6.8%、Sharpe 0.579、MDD −50.8% | 同左；v2 总收益+现金代理口径：Sharpe 1.051、CAGR 11.1%（v1 同口径 1.002、10.0%，属会计口径修正） |
| 价格扩展段（n=34） | Accuracy 79.4%、AUC 0.683；策略 89.0% vs 买入持有 80.6% | 同左 |

**一句话结论**：v2 以 full3 集成 + 验证集阈值把 Accuracy 提到 66.9%、Sharpe 0.856、最大回撤 −19.2%，回归 WF R² 提升到 0.046–0.056；但 AUC 未提升、阈值依赖验证协议（val-WF 0.525 → Sharpe 0.767）、bootstrap 的 Sharpe 差 CI 含 0、测试期已被 v1 使用过，因此结论是“更完整的分析框架与温和改进”，不是可交易策略。详见 `experiments/改进机会评估报告.md` 与项目报告 §5.8、§6.6。

## 快速开始

```bash
cd 数据
python -m pip install -r requirements.txt
python run_pipeline.py                       # 约 3–4 分钟，生成 v1 + v2 全部结果与 16 张图
jupyter nbconvert --to notebook --execute --inplace 美股月度行情预测_分析建模.ipynb
```

环境：Python 3.13.3、pandas 2.2.3、NumPy 2.5.0、SciPy 1.15.3、scikit-learn 1.9.0、matplotlib 3.10.3、python-docx 1.2.0、python-pptx 1.0.2。

## 目录

```
数据/
├─ 美股百年每月行情数据集.csv          # 原始数据（只读）
├─ 美股月度行情预测_分析建模.ipynb      # 已执行 Notebook（v2：55 单元、16 图）
├─ 美股月度行情预测_项目报告.docx        # Oxford 体例报告（v2：50 页、16 图、27 编号表、16 脚注）
├─ 美股月度行情预测_项目汇报.pptx        # 汇报 PPT（v2：20 页，含讲稿备注）
├─ 美股月度行情预测_需求文档.docx        # 需求文档（v2）
├─ 美股月度行情预测_项目说明.docx        # 参数 / 使用 / 环境 / 复现（v2）
├─ README.md / requirements.txt / CONTEXT.md
├─ docs/adr/0001-modeling-sample-window.md
├─ docs/adr/0002-v2-features-integration-protocol.md
├─ versions/v1_2026-12-22_baseline/    # v1 只读快照（73 文件 + SHA256 + zip）
├─ experiments/                        # 改进机会评估、实验矩阵与 5 条 track 沙盒
├─ run_pipeline.py                     # 一键运行（v1 + v2）
├─ src/                                # config, data, modeling, backtest, plotting, pipeline, v2_* …
└─ outputs/
   ├─ figures/                         # 16 张图（v1 13 + v2 3）
   ├─ results/                         # v1 结果 + v2_*.csv + run_metadata.json / run_metadata_v2.json
   └─ *.pdf                            # 报告/文档/PPT 的 PDF 渲染件（质检用）
```

## 文档

- **项目报告**：Oxford 学术报告体例——封面、摘要、目录、表格/插图清单、术语缩写、7 章正文（含 §5.8 v2 改进与 §6.6 启示）、References（脚注引用 + 字母序）、附录 A–D；真实 Word 脚注、SEQ 图表编号、TOC 域、罗马/阿拉伯分节页码、三线表。
- **分析建模 Notebook**：自包含全部模块源码，按“数据 → EDA → 特征 → 切分 → 验证 → 静态/ walk-forward → 回测 → 扩展段 → v2 改进 → 结论”分节（55 单元、16 图）。
- **汇报 PPT**：封面、目录、背景、目标、现状、技术方案、v1 结果、v2 三页改进、扩展段、难点应对、结论与 Q&A；共 20 页，每页含讲稿备注。
- **需求文档 / 项目说明**：目标、数据、解决思路、落地计划、验收与风险；参数、环境、使用、输出与复现校验基线（v1 + v2）。
- **改进机会评估**：`experiments/改进机会评估报告.md` 与 `improvement_matrix.csv` 记录 v2 入选/拒绝项与证据。

## 免责声明

所有预测、回测与图表仅用于课程教学、金融数据科学方法演示与研究复现，不构成任何投资建议、收益承诺或证券推荐。所有结果基于历史数据与简化假设（SP500 月均价、不含股息、现金收益为 0 或 10 年期利率代理、固定 bp 成本等），历史规律未必延续，实盘决策风险自担。数据来源于公开的 Shiller 美股百年月度数据集，引用请保留来源标注。
"""
    (ROOT / "README.md").write_text(text, encoding="utf-8")
    print("README 完成")


def build_requirements_txt():
    text = """# 核心分析与建模
pandas==2.2.3
numpy==2.5.0
scipy==1.15.3
scikit-learn==1.9.0
matplotlib==3.10.3

# Notebook 构建与执行
nbformat==5.10.4
nbclient==0.10.2
nbconvert==7.16.6
ipykernel==6.29.5

# 文档与汇报材料生成（可选）
python-docx==1.2.0
python-pptx==1.0.2
pillow==11.2.1

# 可选：Windows + Microsoft Word 下更新目录/导出 PDF
# pywin32

# 说明：v2 未新增第三方依赖（HuberRegressor 来自 scikit-learn）；v2 模块见 src/v2_*.py。
"""
    (ROOT / "requirements.txt").write_text(text, encoding="utf-8")
    print("requirements.txt 完成")


if __name__ == "__main__":
    build_requirements()
    build_guide()
    build_readme()
    build_requirements_txt()
