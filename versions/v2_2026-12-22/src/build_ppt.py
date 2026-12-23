"""生成《美股月度行情预测_项目汇报.pptx》（17 页，16:9，含讲稿备注）。"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

from src.config import FIG_DIR, RES_DIR, ROOT

OUT_PPTX = ROOT / "美股月度行情预测_项目汇报.pptx"

# ---- 颜色 ----
NAVY = RGBColor(0x00, 0x21, 0x47)
NAVY2 = RGBColor(0x0A, 0x2E, 0x5C)
BLUE = RGBColor(0x25, 0x7D, 0xE0)
ORANGE = RGBColor(0xF4, 0x72, 0x30)
AQUA = RGBColor(0x00, 0x9E, 0x7E)
RED = RGBColor(0xEC, 0x46, 0x47)
INK = RGBColor(0x19, 0x19, 0x19)
GRAY = RGBColor(0x5F, 0x6B, 0x7A)
LIGHT = RGBColor(0xF4, 0xF7, 0xFB)
LIGHT2 = RGBColor(0xEA, 0xF3, 0xFE)
BORDER = RGBColor(0xDC, 0xE4, 0xEE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PALE_BLUE = RGBColor(0xB8, 0xC8, 0xE0)

FONT = "Microsoft YaHei"
TOTAL = 20


# ---------------------------------------------------------------------------
# 基础绘制
# ---------------------------------------------------------------------------
def new_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    return prs


def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])


def bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def rect(slide, x, y, w, h, fill, line=None, radius=None, line_w=0.9):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius is not None else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius is not None:
        shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_w)
    shp.shadow.inherit = False
    return shp


def line(slide, x1, y1, x2, y2, color=BORDER, width=0.9):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb = color
    ln.line.width = Pt(width)
    return ln


def _apply_run(run, size=12, bold=False, color=INK, font=FONT, italic=False):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color


def _add_rich(par, text, size, color, bold, font=FONT):
    import re
    parts = re.split(r"(\*\*.*?\*\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = par.add_run()
            r.text = part[2:-2]
            _apply_run(r, size, True, color, font)
        else:
            r = par.add_run()
            r.text = part
            _apply_run(r, size, bold, color, font)


def text(slide, x, y, w, h, content, size=12, bold=False, color=INK, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, line_spacing=1.18, space_after=1.5, font=FONT, margins=0.02):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(margins)
    tf.margin_top = tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = anchor
    items = content if isinstance(content, list) else [content]
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        p.space_before = Pt(0)
        if isinstance(item, dict):
            _add_rich(p, item.get("text", ""), item.get("size", size), item.get("color", color),
                      item.get("bold", bold), font)
        else:
            _add_rich(p, item, size, color, bold, font)
    return box


def rich_text(slide, x, y, w, h, lines, size=12, color=INK, bullet_color=BLUE,
              line_spacing=1.2, space_after=5, bold=False, anchor=MSO_ANCHOR.TOP):
    """lines: list of str / dict(text, bold, color, size, bullet=True)。"""
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = anchor
    for i, item in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        p.space_before = Pt(0)
        if isinstance(item, dict):
            sz = item.get("size", size)
            col = item.get("color", color)
            bd = item.get("bold", bold)
            bullet = item.get("bullet", False)
            txt = item.get("text", "")
        else:
            sz, col, bd, bullet, txt = size, color, bold, False, item
        if bullet:
            r = p.add_run(); r.text = "•  "
            _apply_run(r, sz, True, bullet_color)
        _add_rich(p, txt, sz, col, bd)
    return box


def pill(slide, x, y, w, h, label, fill=BLUE, color=WHITE, size=10.5, bold=True):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.5
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.01)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = label
    _apply_run(r, size, bold, color)
    return shp


def card(slide, x, y, w, h, fill=WHITE, line_color=BORDER, accent=None, radius=0.07):
    shp = rect(slide, x, y, w, h, fill, line_color, radius=radius, line_w=0.9)
    if accent is not None:
        rect(slide, x, y + 0.12, 0.065, h - 0.24, accent)
    return shp


def stat_card(slide, x, y, w, h, value, label, accent=BLUE, value_size=22, label_size=9.5,
              fill=WHITE, sub=None):
    card(slide, x, y, w, h, fill=fill, accent=accent)
    text(slide, x + 0.18, y + 0.1, w - 0.3, 0.5, value, size=value_size, bold=True, color=NAVY)
    text(slide, x + 0.18, y + 0.58, w - 0.3, 0.35, label, size=label_size, color=GRAY)
    if sub:
        text(slide, x + 0.18, y + 0.88, w - 0.3, h - 0.95, sub, size=8.5, color=INK)


def header(slide, kicker, title, takeaway=None, title_size=24):
    text(slide, 0.58, 0.3, 12.2, 0.25, kicker, size=10.5, bold=True, color=BLUE)
    text(slide, 0.58, 0.54, 12.25, 0.58, title, size=title_size, bold=True, color=NAVY)
    if takeaway:
        text(slide, 0.58, 1.12, 12.25, 0.34, takeaway, size=12, color=GRAY)
    line(slide, 0.58, 1.52, 12.76, 1.52, color=BORDER, width=0.9)


def footer(slide, idx):
    line(slide, 0.58, 7.08, 12.76, 7.08, color=BORDER, width=0.75)
    text(slide, 0.58, 7.14, 10.2, 0.22, "美股月度行情预测 · 项目汇报　|　仅供教学研究，不构成投资建议",
         size=8, color=GRAY)
    text(slide, 11.6, 7.14, 1.16, 0.22, f"{idx:02d} / {TOTAL:02d}", size=8, color=GRAY, align=PP_ALIGN.RIGHT)


def notes(slide, content):
    slide.notes_slide.notes_text_frame.text = content


def picture(slide, path, x, y, w, h, frame=True):
    """按比例放入 (x,y,w,h) 框内并居中；h 可传 None 表示按宽度自适应。"""
    path = Path(path)
    iw, ih = Image.open(path).size
    aspect = iw / ih
    if h is None:
        h = w / aspect
    if w / h > aspect:
        hh = h
        ww = h * aspect
    else:
        ww = w
        hh = w / aspect
    px = x + (w - ww) / 2
    py = y + (h - hh) / 2
    if frame:
        card(slide, x - 0.04, y - 0.04, w + 0.08, h + 0.08, fill=WHITE, line_color=BORDER, radius=0.04)
    slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(ww), Inches(hh))
    return px, py, ww, hh


def add_table(slide, headers, rows, x, y, w, col_widths, row_h=0.34, header_h=0.38,
              font_size=9.6, header_size=9.8, aligns=None, bold_rows=None, highlight_rows=None,
              header_fill=NAVY):
    nrows = len(rows) + 1
    ncols = len(headers)
    shape = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(header_h + row_h * len(rows)))
    table = shape.table
    # 去掉默认表格样式与底纹
    tbl = table._tbl
    tblPr = tbl.tblPr
    for el in tblPr.findall(qn("a:tableStyleId")):
        tblPr.remove(el)
    style = tblPr.makeelement(qn("a:tableStyleId"), {})
    style.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    tblPr.append(style)
    table.first_row = True
    table.horz_banding = False
    for i, cw in enumerate(col_widths):
        table.columns[i].width = Inches(cw)
    table.rows[0].height = Inches(header_h)
    for r in range(1, nrows):
        table.rows[r].height = Inches(row_h)
    bold_rows = set(bold_rows or [])
    highlight_rows = set(highlight_rows or [])
    for ci, htxt in enumerate(headers):
        cell = table.cell(0, ci)
        cell.fill.solid(); cell.fill.fore_color.rgb = header_fill
        cell.margin_left = cell.margin_right = Inches(0.07)
        cell.margin_top = cell.margin_bottom = Inches(0.02)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = str(htxt)
        _apply_run(r, header_size, True, WHITE)
    for ri, row in enumerate(rows, start=1):
        fill = LIGHT if ri % 2 == 0 else WHITE
        if ri - 1 in highlight_rows:
            fill = LIGHT2
        for ci, val in enumerate(row):
            cell = table.cell(ri, ci)
            cell.fill.solid(); cell.fill.fore_color.rgb = fill
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.015)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]
            if aligns:
                p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[aligns[ci]]
            else:
                p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            _apply_run(r, font_size, (ri - 1 in bold_rows), NAVY if (ri - 1 in highlight_rows) else INK)
    return table


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def load_data():
    def L(name):
        return pd.read_csv(RES_DIR / name)
    meta = json.loads((RES_DIR / "run_metadata.json").read_text(encoding="utf-8"))
    return {
        "meta": meta,
        "era": L("era_stats.csv"),
        "bt": L("backtest_summary.csv"),
        "cost": L("cost_sensitivity.csv"),
        "ext": L("extension_metrics.csv"),
        "ext_bt": L("extension_backtest_summary.csv"),
        "sig": L("significance_tests.csv"),
        "wf_clf": L("metrics_wf_classification.csv"),
        "wf_reg": L("metrics_wf_regression.csv"),
        "v2_bt": L("v2_backtest_summary.csv"),
        "v2_reg": L("v2_regression_metrics.csv"),
        "v2_conv": L("v2_backtest_conventions.csv"),
        "v2_cost": L("v2_cost_sensitivity.csv"),
        "v2_sub": L("v2_subperiods.csv"),
        "v2_boot": L("v2_bootstrap.csv"),
        "v2_thr": L("v2_ensemble_threshold_test.csv"),
        "v2_tier": L("v2_tier_check.csv"),
    }


def pick(df, **conds):
    m = pd.Series(True, index=df.index)
    for k, v in conds.items():
        m &= df[k] == v
    return df[m].iloc[0]


# ---------------------------------------------------------------------------
# 各页
# ---------------------------------------------------------------------------
def slide_cover(prs, d):
    s = blank(prs)
    bg(s, NAVY)
    # 装饰
    rect(s, 0.9, 1.16, 0.85, 0.055, ORANGE)
    text(s, 0.9, 1.32, 7.2, 0.3, "PROJECT PRESENTATION  ·  2026  ·  v2.0", size=11, bold=True, color=PALE_BLUE)
    text(s, 0.9, 1.78, 7.4, 1.0, "美股月度行情预测", size=44, bold=True, color=WHITE)
    text(s, 0.9, 2.82, 7.2, 0.5, "基于百年月度数据的特征工程、机器学习与滚动回测 · v2 改进版", size=17, color=RGBColor(0xDC, 0xE6, 0xF5))
    text(s, 0.9, 3.42, 7.2, 0.55,
         "Forecasting U.S. Monthly Stock Returns and Direction:\nFeature Engineering, Machine Learning and Walk-Forward Backtesting",
         size=10.5, color=PALE_BLUE, line_spacing=1.25)
    line(s, 0.9, 4.32, 7.3, 4.32, color=RGBColor(0x2E, 0x5A, 0x94), width=1)
    text(s, 0.9, 4.52, 7.2, 0.75, [
        {"text": "汇报人：____________　　学号：____________　　指导教师：____________", "size": 11.5, "color": RGBColor(0xC9, 0xD6, 0xE8)},
        {"text": "2026 年 12 月　|　仅供课程教学与研究使用，不构成投资建议", "size": 11, "color": PALE_BLUE},
    ], line_spacing=1.45)
    # 右侧数据卡
    card(s, 8.5, 1.42, 4.1, 4.95, fill=NAVY2, line_color=RGBColor(0x1E, 0x4B, 0x85), radius=0.05)
    text(s, 8.78, 1.62, 3.6, 0.3, "PROJECT AT A GLANCE", size=9.5, bold=True, color=PALE_BLUE)
    items = [
        ("1,710", "主样本月（1881-01–2023-06）"),
        ("18 + 3", "v1 18 + v2 3 个新特征"),
        ("7 + 3", "学习模型 + 基线（含 Huber）"),
        ("22", "年度扩展窗口重训次数"),
    ]
    for i, (v, lab) in enumerate(items):
        cx = 8.78 + (i % 2) * 1.84
        cy = 2.08 + (i // 2) * 1.72
        card(s, cx, cy, 1.7, 1.55, fill=RGBColor(0x10, 0x3A, 0x70), line_color=RGBColor(0x28, 0x58, 0x95), radius=0.08)
        text(s, cx + 0.14, cy + 0.18, 1.45, 0.55, v, size=25, bold=True, color=WHITE)
        text(s, cx + 0.14, cy + 0.78, 1.48, 0.65, lab, size=8.6, color=PALE_BLUE, line_spacing=1.12)
    text(s, 8.78, 5.65, 3.55, 0.45, "数据：Shiller 月度数据 · 16 图 · 50 页 Oxford 报告 v2",
         size=8.2, color=PALE_BLUE)
    notes(s, "各位老师、同学好。今天汇报《美股月度行情预测》v2 项目：基于 1871 年以来的 Shiller 月度数据，预测 S&P 500 下一月的收益与方向，并做滚动回测。v1 基线是 1881-01 至 2023-06 的 1710 个完整月、18 特征、3 类模型家族与年度扩展窗口；v2 在保留 v1 的前提下加入 full3 集成 + 验证集阈值、price_macro 与 Huber 稳健回归以及双口径回测。")
    return s


def slide_agenda(prs):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "CONTENTS", "目录")
    card(s, 0.58, 1.78, 3.3, 5.05, fill=NAVY, line_color=NAVY, radius=0.05)
    text(s, 0.92, 2.0, 2.7, 0.95, "目录", size=30, bold=True, color=WHITE)
    text(s, 0.92, 2.75, 2.7, 0.35, "CONTENTS", size=12, bold=True, color=PALE_BLUE)
    line(s, 0.92, 3.32, 2.4, 3.32, color=ORANGE, width=2)
    text(s, 0.92, 3.55, 2.6, 1.6, "从数据到可复现的回测：\n研究问题 → 方法 → 结果 → 边界", size=12, color=RGBColor(0xD5, 0xDF, 0xEF), line_spacing=1.5)
    items = [
        ("01", "背景与目标", "项目意义、三个研究问题"),
        ("02", "数据与现状", "百年数据、0 占位缺失、样本窗口"),
        ("03", "方案与流程", "特征工程、模型池、防泄露"),
        ("04", "实现与结果", "v1 基线 → v2 集成/阈值/稳健回归"),
        ("05", "回测与稳健性", "双口径、成本、子区间、扩展段"),
        ("06", "难点与结论", "问题应对、局限与展望"),
    ]
    for i, (num, t, sub) in enumerate(items):
        cx = 4.22 + (i % 2) * 4.32
        cy = 1.78 + (i // 2) * 1.72
        card(s, cx, cy, 4.12, 1.52, fill=WHITE, accent=BLUE if i % 2 == 0 else ORANGE)
        text(s, cx + 0.22, cy + 0.2, 0.75, 0.5, num, size=20, bold=True, color=BLUE if i % 2 == 0 else ORANGE)
        text(s, cx + 1.0, cy + 0.22, 2.95, 0.42, t, size=15.5, bold=True, color=NAVY)
        text(s, cx + 1.0, cy + 0.74, 2.95, 0.5, sub, size=9.8, color=GRAY)
    footer(s, 2)
    notes(s, "本次汇报按“背景与目标 → 数据现状 → 方案流程 → 实现结果 → 回测稳健性 → 难点结论”六部分展开，全程约 12–15 分钟。核心结论先给：预测力弱、但 long-cash 的风险控制价值真实，且适用范围有限。")
    return s


def slide_background(prs):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "01 · 背景与目标", "在弱信号、非平稳的百年数据上，检验预测力与回测价值",
           "三个研究问题：预测力有多大 → 哪些特征与模型有效 → 回测是否稳健、适用边界在哪")
    card(s, 0.58, 1.74, 6.05, 2.3, accent=BLUE)
    text(s, 0.82, 1.88, 5.6, 0.4, "背景与意义", size=15, bold=True, color=NAVY)
    rich_text(s, 0.82, 2.34, 5.65, 1.6, [
        "指数月度行情受估值、利率、通胀与企业盈利驱动；百年数据提供跨制度环境视角。",
        "金融时序噪声强、非平稳；必须严格防未来信息泄露并诚实汇报失败结果。",
        "定位：方法流程与教学演示，不构成投资建议。",
    ], size=10.8, space_after=5)
    card(s, 6.72, 1.74, 6.04, 2.3, accent=ORANGE)
    text(s, 6.96, 1.88, 5.6, 0.4, "目标与交付", size=15, bold=True, color=NAVY)
    rich_text(s, 6.96, 2.34, 5.62, 1.6, [
        "数据：1881-01–2023-06 主样本 1710 月；2023-10–2026-07 价格扩展段。",
        "方法：v1 18 特征 × 3 模型家族；v2 加 full3 集成 + 阈值、price_macro + Huber；年度扩展窗口 + 双口径回测。",
        "交付：Notebook、Oxford 体例报告（50 页，含 v2 章节）、PPT、需求与说明文档。",
    ], size=10.8, space_after=5)
    rqs = [
        ("RQ1", "预测力", "严格样本外下，价格、估值、宏观特征对下月收益与方向是否存在可辨识预测力？", "看 AUC / IC / R² 与基线"),
        ("RQ2", "特征与模型", "三档特征集与三类模型家族差异如何？哪些特征贡献最大？", "看消融、验证与测试排名、重要性"),
        ("RQ3", "回测与适用", "long-cash 策略能否改善风险收益？对成本与样本期是否稳健？", "看 Sharpe、回撤、成本敏感性、扩展段"),
    ]
    for i, (rq, t, q, how) in enumerate(rqs):
        cx = 0.58 + i * 4.16
        card(s, cx, 4.24, 3.99, 2.42, fill=LIGHT, line_color=BORDER, accent=None)
        pill(s, cx + 0.2, 4.4, 0.62, 0.32, rq, fill=NAVY, size=9.5)
        text(s, cx + 0.92, 4.4, 2.85, 0.36, t, size=14.5, bold=True, color=NAVY)
        text(s, cx + 0.22, 4.86, 3.55, 1.05, q, size=10.6, color=INK, line_spacing=1.25)
        text(s, cx + 0.22, 6.03, 3.55, 0.42, how, size=9.2, color=BLUE)
    footer(s, 3)
    notes(s, "背景强调两点：第一，百年数据能跨越多轮估值与利率制度，这是优势；第二，金融时序信噪比极低，必须假设“可能没有稳定预测力”，用严格样本外检验去证伪。三个研究问题分别对应预测力、特征/模型比较和回测适用边界。")
    return s


def slide_data(prs, d):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "02 · 数据与现状", "0 不是零：先识别缺失占位，再划定样本窗口",
           "全字段完整窗口 1881-01 至 2023-06（1710 个月）；2023-10 后仅 SP500 可观测")
    picture(s, FIG_DIR / "fig01_data_coverage.png", 0.58, 1.78, 9.2, 4.83)
    x0 = 9.98
    stat_card(s, x0, 1.78, 2.8, 0.98, "1,868", "原始月份｜1871-01 → 2026-08", accent=BLUE, value_size=19)
    stat_card(s, x0, 2.86, 2.8, 0.98, "412", "缺失单元格｜原始 0 占位", accent=ORANGE, value_size=19)
    stat_card(s, x0, 3.94, 2.8, 0.98, "1,710", "主样本月｜10 字段全可用", accent=AQUA, value_size=19)
    card(s, x0, 5.04, 2.8, 1.76, fill=LIGHT, accent=NAVY)
    text(s, x0 + 0.2, 5.14, 2.45, 0.32, "处理原则", size=11.5, bold=True, color=NAVY)
    rich_text(s, x0 + 0.2, 5.48, 2.48, 1.25, [
        "非 SP500 字段 0 → NaN，不插补；原始文件只读。",
        "PE10 1871–1880 缺失 → 主样本自 1881-01 起。",
        "扩展段 34 个可评估月，仅价格特征。",
    ], size=8.8, space_after=2.5, line_spacing=1.15)
    footer(s, 4)
    notes(s, "这是全项目最容易被忽略、也最关键的数据陷阱：原始 CSV 没有空值，但 0 是占位。若直接入模会制造零利率、零通胀的假观测。我们转为 NaN 后，全字段完整窗口只有 1881-01 到 2023-06 共 1710 个月；2023-10 之后只剩 SP500，单独作为价格扩展段。")
    return s


def slide_trend(prs, d):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "02 · 数据与现状", "百年估值与利率跨越多轮制度变化，跨期稳定性是首要挑战",
           "PE10 长期均值 17.4，峰值 44.2（1999-12）；2000 年后估值中枢显著抬升")
    picture(s, FIG_DIR / "fig02_price_pe10_history.png", 0.58, 1.78, 8.32, 4.8)
    x0 = 9.08
    text(s, x0, 1.74, 3.6, 0.3, "分阶段：价格年化收益与 PE10", size=10.5, bold=True, color=NAVY)
    rows = []
    for _, r in d["era"].iterrows():
        rows.append([r["阶段"].split("–")[0] + "–" + r["阶段"].split("–")[1], f"{r['年化收益(%)']:.1f}%", f"{r['PE10均值']:.1f}"])
    add_table(s, ["阶段", "年化收益", "PE10 均值"], rows, x0, 2.06, 3.6,
              col_widths=[1.75, 0.95, 0.9], row_h=0.31, header_h=0.34, font_size=8.8, header_size=8.8,
              highlight_rows=[3])
    card(s, x0, 4.06, 3.6, 1.18, fill=LIGHT, accent=ORANGE)
    text(s, x0 + 0.18, 4.14, 3.3, 0.28, "早期回报主要来自股息", size=10.5, bold=True, color=NAVY)
    text(s, x0 + 0.18, 4.45, 3.3, 0.72,
         "1871–1913 价格年化仅 1.4%，但平均股息率约 5.0%；不含股息会低估总回报。",
         size=9.0, color=INK, line_spacing=1.15)
    card(s, x0, 5.36, 3.6, 1.22, fill=LIGHT, accent=RED)
    text(s, x0 + 0.18, 5.44, 3.3, 0.28, "战争与萧条阶段波动巨大", size=10.5, bold=True, color=NAVY)
    text(s, x0 + 0.18, 5.76, 3.3, 0.75,
         "1914–1945 年化波动 20.2%、最大回撤 −84.8%；2000–2023 PE10 均值 27.0。",
         size=9.0, color=INK, line_spacing=1.15)
    footer(s, 5)
    notes(s, "PE10 在 1999 年 12 月达到 44.2 的峰值，2000 年后中枢明显抬升；股息率从 1980 年代前的 4%–5% 降到 2% 以下。含义有两点：第一，估值与利率的分布随时代漂移，模型很难用 1881–1980 的规律直接预测 2002 年后；第二，价格收益不含股息，1871–1913 年价格年化只有 1.4%，但股息率约 5%，所以绝对回报口径要谨慎。")
    return s


def slide_returns(prs, d):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "02 · 数据与现状", "收益厚尾、波动聚集；短期动量相关最强，但含月均价平滑",
           "月度对数收益均值 0.38%、标准差 4.06%、峰度 11.30；全样本一阶自相关 0.274")
    picture(s, FIG_DIR / "fig03_return_distribution.png", 0.58, 1.78, 8.9, 3.92)
    x0 = 9.68
    stat_card(s, x0, 1.78, 3.06, 1.02, "0.38%", "月均对数收益（1871-02–2023-06）", accent=BLUE, value_size=19)
    stat_card(s, x0, 2.9, 3.06, 1.02, "4.06%", "月标准差｜年化约 14.1%", accent=ORANGE, value_size=19)
    card(s, x0, 4.02, 3.06, 1.68, fill=LIGHT, accent=RED)
    text(s, x0 + 0.2, 4.12, 2.7, 0.45, "0.274", size=22, bold=True, color=NAVY)
    text(s, x0 + 0.2, 4.6, 2.7, 0.32, "一阶自相关（全样本）", size=9.5, color=GRAY)
    text(s, x0 + 0.2, 4.94, 2.72, 0.72, "SP500 为月内日均价 → 机械平滑，短期动量可能被放大。",
         size=8.8, color=INK, line_spacing=1.15)
    card(s, 0.58, 5.86, 12.16, 0.9, fill=LIGHT2, accent=BLUE)
    text(s, 0.82, 5.95, 11.7, 0.72,
         "单变量相关（n=1710）：1月收益 0.25、12月均线偏离 0.16、6月收益 0.15、12月回撤 0.13；PE10 ≈ 0.00、CPI 同比 −0.09、股息率 −0.04。"
         "  → 后续特征以价格动量为主，估值/宏观增量需用消融检验。",
         size=10.2, color=INK, line_spacing=1.25)
    footer(s, 6)
    notes(s, "收益分布是左偏厚尾：1929-11 −26.5%、1932-08 +50.3%、2008-10 −20.4%、2020-03 −19.1%。需要主动披露 1 月收益与下月收益相关系数高达 0.25、一阶自相关 0.274，主要来自 SP500 月均价造成的机械平滑；这会让短期动量在回测里看起来比真实月末数据更强。")
    return s


def slide_workflow(prs):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "03 · 方案与流程", "四层流水线（v1 基线 → v2 扩展）：所有选择只看过去",
           "特征只回溯 · 标准化入 Pipeline · 验证集选参 · 测试集只评一次 · 随机种子 42")
    picture(s, FIG_DIR / "fig00_workflow.png", 0.58, 1.72, 12.16, 4.38)
    items = [("数据层", "0→NaN；主样本 1710 月 + 扩展段 34 月", BLUE),
             ("特征层", "v1 18 + price_macro 3；3 档消融", ORANGE),
             ("模型层", "3 家族 + 基线 + Huber；full3 集成", AQUA),
             ("评估层", "静态/WF + 双口径 + 成本/bootstrap", RGBColor(0x6A, 0x4C, 0xE2))]
    for i, (t, sub, col) in enumerate(items):
        cx = 0.58 + i * 3.08
        card(s, cx, 6.2, 2.92, 0.72, fill=LIGHT, accent=col, radius=0.1)
        text(s, cx + 0.16, 6.25, 2.68, 0.28, t, size=10.2, bold=True, color=NAVY)
        text(s, cx + 0.16, 6.52, 2.7, 0.34, sub, size=8.3, color=GRAY)
    footer(s, 7)
    notes(s, "这张图是全项目的骨架。数据层解决“0 占位”和样本窗口；特征层强调 18 个特征全部只回溯；模型层用验证集选参、测试集不参与；评估层同时做静态测试、年度扩展窗口、long-cash 回测与成本敏感性。所有结果落 CSV，报告、Notebook、PPT 都引用同一份结果。")
    return s


def slide_features(prs):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "03 · 方案与流程", "18 个特征、4 个经济维度、3 档嵌套消融",
           "价格动量/波动 8 · 估值 4 · 利率通胀 3 · 盈利股息 3；所有特征仅用截至当月 t 的信息")
    groups = [
        ("价格动量与波动", "8 个", ["1/3/6/12 月对数收益", "6/12 月已实现波动", "12 月均线偏离、12 月回撤"], BLUE),
        ("估值", "4 个", ["PE10、PE10 扩展 z 分数", "周期调整盈利收益率 1/PE10", "股息率 = Dividend / SP500"], ORANGE),
        ("利率与通胀", "3 个", ["10 年期长利率", "实际利率 = 长利率 − CPI 同比", "CPI 同比（%）"], AQUA),
        ("盈利与股息", "3 个", ["名义盈利同比", "实际盈利同比", "实际股息同比"], RGBColor(0x6A, 0x4C, 0xE2)),
    ]
    for i, (name, n, items, col) in enumerate(groups):
        cx = 0.58 + (i % 2) * 3.12
        cy = 1.74 + (i // 2) * 1.72
        card(s, cx, cy, 2.96, 1.56, fill=WHITE, accent=col)
        text(s, cx + 0.2, cy + 0.12, 1.75, 0.34, name, size=12.5, bold=True, color=NAVY)
        pill(s, cx + 2.2, cy + 0.14, 0.6, 0.3, n, fill=col, size=8.8)
        text(s, cx + 0.2, cy + 0.56, 2.62, 0.9, " · ".join(items), size=8.9, color=INK, line_spacing=1.22)
    # 右：三档消融
    card(s, 6.88, 1.74, 5.86, 2.18, fill=LIGHT, accent=NAVY)
    text(s, 7.12, 1.85, 5.3, 0.32, "三档嵌套消融特征集", size=12.5, bold=True, color=NAVY)
    bars = [("仅价格 price", 8, 1.85, BLUE),
            ("价格+估值 price_val", 12, 2.55, ORANGE),
            ("全量 full", 18, 3.25, AQUA)]
    for i, (lab, n, w, col) in enumerate(bars):
        yy = 2.28 + i * 0.52
        text(s, 7.12, yy - 0.03, 1.72, 0.3, lab, size=8.8, color=INK)
        rect(s, 8.86, yy + 0.03, w, 0.22, col, radius=0.4)
        text(s, 8.86 + w + 0.08, yy - 0.02, 0.35, 0.28, str(n), size=9.5, bold=True, color=NAVY)
    # 右下：防泄露
    card(s, 6.88, 4.08, 5.86, 2.6, fill=WHITE, accent=ORANGE)
    text(s, 7.12, 4.18, 5.3, 0.32, "防泄露清单", size=12.5, bold=True, color=NAVY)
    checks = ["特征只回溯；PE10 z 分数用扩展统计量",
              "StandardScaler 放在 Pipeline，仅在训练折拟合",
              "超参数只看验证集；测试集不参与任何选择",
              "walk-forward：预测 Y 年只用该年首个测试月之前的样本",
              "目标 r(t+1) 与 t 月特征严格错位一期"]
    rich_text(s, 7.12, 4.58, 5.42, 2.0, [{"text": c, "bullet": True} for c in checks],
              size=10.1, space_after=6, bullet_color=ORANGE, line_spacing=1.2)
    card(s, 0.58, 5.22, 6.2, 0.92, fill=LIGHT2, accent=ORANGE, radius=0.07)
    text(s, 0.82, 5.3, 5.8, 0.28, "v2 新增特征集 price_macro（11 个）", size=10.2, bold=True, color=NAVY)
    text(s, 0.82, 5.6, 5.85, 0.46, "8 个价格特征 + cpi_rz（CPI 同比 10 年滚动 z）+ long_rate_rz（长利率 10 年滚动 z）+ ret1_x_vol12（1 月收益 × 12 月波动）",
         size=8.3, color=INK, line_spacing=1.14)
    footer(s, 8)
    notes(s, "特征设计围绕任务书要求：动量与波动 8 个，估值 4 个，利率通胀 3 个，盈利股息 3 个，共 18 个；v2 新增 price_macro 的 3 个严格因果特征——CPI 同比 10 年滚动 z、长利率 10 年滚动 z、1 月收益×12 月波动。三档消融分别是 8、12、18，用于回答“估值和宏观到底有没有增量”；右侧是防泄露清单。")
    return s


def slide_models(prs):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "03 · 方案与流程", "3 类模型家族 + 基线，按验证集选参；年度扩展窗口重训",
           "v1 模型池 + v2：Huber 稳健回归、full3 概率等权集成；测试集只评一次")
    # 左：模型池
    text(s, 0.58, 1.72, 6.2, 0.32, "模型池与基线", size=12.5, bold=True, color=NAVY)
    rows = [
        ["回归", "岭回归 Ridge", "L2 正则化线性模型；系数可解释"],
        ["回归", "随机森林 RF", "300 棵树；非线性与交互"],
        ["回归", "HistGBDT", "梯度提升树；直方图分箱"],
        ["分类", "逻辑回归 Logistic", "L2 正则化；输出上涨概率"],
        ["分类", "随机森林 RF", "300 棵树；输出上涨概率"],
        ["分类", "HistGBDT", "梯度提升树；输出上涨概率"],
        ["基线", "历史均值 / 零收益", "回归参照"],
        ["基线", "永远看涨", "分类参照（测试期准确率 65.4%）"],
    ]
    add_table(s, ["任务", "模型", "关键设定 / 作用"], rows, 0.58, 2.06, 6.22,
              col_widths=[0.85, 1.95, 3.42], row_h=0.37, header_h=0.38, font_size=9.2, header_size=9.4)
    card(s, 0.58, 5.42, 6.22, 1.26, fill=LIGHT, accent=BLUE)
    text(s, 0.8, 5.52, 5.8, 0.3, "调参与评估口径", size=10.5, bold=True, color=NAVY)
    rich_text(s, 0.8, 5.85, 5.85, 0.75, [
        "小网格：Ridge α∈{0.01…100}；Logistic C∈{0.01…10}；RF depth∈{4,8,None}；HistGBDT lr∈{0.03,0.05,0.1}。",
        "共 135 组候选；静态测试用 train+val 重训；walk-forward 共 22 个自然年、396 次拟合。",
    ], size=8.8, space_after=2, line_spacing=1.16)
    # 右：时间切分（用形状画）
    x0 = 7.05
    text(s, x0, 1.72, 5.7, 0.32, "时间切分与扩展窗口（按行数 70/15/15）", size=12.5, bold=True, color=NAVY)
    # 固定切分条
    total_w = 5.65
    w_tr, w_va, w_te = total_w * 0.70, total_w * 0.15, total_w * 0.15
    y_bar = 2.22
    rect(s, x0, y_bar, w_tr, 0.52, BLUE, radius=0.06)
    rect(s, x0 + w_tr + 0.03, y_bar, w_va - 0.03, 0.52, ORANGE, radius=0.06)
    rect(s, x0 + w_tr + w_va + 0.06, y_bar, w_te - 0.06, 0.52, AQUA, radius=0.06)
    text(s, x0 + 0.1, y_bar + 0.05, w_tr - 0.2, 0.42, "训练 1197 月｜1881-01 – 1980-09", size=9.0, bold=True, color=WHITE)
    text(s, x0 + w_tr + 0.06, y_bar + 0.05, w_va - 0.12, 0.42, "验证 256", size=8.6, bold=True, color=WHITE)
    text(s, x0 + w_tr + w_va + 0.1, y_bar + 0.05, w_te - 0.18, 0.42, "测试 257", size=8.6, bold=True, color=RGBColor(0x0B, 0x0B, 0x0B))
    text(s, x0, y_bar + 0.6, 5.7, 0.28, "1980-10–2002-01（验证） ｜ 2002-02–2023-06（测试）", size=8.2, color=GRAY)
    # 扩展窗口示例
    text(s, x0, 3.18, 5.7, 0.3, "年度扩展窗口：每年重训，训练集随年份扩大", size=10.2, bold=True, color=NAVY)
    for i, yr in enumerate([2002, 2010, 2023]):
        yy = 3.56 + i * 0.54
        end_frac = {2002: 0.90, 2010: 0.95, 2023: 0.99}[yr]
        text(s, x0, yy - 0.01, 0.62, 0.28, f"{yr}", size=8.6, color=INK)
        rect(s, x0 + 0.58, yy + 0.03, (total_w - 0.58) * end_frac, 0.24, RGBColor(0xB6, 0xD5, 0xF8), radius=0.35)
        rect(s, x0 + 0.58 + (total_w - 0.58) * end_frac, yy + 0.03, 0.22, 0.24, ORANGE, radius=0.35)
        text(s, x0 + 0.58 + (total_w - 0.58) * end_frac - 1.55, yy - 0.015, 1.45, 0.28,
             f"训练 ≤ {yr - 1}-12", size=7.8, color=NAVY, align=PP_ALIGN.RIGHT)
    card(s, x0, 5.34, 5.65, 1.34, fill=LIGHT, accent=AQUA)
    text(s, x0 + 0.2, 5.45, 5.25, 0.3, "两种测试口径，各回答一个问题", size=10.5, bold=True, color=NAVY)
    rich_text(s, x0 + 0.2, 5.78, 5.3, 0.82, [
        "静态测试：train+val 一次重训，看历史模型能否直接外推。",
        "walk-forward：每年用已实现标签重训，看“可部署”的样本外表现；主回测采用该口径。",
    ], size=8.8, space_after=1.5, line_spacing=1.16)
    footer(s, 9)
    notes(s, "模型池刻意保持克制：线性正则化负责可解释与低方差，随机森林和 HistGBDT 负责非线性，另外设置历史均值、零收益、永远看涨三个基线。右侧是时间切分：70/15/15；walk-forward 每年重训，预测某年时只用该年第一个测试月之前已经实现标签的数据。")
    return s


def slide_results(prs, d):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "04 · 实现与结果", "v1 基线：预测力有限，AUC 多在 0.53–0.60，准确率难超 65.4% 的“永远看涨”",
           "验证集最优（全量·逻辑回归）walk-forward Accuracy 63.0%、AUC 0.587；回归 IC 0.11–0.16，R² ≤0.027")
    picture(s, FIG_DIR / "fig07_model_comparison.png", 0.58, 1.78, 7.48, 5.14)
    x0 = 8.24
    cards = [
        ("AUC 0.453–0.597", "仅部分模型高于 0.5；9 个分类配置整体偏弱", BLUE),
        ("准确率 58.0%–64.6%", "全部低于“永远看涨”基线 65.4%（测试期上涨月占比）", ORANGE),
        ("IC 0.108–0.158｜R² −0.054~0.027", "回归幅度几乎不可预测；线性模型略优于树模型", AQUA),
        ("验证集最优 ≠ 测试集最优", "训练/验证选出的配置并非测试最佳 → 选择不确定性显著", RED),
    ]
    for i, (head, body, col) in enumerate(cards):
        yy = 1.78 + i * 1.3
        card(s, x0, yy, 4.5, 1.16, fill=WHITE, accent=col)
        text(s, x0 + 0.2, yy + 0.13, 4.15, 0.36, head, size=13.2, bold=True, color=NAVY)
        text(s, x0 + 0.2, yy + 0.58, 4.15, 0.5, body, size=9.3, color=INK, line_spacing=1.16)
    footer(s, 10)
    notes(s, "结果要诚实：分类 AUC 大多在 0.55 到 0.60，准确率最高 64.6%，全部低于永远看涨的 65.4%；回归 Spearman IC 约 0.11 到 0.16，R² 最高 0.027。验证集选出的最优配置在测试集也不是最佳——这正是小样本金融预测里的选择不确定性，后面讨论会展开。")
    return s


def slide_importance(prs, d):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "04 · 实现与结果", "短期动量主导预测；估值与宏观增量有限、共线性显著",
           "逻辑回归：1月收益 +0.63、12月回撤 −0.49、PE10 −0.40；随机森林置换重要性 1月收益 0.047，远超第二名")
    picture(s, FIG_DIR / "fig11_feature_importance.png", 0.58, 1.78, 8.0, 5.14)
    x0 = 8.74
    cards = [
        ("1月收益：+0.63", "置换重要性 0.047，约为第二名的 7 倍；动量是最主要信号。", BLUE),
        ("PE10：−0.40", "估值越高，上涨概率越低；PE10 扩展 z 分数 +0.24（共线下的相对位置效应）。", ORANGE),
        ("共线性：VIF = ∞", "实际利率 = 长利率 − CPI 同比；3月收益 −0.28 与 12月 +0.36 符号翻转，不作结构解读。", RED),
        ("月均价平滑", "一阶自相关 0.274；动量可交易性可能被高估，需月末/日频数据复核。", AQUA),
    ]
    for i, (head, body, col) in enumerate(cards):
        yy = 1.78 + i * 1.3
        card(s, x0, yy, 4.0, 1.16, fill=WHITE, accent=col)
        text(s, x0 + 0.18, yy + 0.13, 3.7, 0.34, head, size=12.5, bold=True, color=NAVY)
        text(s, x0 + 0.18, yy + 0.55, 3.72, 0.56, body, size=8.8, color=INK, line_spacing=1.15)
    footer(s, 11)
    notes(s, "特征解释分两个视角：线性系数显示 1 月收益 +0.63、12 月回撤 −0.49、PE10 −0.40；随机森林在验证集上的置换重要性里，1 月收益 0.047 一枝独秀，第二名 6 月收益只有 0.006。但要说明：real_rate 与 long_rate、cpi_yoy 完全共线，几个收益特征高度重叠，所以个别符号不能当因果解释。")
    return s


def slide_backtest(prs, d):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "04 · 实现与结果", "v1 基线：long-cash 策略收益略增、回撤减半、Sharpe 提升约 35%",
           "测试期 2002-02–2023-06（257 个月），10bp 换仓成本；基准为同区间买入持有")
    picture(s, FIG_DIR / "fig08_backtest_equity.png", 0.58, 1.78, 8.28, 5.06)
    x0 = 9.02
    stats = [
        ("7.6%", "CAGR｜买入持有 6.8%", "(+0.8 个百分点)", BLUE),
        ("−20.1%", "最大回撤｜买入持有 −50.8%", "回撤减半", RED),
        ("0.779", "Sharpe｜买入持有 0.579", "+35% 风险调整收益", AQUA),
    ]
    for i, (v, lab, sub, col) in enumerate(stats):
        yy = 1.78 + i * 1.22
        card(s, x0, yy, 3.72, 1.08, fill=WHITE, accent=col)
        text(s, x0 + 0.2, yy + 0.08, 1.55, 0.55, v, size=24, bold=True, color=NAVY)
        text(s, x0 + 1.75, yy + 0.14, 1.9, 0.34, lab, size=8.7, color=GRAY)
        text(s, x0 + 1.75, yy + 0.52, 1.9, 0.4, sub, size=8.9, bold=True, color=col)
    card(s, x0, 5.5, 3.72, 1.2, fill=LIGHT, accent=NAVY)
    text(s, x0 + 0.18, 5.58, 3.35, 0.3, "怎么做到的？", size=10.5, bold=True, color=NAVY)
    text(s, x0 + 0.18, 5.9, 3.4, 0.75,
         "持仓 79.0%｜换仓 71 次｜累计成本 7.1%。价值来自回避部分大跌月份，而非提高命中率。",
         size=8.9, color=INK, line_spacing=1.16)
    footer(s, 12)
    notes(s, "这是全项目最漂亮也最需要谨慎解读的一张图：策略 CAGR 7.6% 对买入持有 6.8%，最大回撤 −20.1% 对 −50.8%，Sharpe 0.779 对 0.579。持仓 79%、换仓 71 次、成本 7.1%。它不是靠更高的方向准确率，而是靠 2008、2020 这类大跌期间的阶段性空仓保护复利。")
    return s


def slide_robustness(prs, d):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "05 · 回测与稳健性", "v1 基线：优势来自回撤控制而非命中率；成本升至 50bp 仍保留 Sharpe 优势",
           "模型预测下跌的 54 个月中 24 个月实际下跌（44.4%），高于无条件下跌率 34.6%")
    # 左：成本敏感性表
    text(s, 0.58, 1.72, 6.0, 0.32, "换仓成本敏感性", size=12.5, bold=True, color=NAVY)
    rows = []
    for _, r in d["cost"].iterrows():
        rows.append([f"{r['换仓成本(bp)']:.0f}", f"{r['年化收益(CAGR)'] * 100:.1f}%", f"{r['Sharpe']:.3f}",
                     f"{r['最大回撤'] * 100:.1f}%", f"{r['累计收益'] * 100:.1f}%"])
    add_table(s, ["成本 (bp)", "CAGR", "Sharpe", "最大回撤", "累计收益"], rows, 0.58, 2.06, 6.0,
              col_widths=[1.25, 1.15, 1.1, 1.25, 1.25], row_h=0.36, header_h=0.38,
              font_size=9.8, header_size=9.8, highlight_rows=[2])
    card(s, 0.58, 4.42, 6.0, 1.06, fill=LIGHT2, accent=BLUE)
    text(s, 0.8, 4.52, 5.6, 0.32, "成本结论", size=10.5, bold=True, color=NAVY)
    text(s, 0.8, 4.86, 5.62, 0.56,
         "0bp：CAGR 8.0%、Sharpe 0.813；10bp：Sharpe 0.779；50bp：CAGR 6.2% < 6.8%，但仍高于买入持有 Sharpe 0.579。",
         size=9.0, color=INK, line_spacing=1.18)
    card(s, 0.58, 5.62, 6.0, 1.28, fill=LIGHT, accent=ORANGE)
    text(s, 0.8, 5.7, 5.6, 0.3, "代价与局限", size=10.5, bold=True, color=NAVY)
    text(s, 0.8, 6.02, 5.62, 0.8,
         "SP500 为月均价、不含股息、现金收益按 0、成本按固定 bp；模型优势对样本选择敏感，不能当作可交易 Alpha。",
         size=8.8, color=INK, line_spacing=1.18)
    # 右：诊断卡
    x0 = 6.82
    diag = [
        ("命中率并未跑赢基线", "Accuracy 63.0%（95% CI 57.0–68.7%）vs 永远看涨 65.4%；McNemar p=0.497；DM 检验 p=0.63/0.48 — 均无显著差异。", ORANGE),
        ("为什么仍有价值：下跌识别", "预测下跌 54 次，24 次命中（44.4%）；无条件下跌率 34.6% —— 多出的约 10pp 正好落在尾部风险上。", BLUE),
        ("模型族层面更稳健", "全量特征三类模型：最大回撤 −19.2% ~ −20.1%，Sharpe 0.78 ~ 0.86（详见报告附录表 26），非单一模型偶然。", AQUA),
        ("解读警示", "避免事后挑选测试集最优（全量·随机森林）；主策略严格按验证集 AUC 选参。", RED),
    ]
    for i, (head, body, col) in enumerate(diag):
        yy = 1.74 + i * 1.3
        card(s, x0, yy, 5.92, 1.16, fill=WHITE, accent=col)
        text(s, x0 + 0.2, yy + 0.1, 5.55, 0.32, head, size=11.5, bold=True, color=NAVY)
        text(s, x0 + 0.2, yy + 0.46, 5.56, 0.65, body, size=8.8, color=INK, line_spacing=1.15)
    footer(s, 13)
    notes(s, "稳健性有两个层面。成本上，10bp 是主口径，50bp 时 Sharpe 仍是 0.644 高于买入持有 0.579，但 CAGR 降到 6.2% 低于 6.8%——高成本会侵蚀收益。统计上，准确率与永远看涨无显著差异，McNemar p=0.497，DM 检验也不显著。策略的价值在于下跌月份的识别：预测下跌时实际下跌概率 44.4%，高于无条件 34.6%。此外全量特征的三类模型回撤都降到 −20% 左右，家族层面稳健。")
    return s


def slide_v2_ensemble(prs, d):
    bt = d["v2_bt"]
    r1 = bt[bt["策略"].str.startswith("v1 基线")].iloc[0]
    r2 = bt[bt["策略"].str.startswith("v2 主策略")].iloc[0]
    r05 = bt[bt["策略"].str.startswith("v2 稳健下限")].iloc[0]
    rs = bt[bt["策略"].str.startswith("v2 阈值敏感性")].iloc[0]
    s = blank(prs)
    bg(s, WHITE)
    header(s, "04 · v2 改进", "v2 分类：full3 集成 + 验证集阈值，Accuracy 66.9%、Sharpe 0.856",
           "full3 = 全量特征 Logistic/RF/HistGBDT 概率等权；阈值 0.450 由静态验证 BalancedAcc 选出（v1 基线 63.0% / 0.779 / −20.1%）")
    picture(s, FIG_DIR / "fig14_v2_backtest.png", 0.58, 1.78, 8.28, 5.06)
    x0 = 9.02
    stats = [
        (f"{r2['Accuracy'] * 100:.1f}%", f"Accuracy｜v1 {r1['Accuracy'] * 100:.1f}% / 基线 65.4%", "+3.9pp（超过基线）", BLUE),
        (f"{r2['Sharpe']:.3f}", f"Sharpe｜v1 {r1['Sharpe']:.3f}", "+0.077", AQUA),
        (f"{r2['最大回撤'] * 100:.1f}%", f"最大回撤｜v1 {r1['最大回撤'] * 100:.1f}%", "回撤收窄 0.9pp", RED),
    ]
    for i, (v, lab, sub, col) in enumerate(stats):
        yy = 1.78 + i * 1.22
        card(s, x0, yy, 3.72, 1.08, fill=WHITE, accent=col)
        text(s, x0 + 0.2, yy + 0.08, 1.55, 0.55, v, size=24, bold=True, color=NAVY)
        text(s, x0 + 1.72, yy + 0.12, 1.95, 0.36, lab, size=8.2, color=GRAY)
        text(s, x0 + 1.72, yy + 0.52, 1.95, 0.4, sub, size=8.9, bold=True, color=col)
    card(s, x0, 5.5, 3.72, 1.28, fill=LIGHT, accent=NAVY)
    text(s, x0 + 0.18, 5.58, 3.35, 0.3, "v2 关键读数与阈值风险", size=10.2, bold=True, color=NAVY)
    text(s, x0 + 0.18, 5.9, 3.42, 0.84,
         f"持仓 {r2['持仓比例'] * 100:.1f}%｜换仓 {int(r2['换仓次数'])} 次（v1 71）｜累计成本 3.3%；AUC {r2['AUC']:.3f}（v1 0.587）。"
         f"阈值敏感：val-WF 选 0.525 → Sharpe {rs['Sharpe']:.3f}；固定 0.5 → {r05['Sharpe']:.3f}。",
         size=8.2, color=INK, line_spacing=1.15)
    footer(s, 14)
    notes(s, "v2 的第一项改进是分类后处理：把全量特征下 Logistic、随机森林、HistGBDT 的上涨概率等权平均，再在静态验证集上用 Balanced Accuracy 选阈值 0.45。测试期 Accuracy 66.9%、Sharpe 0.856、最大回撤 −19.2%、换仓 33 次，均优于 v1。但要说清：AUC 没有提升，且阈值改由验证期 walk-forward 选就会落到 0.525、Sharpe 只剩 0.767；固定 0.5 阈值的集成 Sharpe 也有 0.807。所以集成是稳健改进，阈值增益依赖验证协议。")
    return s


def slide_v2_robust(prs, d):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "04 · v2 改进", "集成稳健、阈值敏感：双口径与稳健性检验",
           "静态验证阈值 0.450 vs 验证期 walk-forward 0.525：同一 full3 集成测试 Sharpe 0.856 vs 0.767")
    picture(s, FIG_DIR / "fig13_v2_threshold_selection.png", 0.58, 1.76, 7.78, 4.96)
    x0 = 8.56
    cards = [
        ("阈值与验证协议", "静态验证 Acc/BAcc → 0.450：测试 66.9% / Sharpe 0.856；val-WF BAcc → 0.525：61.1% / 0.767；固定 0.5：62.6% / 0.807。", BLUE),
        ("双口径（10bp）", "价格/现金0：8.9% / 0.856 / −19.2%；总收益+现金代理：11.1% / 1.051 / −18.9%。会计修正非新 alpha；v1 同口径亦达 1.002、10.0%。", ORANGE),
        ("成本与子区间", "50bp：Sharpe 0.794（v1 0.644），换仓 33 次。2002–2012 Sharpe 0.714（v1 0.605）；2013–2023 0.990（v1 0.944、B&H 0.989）。", AQUA),
        ("统计与拒绝项", "12 月块 bootstrap ΔSharpe +0.062 [−0.090, 0.201]，不显著；分档 36 条均值 0.804，两协议选档不一致 → 不采纳。", RED),
    ]
    for i, (head, body, col) in enumerate(cards):
        yy = 1.76 + i * 1.3
        card(s, x0, yy, 4.2, 1.16, fill=WHITE, accent=col)
        text(s, x0 + 0.18, yy + 0.1, 3.9, 0.32, head, size=11.2, bold=True, color=NAVY)
        text(s, x0 + 0.18, yy + 0.45, 3.94, 0.69, body, size=8.3, color=INK, line_spacing=1.14)
    footer(s, 15)
    notes(s, "这张图解释 v2 最大的不确定性：同一套 full3 集成概率，静态验证的 Balanced Accuracy 选 0.45、测试 Sharpe 0.856；验证期 walk-forward 选 0.525、测试 Sharpe 只有 0.767。阈值绝对水平依赖校准与验证协议，不能只看最好那个数。另一方面，口径修正也很重要：价格现金流口径 8.9%/0.856，总收益+现金代理 11.1%/1.051，但这是把账算对，v1 同口径也到 1.002/10.0%，相对买入持有的 CAGR 优势缩到约 0.35 个百分点。bootstrap 显示 v2 相对 v1 的 Sharpe 提升不显著；分档仓位在集成概率上重选后也不稳定，没有采纳。")
    return s


def slide_v2_regression(prs, d):
    reg = d["v2_reg"].set_index("候选")
    s = blank(prs)
    bg(s, WHITE)
    header(s, "04 · v2 改进", "v2 回归：price_macro 与 Huber 把 WF R² 从 0.027 提到 0.046–0.056",
           "price_macro = 8 价格 + cpi_rz + long_rate_rz + ret1_x_vol12；Huber 稳健损失；验证与测试方向一致")
    picture(s, FIG_DIR / "fig15_v2_regression_candidates.png", 0.58, 1.68, 11.2, 4.75)
    pills = [
        (f"R² {reg.loc['price_macro_Ridge', 'wf_test_R2']:.3f}｜IC_S {reg.loc['price_macro_Ridge', 'wf_test_IC_Spearman']:.3f}", "price_macro·Ridge（v2 推荐）", BLUE),
        (f"R² {reg.loc['full_Huber', 'wf_test_R2']:.3f}｜IC_S {reg.loc['full_Huber', 'wf_test_IC_Spearman']:.3f}", f"全量·Huber｜DA {reg.loc['full_Huber', 'wf_test_DA'] * 100:.1f}%", ORANGE),
        (f"R² {reg.loc['price_macro_Huber', 'wf_test_R2']:.3f}｜IC_S {reg.loc['price_macro_Huber', 'wf_test_IC_Spearman']:.3f}", "price_macro·Huber", AQUA),
        (f"R² {reg.loc['MA1_benchmark', 'wf_test_R2']:.3f}｜IC_S {reg.loc['MA1_benchmark', 'wf_test_IC_Spearman']:.3f}", "MA(1) 理论基准（无拟合）", GRAY),
    ]
    for i, (h, sub, col) in enumerate(pills):
        cx = 0.58 + i * 3.08
        card(s, cx, 6.5, 2.92, 0.52, fill=LIGHT, accent=col, radius=0.09)
        text(s, cx + 0.12, 6.53, 2.7, 0.26, h, size=9.2, bold=True, color=NAVY)
        text(s, cx + 0.12, 6.76, 2.72, 0.24, sub, size=7.8, color=GRAY)
    footer(s, 16)
    notes(s, "v2 的回归改进有两条：一是 price_macro 特征集，在价格核心上加入 CPI 同比的 10 年滚动 z、长利率 10 年滚动 z 和 1 月收益×12 月波动；二是 Huber 稳健回归，降低 1929、1932 这类极端月份的影响。v2 候选池内按验证 RMSE 选出 price_macro Ridge，测试 WF R² 0.049、IC_S 0.186，比 v1 仅价格 Ridge 的 0.027/0.150 明显改善；全量 Huber 与 price_macro Huber 也有 R² 0.046–0.056、IC_S 0.18–0.19。但绝对水平仍低、相对最强基线的 RMSE 差异不显著；MA(1) 基准提醒 1 月动量主要来自月均价平滑。")
    return s


def slide_extension(prs, d):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "05 · 回测与稳健性", "价格扩展段：34 个月中模型未掉队，但样本太小不能外推",
           "2023-10–2026-07｜仅 8 个价格特征｜模型训于 1881-01–2023-06 全主样本")
    picture(s, FIG_DIR / "fig12_price_extension.png", 0.58, 1.74, 11.0, 4.58)
    # 右侧留给图形（图较宽），底部统计条
    pills = [("Accuracy 79.4%", "与永远看涨持平", BLUE),
             ("AUC 0.683", "排序能力尚可", AQUA),
             ("策略 +89.0%", "买入持有 +80.6%", ORANGE),
             ("n = 34", "换仓 5 次｜仅观察", GRAY)]
    for i, (h, sub, col) in enumerate(pills):
        cx = 0.58 + i * 3.08
        card(s, cx, 6.42, 2.92, 0.56, fill=LIGHT, accent=col, radius=0.09)
        text(s, cx + 0.14, 6.46, 1.65, 0.28, h, size=10.0, bold=True, color=NAVY)
        text(s, cx + 1.55, 6.48, 1.3, 0.28, sub, size=7.8, color=GRAY)
    footer(s, 17)
    notes(s, "主样本结束后，只有 SP500 还有值，所以我们只用 8 个价格特征重训一个 HistGBDT，对 2023-10 到 2026-07 的 34 个月做观察。准确率 79.4%，恰好等于永远看涨；AUC 0.683；策略累计 89.0% 对买入持有 80.6%。这一段是强上涨行情、只有 34 个月、换仓 5 次，只能说明模型近期没失效，不能外推。")
    return s


def slide_difficulties(prs):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "06 · 难点与结论", "六个难点：每个都有应对，也都有遗留风险",
           "v2 的经验：稳健改进、阈值敏感与口径修正必须分开说")
    cards = [
        ("01", "0 占位缺失", "0→NaN；主样本限定 1881-01–2023-06；价格扩展段单独观察", "近 3 年基本面无法入模，扩展段仅 34 月", ORANGE),
        ("02", "未来信息泄露与测试复用", "特征只回溯；Scaler 入 Pipeline；验证集选参；按年 walk-forward 截断", "测试期已被 v1 使用；v2 测试结果属探索性证据", BLUE),
        ("03", "基率漂移与类别不平衡", "测试期上涨月占比 65.4%；报告基线、BalancedAcc、AUC、预测上涨比例", "准确率天然难超永远看涨；阈值依赖概率校准", RED),
        ("04", "非平稳与结构变化", "分阶段统计；70/15/15 + 年度重训；full3 集成降低单模型方差", "验证最优≠测试最优；2013–2023 相对 B&H 仅持平", AQUA),
        ("05", "共线性与稳健回归", "L2 正则 + Huber 稳健损失；price_macro 滚动 z；报告 VIF 与置换重要性局限", "系数仍难结构解读；滚动 z 依赖历史分布", RGBColor(0x6A, 0x4C, 0xE2)),
        ("06", "阈值、口径与月均价", "静态验证 0.450 vs val-WF 0.525；价格/总收益双口径；披露自相关 0.274", "阈值敏感；现金为 10Y 代理；总收益修正是会计口径非 alpha", BLUE),
    ]
    for i, (num, head, sol, risk, col) in enumerate(cards):
        cx = 0.58 + (i % 3) * 4.12
        cy = 1.74 + (i // 3) * 2.56
        card(s, cx, cy, 3.98, 2.38, fill=WHITE, accent=col)
        text(s, cx + 0.2, cy + 0.14, 0.6, 0.36, num, size=15, bold=True, color=col)
        text(s, cx + 0.78, cy + 0.14, 3.0, 0.4, head, size=13.0, bold=True, color=NAVY)
        text(s, cx + 0.2, cy + 0.68, 0.95, 0.28, "应对", size=8.8, bold=True, color=BLUE)
        text(s, cx + 0.95, cy + 0.66, 2.88, 0.85, sol, size=8.8, color=INK, line_spacing=1.18)
        line(s, cx + 0.2, cy + 1.58, cx + 3.78, cy + 1.58, color=BORDER, width=0.75)
        text(s, cx + 0.2, cy + 1.69, 0.95, 0.28, "遗留", size=8.8, bold=True, color=ORANGE)
        text(s, cx + 0.95, cy + 1.67, 2.88, 0.58, risk, size=8.5, color=GRAY, line_spacing=1.16)
    footer(s, 18)
    notes(s, "六个难点覆盖数据、方法与经济含义。相比 v1，v2 新增的教训是：集成可以降低模型方差与回撤，但阈值位置对验证协议敏感；总收益与现金计息是口径修正而不是新 alpha；测试期已被 v1 使用过一次，v2 的所有测试结果只能算探索性证据。")
    return s


def slide_conclusions(prs):
    s = blank(prs)
    bg(s, WHITE)
    header(s, "06 · 难点与结论", "结论：v2 温和改善风险调整收益与回归排序；仍非可交易 Alpha",
           "v1 → v2：弱预测力 + 风险控制，进阶为 集成/阈值 + 稳健回归 + 双口径")
    concl = [
        ("01", "预测力", "v1 分类 AUC 0.587、Acc 63.0% < 65.4%；v2 full3@0.45 Acc 66.9%、Sharpe 0.856、MDD −19.2%、换仓 33（v1 71）。但 AUC 0.581，bootstrap CI 含 0。", BLUE),
        ("02", "特征与回归", "短期动量主导，主体来自月均价平滑。price_macro·Ridge WF R² 0.049 / IC_S 0.186（v1 0.027/0.150）；Huber R² 0.046–0.056；绝对水平仍低。", ORANGE),
        ("03", "边界与口径", "阈值依赖验证协议（val-WF 0.525 → Sharpe 0.767）；总收益+计息 Sharpe 1.051 属会计修正，相对 B&H 的 CAGR 优势缩至 +0.35pp；仅教学研究。", AQUA),
    ]
    for i, (num, head, body, col) in enumerate(concl):
        yy = 1.74 + i * 1.44
        card(s, 0.58, yy, 7.45, 1.28, fill=WHITE, accent=col)
        text(s, 0.8, yy + 0.18, 0.62, 0.45, num, size=17, bold=True, color=col)
        text(s, 1.45, yy + 0.14, 2.0, 0.36, head, size=13.5, bold=True, color=NAVY)
        text(s, 1.45, yy + 0.56, 6.35, 0.66, body, size=8.9, color=INK, line_spacing=1.18)
    card(s, 8.35, 1.74, 4.4, 4.2, fill=LIGHT, accent=NAVY)
    text(s, 8.58, 1.86, 4.0, 0.34, "适用范围与下一步", size=13, bold=True, color=NAVY)
    rich_text(s, 8.58, 2.3, 3.95, 3.45, [
        {"text": "适用：教学演示、方法原型、风险管理研究；不适用于实盘交易。", "bullet": True},
        {"text": "嵌套滚动验证重选阈值/α；引入 3m T-bill 与总收益、月末/日频数据。", "bullet": True},
        {"text": "模型平均与多重比较校正；评估成本、容量与执行延迟。", "bullet": True},
        {"text": "把“弱预测力 + 风险控制价值”作为诚实基线继续迭代。", "bullet": True},
    ], size=9.4, space_after=7, bullet_color=ORANGE, line_spacing=1.2)
    card(s, 0.58, 6.06, 12.17, 0.8, fill=NAVY, line_color=NAVY, radius=0.08)
    text(s, 0.82, 6.15, 11.7, 0.62,
         "一句话结论：v2 以 full3 集成 + 验证集阈值把 Accuracy 提到 66.9%、Sharpe 0.856、最大回撤 −19.2%，回归 WF R² 提升到 0.046–0.056；但阈值/样本/口径敏感、统计不显著——是更完整的研究框架，不是可交易策略。",
         size=10.1, bold=True, color=WHITE, line_spacing=1.2)
    footer(s, 19)
    notes(s, "结论回到三个研究问题：v1 的预测力弱、但 long-cash 风险控制价值真实；v2 的 full3 集成 + 验证集阈值把 Accuracy 推到 66.9%、Sharpe 0.856、回撤 −19.2%，但阈值依赖验证协议、bootstrap 不显著；回归端 price_macro 与 Huber 把 WF R² 提升到 0.046–0.056，但绝对水平仍低；总收益与现金计息是口径修正，不是新 alpha。下一步最优先的是嵌套滚动验证、补 3 个月国库券与总收益/日频数据，并做多重比较校正。")
    return s


def slide_closing(prs):
    s = blank(prs)
    bg(s, NAVY)
    rect(s, 0.9, 1.55, 0.85, 0.055, ORANGE)
    text(s, 0.9, 1.7, 6.0, 0.3, "THANK YOU", size=11, bold=True, color=PALE_BLUE)
    text(s, 0.9, 2.15, 7.0, 0.95, "谢谢聆听", size=42, bold=True, color=WHITE)
    text(s, 0.9, 3.12, 6.0, 0.55, "Q & A", size=22, bold=True, color=RGBColor(0x9D, 0xC8, 0xF7))
    line(s, 0.9, 4.02, 6.6, 4.02, color=RGBColor(0x2E, 0x5A, 0x94), width=1)
    text(s, 0.9, 4.22, 6.4, 0.8, [
        {"text": "汇报人：____________　|　2026 年 12 月", "size": 12, "color": RGBColor(0xD5, 0xDF, 0xEF)},
        {"text": "美股月度行情预测 v2 · 基于百年月度数据的特征工程、机器学习与滚动回测", "size": 10, "color": PALE_BLUE},
    ], line_spacing=1.5)
    card(s, 8.1, 2.05, 4.35, 3.35, fill=NAVY2, line_color=RGBColor(0x1E, 0x4B, 0x85), radius=0.05)
    text(s, 8.38, 2.25, 3.8, 0.3, "TAKE-AWAYS", size=9.5, bold=True, color=PALE_BLUE)
    rich_text(s, 8.38, 2.72, 3.82, 2.75, [
        {"text": "v2 分类：full3 + 阈值 0.450 → Acc 66.9%、Sharpe 0.856、MDD −19.2%。", "bullet": True},
        {"text": "v2 回归：price_macro / Huber → WF R² 0.046–0.056、IC_S 0.18–0.19。", "bullet": True},
        {"text": "阈值敏感：val-WF 选 0.525 → Sharpe 0.767；bootstrap 不显著。", "bullet": True},
        {"text": "边界清楚：月均价/无股息/现金代理/测试复用；仅供教学研究。", "bullet": True},
    ], size=9.8, color=RGBColor(0xDC, 0xE6, 0xF5), bullet_color=ORANGE, space_after=8, line_spacing=1.22)
    text(s, 0.9, 6.7, 11.8, 0.3, "本汇报仅供课程教学与研究使用，不构成任何投资建议。", size=9, color=PALE_BLUE)
    notes(s, "汇报到此结束，谢谢大家。欢迎就数据口径、特征构造、滚动验证、阈值与口径修正提问。再次说明：全部结果仅供教学研究，不构成投资建议。")
    return s


def export_pdf(pptx_path, pdf_path):
    import win32com.client
    ppt = win32com.client.DispatchEx("PowerPoint.Application")
    try:
        pres = ppt.Presentations.Open(os.path.abspath(str(pptx_path)), WithWindow=False)
        pres.SaveAs(os.path.abspath(str(pdf_path)), 32)  # ppSaveAsPDF
        info = {"slides": pres.Slides.Count}
        pres.Close()
        return info
    finally:
        ppt.Quit()


def build():
    d = load_data()
    prs = new_deck()
    slide_cover(prs, d)
    slide_agenda(prs)
    slide_background(prs)
    slide_data(prs, d)
    slide_trend(prs, d)
    slide_returns(prs, d)
    slide_workflow(prs)
    slide_features(prs)
    slide_models(prs)
    slide_results(prs, d)
    slide_importance(prs, d)
    slide_backtest(prs, d)
    slide_robustness(prs, d)
    slide_v2_ensemble(prs, d)
    slide_v2_robust(prs, d)
    slide_v2_regression(prs, d)
    slide_extension(prs, d)
    slide_difficulties(prs)
    slide_conclusions(prs)
    slide_closing(prs)
    prs.core_properties.title = "美股月度行情预测项目汇报"
    prs.core_properties.author = "项目组"
    prs.core_properties.subject = "课程项目汇报"
    prs.save(str(OUT_PPTX))
    print("PPT 保存：", OUT_PPTX, "页数：", len(prs.slides))
    pdf_path = ROOT / "outputs" / "美股月度行情预测_项目汇报.pdf"
    info = export_pdf(OUT_PPTX, pdf_path)
    print("PPT PDF 导出：", pdf_path, info)
    return OUT_PPTX


if __name__ == "__main__":
    build()
