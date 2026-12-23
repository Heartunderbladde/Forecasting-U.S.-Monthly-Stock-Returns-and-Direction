"""项目全局配置：路径、随机种子、切分比例、特征定义与配色。

所有常量集中在此，保证脚本、Notebook 与文档口径一致。
"""
from pathlib import Path

# ---------- 路径 ----------
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
RAW_CSV = ROOT / "美股百年每月行情数据集.csv"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
RES_DIR = OUT_DIR / "results"

# ---------- 可复现性 ----------
SEED = 42

# ---------- 样本与时间切分 ----------
SAMPLE_START = "1881-01-01"      # PE10 需十年盈利历史，1881-01 起可用
SAMPLE_END = "2023-06-01"        # Dividend / Earnings 最晚到 2023-06
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
# 剩余 15% 为测试集；实际日期边界由 split_sample 计算并写入结果表
PRICE_EXT_START = "2023-10-01"   # 价格扩展段起点（宏观字段已缺失）
PRICE_EXT_END = "2026-08-01"     # 价格扩展段数据末月（最后 1 月无下一期标签）

# ---------- 回测参数 ----------
SWITCH_COST = 0.001              # 单边换仓成本 10bp
COST_GRID = [0.0, 0.0005, 0.001, 0.002, 0.005]  # 成本敏感性：0/5/10/20/50bp

# ---------- 原始字段 ----------
RAW_COLS = [
    "SP500", "Dividend", "Earnings", "Consumer Price Index",
    "Long Interest Rate", "Real Price", "Real Dividend", "Real Earnings", "PE10",
]

# ---------- 特征分组（共 18 个） ----------
FEATURE_GROUPS = {
    "price": [
        "ret_1m", "ret_3m", "ret_6m", "ret_12m",
        "vol_6m", "vol_12m", "ma_gap_12m", "drawdown_12m",
    ],
    "valuation": ["pe10", "pe10_z", "earnings_yield", "dividend_yield"],
    "macro": ["long_rate", "real_rate", "cpi_yoy"],
    "fundamental": ["earnings_yoy", "real_earnings_yoy", "real_dividend_yoy"],
}

# ---------- 三档消融特征集 ----------
FEATURE_SETS = {
    "price": FEATURE_GROUPS["price"],
    "price_val": FEATURE_GROUPS["price"] + FEATURE_GROUPS["valuation"],
    "full": (
        FEATURE_GROUPS["price"] + FEATURE_GROUPS["valuation"]
        + FEATURE_GROUPS["macro"] + FEATURE_GROUPS["fundamental"]
    ),
}

FEATURE_SET_LABELS = {
    "price": "仅价格 (8)",
    "price_val": "价格+估值 (12)",
    "full": "全量 (18)",
    "none": "基线",
}

FEATURE_LABELS = {
    "ret_1m": "1月收益",
    "ret_3m": "3月收益",
    "ret_6m": "6月收益",
    "ret_12m": "12月收益",
    "vol_6m": "6月波动率",
    "vol_12m": "12月波动率",
    "ma_gap_12m": "12月均线偏离",
    "drawdown_12m": "12月回撤",
    "pe10": "PE10",
    "pe10_z": "PE10扩展z分数",
    "earnings_yield": "盈利收益率(1/PE10)",
    "dividend_yield": "股息率",
    "long_rate": "10年期长利率",
    "real_rate": "实际利率",
    "cpi_yoy": "CPI同比",
    "earnings_yoy": "盈利同比",
    "real_earnings_yoy": "实际盈利同比",
    "real_dividend_yoy": "实际股息同比",
}

FEATURE_DESCRIPTIONS = {
    "ret_1m": "ln(P_t / P_{t-1})，近 1 月对数价格收益",
    "ret_3m": "ln(P_t / P_{t-3})，近 3 月对数价格收益",
    "ret_6m": "ln(P_t / P_{t-6})，近 6 月对数价格收益",
    "ret_12m": "ln(P_t / P_{t-12})，近 12 月对数价格收益",
    "vol_6m": "近 6 月月度对数收益标准差，年化（×√12）",
    "vol_12m": "近 12 月月度对数收益标准差，年化（×√12）",
    "ma_gap_12m": "ln(P_t / 近 12 月均线)，价格对均线的偏离",
    "drawdown_12m": "ln(P_t / 近 12 月最高价)，距 12 月高点的回撤（≤0）",
    "pe10": "周期调整市盈率（Shiller PE10）",
    "pe10_z": "(PE10_t − 截至 t 的扩展均值) / 截至 t 的扩展标准差；预热期取 0",
    "earnings_yield": "1 / PE10，周期调整盈利收益率",
    "dividend_yield": "Dividend_t / SP500_t，滚动 12 月股息率",
    "long_rate": "Long Interest Rate，10 年期国债收益率（%）",
    "real_rate": "长利率 − CPI 同比（百分点）",
    "cpi_yoy": "(CPI_t / CPI_{t-12} − 1) × 100，同比通胀（%）",
    "earnings_yoy": "(Earnings_t / Earnings_{t-12} − 1) × 100，名义盈利同比（%）",
    "real_earnings_yoy": "(Real Earnings_t / Real Earnings_{t-12} − 1) × 100，实际盈利同比（%）",
    "real_dividend_yoy": "(Real Dividend_t / Real Dividend_{t-12} − 1) × 100，实际股息同比（%）",
}

# ---------- 数据分层描述（用于报告分段统计） ----------
ERAS = [
    ("1871–1913", "1871-01-01", "1913-12-01", "金本位与工业扩张"),
    ("1914–1945", "1914-01-01", "1945-12-01", "两次大战与大萧条"),
    ("1946–1979", "1946-01-01", "1979-12-01", "战后繁荣与滞胀"),
    ("1980–1999", "1980-01-01", "1999-12-01", "大缓和与长牛"),
    ("2000–2023", "2000-01-01", "2023-06-01", "互联网泡沫至疫情后"),
]

# ---------- 图表配色（dataviz 默认调色板，浅色底已验证） ----------
PALETTE = {
    "blue": "#257de0",
    "orange": "#f47230",
    "aqua": "#00b894",
    "yellow": "#f2a600",
    "magenta": "#ee7fac",
    "green": "#008a17",
    "violet": "#6a4ce2",
    "red": "#ec4647",
    "ink": "#191919",
    "ink2": "#666666",
    "grid": "#e7e7e7",
    "axis": "#c2c2c2",
    "surface": "#ffffff",
    "neutral": "#efefef",
}
SERIES = [PALETTE["blue"], PALETTE["orange"], PALETTE["aqua"], PALETTE["yellow"],
          PALETTE["magenta"], PALETTE["green"], PALETTE["violet"], PALETTE["red"]]
