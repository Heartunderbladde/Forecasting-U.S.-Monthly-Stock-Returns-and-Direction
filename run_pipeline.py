"""一键复现脚本：在项目根目录运行 `python run_pipeline.py`。"""
import os
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd  # noqa: F401  (提前加载，避免字体缓存抖动)
from src.pipeline import run_all
from src.v2_pipeline import run_v2

if __name__ == "__main__":
    result = run_all(verbose=True)
    v2 = run_v2(verbose=True)
