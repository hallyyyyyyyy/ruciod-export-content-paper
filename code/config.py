# -*- coding: utf-8 -*-
"""全局配置：路径、常数、日志工具。
所有脚本均从本文件读取路径，保证“从原始数据开始”可一键复现：
    python code/run_all.py
"""
from pathlib import Path
import logging
import sys

CODE_DIR = Path(__file__).resolve().parent          # .../code
PKG_ROOT = CODE_DIR.parent                          # .../论文交付包_新论题
DATA_RAW = PKG_ROOT / "data" / "raw"
DATA_DERIVED = PKG_ROOT / "data" / "derived"
OUT_TABLES = CODE_DIR / "output" / "tables"
OUT_FIGS = CODE_DIR / "output" / "figures"
OUT_LOGS = CODE_DIR / "output" / "logs"

RAW_IO_XLSX = DATA_RAW / "RUCioD_1981-2023_V2.0.xlsx"
DEFLATOR_CSV = DATA_RAW / "deflator_wb_chn.csv"

for _p in (DATA_DERIVED, OUT_TABLES, OUT_FIGS, OUT_LOGS):
    _p.mkdir(parents=True, exist_ok=True)

N_SECTORS = 37
YEAR_MIN, YEAR_MAX = 1981, 2023
WINSOR_PCT = (0.01, 0.99)

# ---- 新论题样本口径
SAMPLE_START = 2000              # 基准面板/IV/DID 起始年（出口内容暴露滞后项与2008窗口均覆盖）
PRE_EXPOSURE_YEARS = (2000, 2007)   # 2008 再平衡 DID 的基期暴露窗口
IV_BASE_YEARS = (1995, 1998)        # Bartik 工具变量的基期暴露窗口（先于入世与样本期）
BASE_1981 = 1981

SEED = 20240101
N_SVAR_DRAWS = 2000
SVAR_LAGS = 2
SVAR_HORIZON = 8

# 部门分组（RUCioD 37 部门代码）
SECTOR_GROUPS = {
    "建筑房地产": [27, 33],
    "装备电子": [16, 17, 18, 19, 20, 21],
}

# 代表部门（用于作图与案例）
REP_SECTORS = {
    1: "农林牧渔", 7: "纺织", 14: "金属冶炼", 16: "通用设备",
    20: "通信电子", 27: "建筑", 31: "信息软件服务", 33: "房地产",
}


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(OUT_LOGS / f"{name}.log", mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger
