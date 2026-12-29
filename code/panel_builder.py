# -*- coding: utf-8 -*-
"""panel_builder.py —— 组装分析面板（部门×年），供 04/05/06/07 及绘图共用。"""
import numpy as np
import pandas as pd

from config import (DATA_DERIVED, SAMPLE_START, PRE_EXPOSURE_YEARS, IV_BASE_YEARS, BASE_1981)


def _avg_exposure(ex, col, lo, hi, newname):
    s = ex[ex.year.between(lo, hi)].groupby("sector")[col].mean().rename(newname)
    return s


def build_analysis_panel():
    pn = pd.read_csv(DATA_DERIVED / "panel_network.csv").sort_values(["sector", "year"])
    ex = pd.read_csv(DATA_DERIVED / "02_final_demand_exposure.csv").sort_values(["sector", "year"])
    cd = pd.read_csv(DATA_DERIVED / "02_country_demand.csv")

    d = ex.merge(pn[["year", "sector", "gw", "g", "domar", "backward", "forward",
                     "leontief_diag", "va", "go"]], on=["year", "sector"], how="left")

    # 滞后一期暴露与网络指标
    for c in ["sC", "sI", "sE", "dE", "sEind"]:
        d[c + "_lag"] = d.groupby("sector")[c].shift(1)
    for c in ["domar", "backward", "forward"]:
        d[c + "_lag"] = d.groupby("sector")[c].shift(1)

    # 基期暴露（用于 Bartik 工具变量与 DID）
    d = d.merge(_avg_exposure(ex, "sE", *IV_BASE_YEARS, "sE_b9598"), on="sector", how="left")
    d = d.merge(_avg_exposure(ex, "sE", 2000, 2004, "sE_b0004"), on="sector", how="left")
    d = d.merge(_avg_exposure(ex, "sE", BASE_1981, BASE_1981, "sE_b81"), on="sector", how="left")
    d = d.merge(_avg_exposure(ex, "dE", *IV_BASE_YEARS, "dE_b9598"), on="sector", how="left")
    d = d.merge(_avg_exposure(ex, "sC", *IV_BASE_YEARS, "sC_b9598"), on="sector", how="left")
    d = d.merge(_avg_exposure(ex, "sEind", *IV_BASE_YEARS, "sEind_b9598"), on="sector", how="left")
    d = d.merge(_avg_exposure(ex, "sE", *PRE_EXPOSURE_YEARS, "Epre"), on="sector", how="left")
    d = d.merge(_avg_exposure(ex, "sC", *PRE_EXPOSURE_YEARS, "Cpre"), on="sector", how="left")

    # 国家层面最终需求序列
    d = d.merge(cd[["year", "gC", "gI", "gE", "resC", "resI", "resE", "EXma"]], on="year", how="left")

    # 交互项：基准（网络出口内容暴露 × 实际出口增长）
    d["XE"] = d.sE_lag * d.gE
    d["ZE"] = d.sE_b9598 * d.gE
    d["XE_res"] = d.sE_lag * d.resE
    d["ZE_res"] = d.sE_b9598 * d.resE
    d["XE_dir"] = d.dE_lag * d.gE
    d["ZE_dir"] = d.dE_b9598 * d.gE
    d["XE_ind"] = d.sEind_lag * d.gE
    d["ZE_ind"] = d.sEind_b9598 * d.gE
    d["XE_b0004"] = d.sE_lag * d.gE
    d["ZE_b0004"] = d.sE_b0004 * d.gE
    d["XE_b81"] = d.sE_lag * d.gE
    d["ZE_b81"] = d.sE_b81 * d.gE
    d["XE_ma"] = d.sE_lag * d.EXma
    d["ZE_ma"] = d.sE_b9598 * d.EXma
    # 消费暴露交互（用于联合检验与对照）
    d["XC"] = d.sC_lag * d.gC
    d["ZC"] = d.sC_b9598 * d.gC
    # DID 交互
    d["post"] = (d.year >= 2008).astype(float)
    d["Epost"] = d.Epre * d.post
    d["Cpost"] = d.Cpre * d.post
    d["trend"] = d.year - 2000
    d["Etrend"] = d.Epre * d.trend
    d["Ctrend"] = d.Cpre * d.trend
    return d


if __name__ == "__main__":
    from config import get_logger
    log = get_logger("panel_builder")
    d = build_analysis_panel()
    log.info(f"分析面板 {d.shape}，年份 {int(d.year.min())}–{int(d.year.max())}，部门 {d.sector.nunique()}")
    log.info(f"2000–2023 样本 N={len(d[d.year >= SAMPLE_START])}")
