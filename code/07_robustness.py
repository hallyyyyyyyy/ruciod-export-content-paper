# -*- coding: utf-8 -*-
"""07_robustness.py —— 基准出口传导结果的稳健性检验（表6）。"""
import numpy as np
import pandas as pd

from config import OUT_TABLES, SAMPLE_START, get_logger
from iv_utils import iv2sls_fe, first_stage
from panel_builder import build_analysis_panel

log = get_logger("07_robustness")
CTRL = ["domar_lag", "backward_lag", "forward_lag"]


def main():
    d = build_analysis_panel()
    q = d[d.year >= SAMPLE_START].copy()

    specs = [
        ("(1) 基准2SLS", q, "XE", "ZE", "基准：网络出口内容暴露×实际出口增长，基期1995—1998"),
        ("(2) 直接出口依赖", q, "XE_dir", "ZE_dir", "以 EX/GO 滞后项替代 sE，基期同为1995—1998"),
        ("(3) 基期1981年", q, "XE_b81", "ZE_b81", "工具变量基期改为1981年"),
        ("(4) 基期2000—2004", q, "XE_b0004", "ZE_b0004", "工具变量基期改为2000—2004"),
        ("(5) AR(1)出口冲击", q, "XE_res", "ZE_res", "冲击改为实际出口增长对AR(1)的残差"),
        ("(6) 5年移动平均周期", q, "XE_ma", "ZE_ma", "冲击改为实际出口增长对5年移动平均的偏离"),
        ("(7) 剔除2008—2009", q[~q.year.isin([2008, 2009])], "XE", "ZE", "剔除全球金融危机两年"),
        ("(8) 剔除2020—2022", q[~q.year.isin([2020, 2021, 2022])], "XE", "ZE", "剔除疫情三年"),
        ("(9) 2000—2019", q[q.year <= 2019], "XE", "ZE", "剔除疫情及以后"),
        ("(10) 间接暴露部分", q, "XE_ind", "ZE_ind", "sEind=max(sE-dE,0)，仅间接出口内容"),
    ]
    rows = []
    for name, df, x, z, note in specs:
        fs = first_stage(df, x, z, CTRL)
        iv = iv2sls_fe(df, "gw", x, z, CTRL)
        rows.append({"spec": name, "x": x, "z": z, "coef": iv["coef"], "se": iv["se"],
                     "t": iv["t"], "fs_pi": fs["coef"], "fs_t": fs["t"], "fs_F": fs["F"],
                     "n": iv["n"], "note": note})
        log.info(f"{name:<18s} β={iv['coef']:.3f} (SE {iv['se']:.3f}, t {iv['t']:.2f}); "
                 f"π={fs['coef']:.3f} (t {fs['t']:.2f}, F {fs['F']:.0f}); N={iv['n']}")
    pd.DataFrame(rows).to_csv(OUT_TABLES / "table6_robustness.csv", index=False, encoding="utf-8-sig")
    log.info("07_robustness 完成")


if __name__ == "__main__":
    main()
