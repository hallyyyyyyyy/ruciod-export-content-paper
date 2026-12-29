# -*- coding: utf-8 -*-
"""05_panel_transmission.py —— 出口内容暴露与实际出口增长的基准回归（OLS / Bartik-IV）。

模型（2000—2023，37部门，N=888）：
    gw_it = α_i + γ_t + β (sE_{i,t-1} × gE_t) + δ' X_{i,t-1} + ε_it
工具变量（Bartik 移动份额）：
    Z_it = sE_{i,1995–1998} × gE_t
其中 gE_t 为中国实际出口增长率（统一用 GDP 平减指数折算）。
控制变量：滞后多玛权重、后向关联、前向关联；标准误按部门聚类。
"""
import numpy as np
import pandas as pd

from config import OUT_TABLES, SAMPLE_START, get_logger
from iv_utils import ols_fe, first_stage, iv2sls_fe
from panel_builder import build_analysis_panel

log = get_logger("05_panel_transmission")
CTRL = ["domar_lag", "backward_lag", "forward_lag"]


def main():
    d = build_analysis_panel()
    q = d[d.year >= SAMPLE_START].copy()

    specs = [
        ("(1) OLS", "XE", "ZE", "ols"),
        ("(2) 2SLS：实际出口增长", "XE", "ZE", "iv"),
        ("(3) 2SLS：AR(1)出口冲击", "XE_res", "ZE_res", "iv"),
        ("(4) 2SLS：直接出口依赖", "XE_dir", "ZE_dir", "iv"),
    ]
    rows = []
    for name, x, z, kind in specs:
        if kind == "ols":
            r = ols_fe(q, "gw", x, CTRL)
            rows.append({"spec": name, "x": x, "z": z, "coef": r["coef"], "se": r["se"],
                         "t": r["t"], "fs_pi": np.nan, "fs_se": np.nan, "fs_F": np.nan,
                         "n": r["n"], "r2": r["r2"],
                         "domar_lag": r["params"]["domar_lag"], "domar_se": r["bse"]["domar_lag"],
                         "backward_lag": r["params"]["backward_lag"], "backward_se": r["bse"]["backward_lag"],
                         "forward_lag": r["params"]["forward_lag"], "forward_se": r["bse"]["forward_lag"]})
            log.info(f"{name:<26s} β={r['coef']:.3f} (SE {r['se']:.3f}, t {r['t']:.2f}), N={r['n']}")
        else:
            fs = first_stage(q, x, z, CTRL)
            iv = iv2sls_fe(q, "gw", x, z, CTRL)
            rows.append({"spec": name, "x": x, "z": z, "coef": iv["coef"], "se": iv["se"],
                         "t": iv["t"], "fs_pi": fs["coef"], "fs_se": fs["se"], "fs_F": fs["F"],
                         "n": iv["n"], "r2": np.nan,
                         "domar_lag": iv["params"]["domar_lag"][0], "domar_se": iv["params"]["domar_lag"][1],
                         "backward_lag": iv["params"]["backward_lag"][0], "backward_se": iv["params"]["backward_lag"][1],
                         "forward_lag": iv["params"]["forward_lag"][0], "forward_se": iv["params"]["forward_lag"][1]})
            log.info(f"{name:<26s} β={iv['coef']:.3f} (SE {iv['se']:.3f}, t {iv['t']:.2f}); "
                     f"FS π={fs['coef']:.3f} (t {fs['t']:.2f}, F {fs['F']:.1f}), N={iv['n']}")

    tab = pd.DataFrame(rows)
    tab.to_csv(OUT_TABLES / "table4_baseline_iv.csv", index=False, encoding="utf-8-sig")

    # 经济显著性（以基准 2SLS 第(2)列为准）
    b = tab.loc[tab.spec.str.contains("2SLS：实际"), "coef"].iloc[0]
    sd_e = q.dropna(subset=["sE_lag"]).sE_lag.std()
    sd_g = q.gE.std()
    mean_gw = q.gw.mean()
    econ = b * sd_e * sd_g
    pd.DataFrame([{"coef": b, "sd_sE_lag": sd_e, "sd_gE": sd_g, "econ_effect_1sd": econ,
                   "mean_gw": mean_gw, "share_of_mean": econ / mean_gw,
                   "fs_F": tab.loc[tab.spec.str.contains("2SLS：实际"), "fs_F"].iloc[0],
                   "n": int(tab.loc[tab.spec.str.contains("2SLS：实际"), "n"].iloc[0]),
                   "mean_sE_lag": q.sE_lag.mean(), "sd_gw": q.gw.std()}]).to_csv(
        OUT_TABLES / "table4_econ_significance.csv", index=False, encoding="utf-8-sig")
    log.info(f"经济显著性：1SD(sE)×1SD(gE)×β = {econ:.4f}（约 {econ/mean_gw*100:.0f}% 的 gw 均值 {mean_gw:.3f}）；"
             f"sd_sE_lag={sd_e:.3f}, sd_gE={sd_g:.3f}")
    log.info("05_panel_transmission 完成")


if __name__ == "__main__":
    main()
