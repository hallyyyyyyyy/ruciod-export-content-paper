# -*- coding: utf-8 -*-
"""06_rebalancing_did.py —— 2008 年需求再平衡的连续处理 DID、事件研究与跨部门长差分。

设定（2000—2023，N=888）：
    gw_it = α_i + γ_t + β_E (Epre_i × Post2008_t) + β_C (Cpre_i × Post2008_t)
            + δ' X_{i,t-1} + ε_it
Epre_i、Cpre_i 为部门 2000—2007 年平均出口/消费内容暴露；Post2008_t = 1{t≥2008}。
另报告：事件研究（以2007为基期，同时控制 Cpre 的年度交互）、37部门长差分（2008—2023 均值减
2000—2007 均值，控制前期增长率）。
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from config import OUT_TABLES, SAMPLE_START, get_logger
from iv_utils import ols_fe
from panel_builder import build_analysis_panel

log = get_logger("06_rebalancing_did")
C1 = ["domar_lag", "backward_lag"]
C2 = C1 + ["forward_lag"]


def main():
    d = build_analysis_panel()
    s = d[d.year >= SAMPLE_START].dropna(
        subset=["gw", "Epost", "Cpost", "domar_lag", "backward_lag", "forward_lag"]).copy()

    def add_sector_trends(x):
        x = x.copy()
        tt = x.year - 2000
        for sec in sorted(x.sector.unique()):
            x[f"setr{sec}"] = tt * (x.sector == sec).astype(float)
        return x, [f"setr{sec}" for sec in sorted(x.sector.unique())]

    s_tr, setr_cols = add_sector_trends(s)

    specs = [
        ("(1) 基准DID", s, ["Epost", "Cpost"], C1),
        ("(2) 加入前向关联", s, ["Epost", "Cpost"], C2),
        ("(3) 部门线性趋势", s_tr, ["Epost", "Cpost"], C1 + setr_cols),
        ("(4) 暴露×线性趋势", s, ["Epost", "Cpost", "Etrend", "Ctrend"], C2),
        ("(5) 剔除2020—2022", s[~s.year.isin([2020, 2021, 2022])], ["Epost", "Cpost"], C1),
        ("(6) 2000—2019", s[s.year <= 2019], ["Epost", "Cpost"], C1),
    ]
    rows = []
    for name, df, xs, ctrl in specs:
        r = ols_fe(df, "gw", xs, ctrl)
        rows.append({
            "spec": name, "Epost": r["params"]["Epost"], "E_se": r["bse"]["Epost"],
            "E_t": r["tvalues"]["Epost"], "Cpost": r["params"]["Cpost"],
            "C_se": r["bse"]["Cpost"], "C_t": r["tvalues"]["Cpost"],
            "Etrend": r["params"].get("Etrend", np.nan), "Etrend_se": r["bse"].get("Etrend", np.nan),
            "Ctrend": r["params"].get("Ctrend", np.nan), "Ctrend_se": r["bse"].get("Ctrend", np.nan),
            "n": r["n"], "r2": r["r2"]})
        log.info(f"{name:<18s} N={r['n']:4d} E={r['params']['Epost']:.3f} ({r['bse']['Epost']:.3f}, t {r['tvalues']['Epost']:.2f}) "
                 f"C={r['params']['Cpost']:.3f} ({r['bse']['Cpost']:.3f}, t {r['tvalues']['Cpost']:.2f})")
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT_TABLES / "table5_did.csv", index=False, encoding="utf-8-sig")

    # ---------------- 事件研究（基准年 2007；同时控制 Cpre 的年度交互）
    ss = s.copy()
    years = list(range(2000, 2024))
    exs, cxs = [], []
    for y in years:
        if y == 2007:
            continue
        ss[f"E_{y}"] = ss.Epre * (ss.year == y)
        ss[f"C_{y}"] = ss.Cpre * (ss.year == y)
        exs.append(f"E_{y}")
        cxs.append(f"C_{y}")
    r = ols_fe(ss, "gw", exs + cxs, C2)
    ev = pd.DataFrame([{"year": y, "E_coef": r["params"][f"E_{y}"], "E_se": r["bse"][f"E_{y}"],
                        "E_t": r["tvalues"][f"E_{y}"], "C_coef": r["params"][f"C_{y}"],
                        "C_se": r["bse"][f"C_{y}"], "C_t": r["tvalues"][f"C_{y}"]}
                       for y in years if y != 2007])
    ev.to_csv(OUT_TABLES / "table5c_event_study.csv", index=False, encoding="utf-8-sig")
    # 2007 基准点（系数=0）
    ev_full = pd.concat([ev, pd.DataFrame([{"year": 2007, "E_coef": 0.0, "E_se": 0.0, "E_t": np.nan,
                                            "C_coef": 0.0, "C_se": 0.0, "C_t": np.nan}])]).sort_values("year")
    ev_full.to_csv(OUT_TABLES / "table5c_event_study_full.csv", index=False, encoding="utf-8-sig")

    # 前期线性趋势与联合检验（2000—2006 vs 2007）
    sp = s[s.year <= 2007].copy()
    sp["tt"] = sp.year - 2000
    sp["Etr"] = sp.Epre * sp.tt
    sp["Ctr"] = sp.Cpre * sp.tt
    rp = ols_fe(sp, "gw", ["Etr", "Ctr"], C2)
    log.info(f"2000—2007 线性前置趋势：Etr={rp['params']['Etr']:.3f} (SE {rp['bse']['Etr']:.3f}, t {rp['tvalues']['Etr']:.2f}); "
             f"Ctr={rp['params']['Ctr']:.3f} (t {rp['tvalues']['Ctr']:.2f})")
    pre_names = [f"E_{y}" for y in range(2000, 2007)]
    R = np.zeros((len(pre_names), len(r["params"])))
    idx = {n: i for i, n in enumerate(r["params"].index)}
    for k_, n in enumerate(pre_names):
        R[k_, idx[n]] = 1
    w = r["res"].wald_test(R, scalar=True)
    log.info(f"事件研究前期系数联合检验：F={float(w.statistic):.2f}, p={float(w.pvalue):.3f}")

    # ---------------- 37 部门长差分（2008—2023 均值 - 2000—2007 均值）
    gpre = s[s.year <= 2007].groupby("sector").gw.mean().rename("gpre")
    gpost = s[s.year >= 2008].groupby("sector").gw.mean().rename("gpost")
    X = pd.DataFrame({"Epre": s.groupby("sector").Epre.first(),
                      "Cpre": s.groupby("sector").Cpre.first(),
                      "domar07": d[d.year == 2007].set_index("sector").domar,
                      "gpre": gpre, "gpost": gpost}).dropna()
    X["dg"] = X.gpost - X.gpre
    rows = []
    for name, xs in [("(7) 长差分：仅暴露", ["Epre", "Cpre"]),
                     ("(8) 长差分：+前期增长", ["Epre", "Cpre", "gpre"])]:
        rr = sm.OLS(X.dg, sm.add_constant(X[xs])).fit(cov_type="HC1")
        rows.append({"spec": name, "Epre": rr.params["Epre"], "E_se": rr.bse["Epre"],
                     "E_t": rr.tvalues["Epre"], "Cpre": rr.params["Cpre"],
                     "C_se": rr.bse["Cpre"], "C_t": rr.tvalues["Cpre"],
                     "gpre": rr.params.get("gpre", np.nan), "gpre_se": rr.bse.get("gpre", np.nan),
                     "n": int(len(X)), "r2": rr.rsquared})
        log.info(f"{name:<20s} N={len(X)} Epre={rr.params['Epre']:.3f} ({rr.bse['Epre']:.3f}, t {rr.tvalues['Epre']:.2f}) "
                 f"Cpre={rr.params['Cpre']:.3f} ({rr.bse['Cpre']:.3f}, t {rr.tvalues['Cpre']:.2f})")
    ld = pd.DataFrame(rows)
    ld.to_csv(OUT_TABLES / "table5b_longdiff.csv", index=False, encoding="utf-8-sig")

    log.info("06_rebalancing_did 完成")


if __name__ == "__main__":
    main()
