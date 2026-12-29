# -*- coding: utf-8 -*-
"""03_final_demand_content.py —— 最终需求归属份额（消费/投资/出口内容暴露）与国家需求序列。

核心思想：投入产出开放模型 x = L f。把最终需求按用途拆为消费（TC）、资本形成（GCF 正部）、
出口（EX），则 L f^k 给出各部门为满足第 k 类最终需求而发生的总产出（含直接与间接）。
部门 i 的“第 k 类最终需求归属份额”为：
    s^k_{it} = (L_t f^k_t)_i / Σ_m (L_t f^m_t)_i ,  k ∈ {C, I, E}
份额逐年随生产网络与最终需求结构变化，满足 sC+sI+sE=1。
注：RUCioD 仅提供部门进口列而无可用的进口使用矩阵，故按“毛最终需求”口径计算，即不剔除
进口中间投入的含量，度量的是“生产对某类最终需求的依赖（总产出内容）”，在文中明确说明。

输出：
  data/derived/02_final_demand_exposure.csv  部门×年：sC,sI,sE,dE,sEind
  data/derived/02_country_demand.csv          年度：名义/实际最终需求、增长率、AR(1)残差
  data/derived/02_demand_composition.csv      年度：最终需求结构（消费/投资/出口占比）
  data/derived/02_network_facts.csv           年度：加权平均暴露等网络事实
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from config import DATA_DERIVED, N_SECTORS, get_logger

log = get_logger("03_final_demand")


def main():
    panel = pd.read_csv(DATA_DERIVED / "01_io_panel.csv")
    zl = pd.read_csv(DATA_DERIVED / "01_Z_long.csv")
    years = sorted(panel.year.unique())

    rows = []
    for y in years:
        p = panel[panel.year == y].sort_values("sector").reset_index(drop=True)
        z = zl[zl.year == y].pivot(index="i", columns="j", values="z").sort_index().sort_index(axis=1).values
        assert z.shape == (N_SECTORS, N_SECTORS)
        go = p.GO.values.astype(float)
        A = z / go[None, :]
        L = np.linalg.inv(np.eye(N_SECTORS) - A)
        fC = p.TC.values.astype(float)
        fI = np.clip(p.GCF.values.astype(float), 0, None)   # 个别部门存货变动为负，取正部以保持份额可解释
        fE = p.EX.values.astype(float)
        xC, xI, xE = L @ fC, L @ fI, L @ fE
        tot = xC + xI + xE
        tot = np.where(tot <= 0, np.nan, tot)
        for i in range(N_SECTORS):
            rows.append({
                "year": y, "sector": p.sector[i], "name": p.name[i],
                "xCS": xC[i], "xIS": xI[i], "xES": xE[i],
                "sC": xC[i] / tot[i], "sI": xI[i] / tot[i], "sE": xE[i] / tot[i],
                "dE": p.EX[i] / go[i] if go[i] > 0 else np.nan,
            })

    ex = pd.DataFrame(rows)
    ex["sEind"] = np.maximum(ex.sE - ex.dE, 0.0)
    ex.to_csv(DATA_DERIVED / "02_final_demand_exposure.csv", index=False, encoding="utf-8-sig")

    agg = panel.groupby("year").agg(
        GO=("GO", "sum"), VA=("VA", "sum"), TC=("TC", "sum"),
        GCF=("GCF", "sum"), EX=("EX", "sum"), IM=("IM", "sum"),
        TFU=("TFU", "sum")).reset_index().sort_values("year")
    agg["share_C"] = agg.TC / agg.TFU
    agg["share_I"] = agg.GCF / agg.TFU
    agg["share_E"] = agg.EX / agg.TFU
    agg.to_csv(DATA_DERIVED / "02_demand_composition.csv", index=False, encoding="utf-8-sig")

    facts = ex.groupby("year").apply(
        lambda d: pd.Series({
            "mean_sC": d.sC.mean(), "mean_sI": d.sI.mean(), "mean_sE": d.sE.mean(),
            "weighted_sC": np.average(d.sC, weights=d.xCS + d.xIS + d.xES),
            "weighted_sE": np.average(d.sE, weights=d.xCS + d.xIS + d.xES),
            "sd_sE": d.sE.std(), "mean_dE": d.dE.mean(),
        }), include_groups=False).reset_index()
    facts.to_csv(DATA_DERIVED / "02_network_facts.csv", index=False, encoding="utf-8-sig")

    # ---- 国家实际最终需求序列：用 GDP 平减指数折算，计算增长率与 AR(1) 残差
    d = pd.read_csv(DATA_DERIVED / "country_agg.csv")[["year", "deflator_index", "deflator_pct", "gdp_growth"]]
    cd = agg[["year", "TC", "GCF", "EX", "TFU"]].merge(d, on="year").sort_values("year").reset_index(drop=True)
    for c, gname in [("TC", "gC"), ("GCF", "gI"), ("EX", "gE")]:
        cd[c + "_real"] = cd[c] / cd.deflator_index
        cd[gname] = cd[c + "_real"].pct_change()
    for tag, col in [("C", "gC"), ("I", "gI"), ("E", "gE")]:
        s = cd[col].dropna()
        X = sm.add_constant(pd.DataFrame({"lag": s.shift(1)})).dropna()
        m = sm.OLS(s.loc[X.index], X).fit()
        cd["res" + tag] = np.nan
        cd.loc[X.index, "res" + tag] = m.resid
        log.info(f"AR(1) {tag}: rho={m.params['lag']:.4f}, sd(resid)={m.resid.std():.4f}, N={len(X)}")
    cd["EXma"] = cd.gE - cd.gE.rolling(5, min_periods=3).mean()
    cd.to_csv(DATA_DERIVED / "02_country_demand.csv", index=False, encoding="utf-8-sig")

    # ---- 日志：关键特征事实
    comp = agg.set_index("year")
    for y in [1981, 1990, 2000, 2007, 2012, 2019, 2023]:
        if y in comp.index:
            r = comp.loc[y]
            log.info(f"{y}: 最终需求结构 C={r.share_C:.3f}, I={r.share_I:.3f}, E={r.share_E:.3f}; "
                     f"TFU={r.TFU:,.0f}")
    f = facts.set_index("year")
    for y in [1981, 2000, 2007, 2012, 2023]:
        if y in f.index:
            log.info(f"{y}: 部门平均出口内容暴露={f.loc[y,'mean_sE']:.3f}，"
                     f"加权={f.loc[y,'weighted_sE']:.3f}，直接出口依赖={f.loc[y,'mean_dE']:.3f}")
    log.info(f"暴露份额缺失/负值检查：sC 最小 {ex.sC.min():.4f}，sE 最大 {ex.sE.max():.4f}，"
             f"行和偏差最大 {np.abs(ex[['sC','sI','sE']].sum(1)-1).max():.2e}")
    log.info("03_final_demand_content 完成")


if __name__ == "__main__":
    main()
