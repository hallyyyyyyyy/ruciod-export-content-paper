# -*- coding: utf-8 -*-
"""02_network_metrics.py —— 由原始面板计算时变生产网络指标与实际增长率。

输入： data/derived/01_io_panel.csv, 01_Z_long.csv, data/raw/deflator_wb_chn.csv
输出：
  data/derived/panel_network.csv        部门—年面板（网络指标、Domar、实际增长率 g、缩尾 gw）
  data/derived/country_agg.csv          总量与网络特征（GDP、中间品比率、Leontief离散度等）
  data/derived/construction_realestate.csv  建筑+房地产序列
公式：
  A_ij,t = Z_ij,t / GO_j,t ;  L_t = (I - A_t)^{-1}
  Domar_it = GO_it / GDP_t ;  Backward_it = Σ_j L_ji,t ;  Forward_it = Σ_j L_ij,t
  g_it = VA_real_it / VA_real_i,t-1 - 1 ,  gw = 1%/99% 缩尾（口径与原整理数据集一致）
"""
import numpy as np
import pandas as pd

from config import (DATA_DERIVED, DEFLATOR_CSV, N_SECTORS, WINSOR_PCT,
                    SECTOR_GROUPS, get_logger)

log = get_logger("02_network_metrics")


def main():
    panel = pd.read_csv(DATA_DERIVED / "01_io_panel.csv")
    zl = pd.read_csv(DATA_DERIVED / "01_Z_long.csv")
    defl = pd.read_csv(DEFLATOR_CSV).sort_values("year").reset_index(drop=True)
    years = sorted(panel.year.unique())

    # ---- 价格指数：以1981为基期，按世界银行中国GDP平减指数(同比%)累乘
    defl["deflator_index"] = np.nan
    idx = np.nan
    for k, r in defl.iterrows():
        idx = (1 + r.deflator_pct / 100.0) if k == 0 else idx * (1 + r.deflator_pct / 100.0)
        defl.loc[k, "deflator_index"] = idx
    dmap = defl.set_index("year")

    rows, agg_rows = [], []
    for y in years:
        p = panel[panel.year == y].sort_values("sector").reset_index(drop=True)
        z = zl[zl.year == y].pivot(index="i", columns="j", values="z").sort_index().sort_index(axis=1).values
        assert z.shape == (N_SECTORS, N_SECTORS)
        go = p.GO.values
        va = p.VA.values
        gdp = va.sum()
        A = z / go[None, :]                       # 列归一：生产单位 j 产品所需 i 产品
        L = np.linalg.inv(np.eye(N_SECTORS) - A)
        backward = L.sum(axis=0)                  # 列和：一单位最终需求对总产出的拉动
        forward = L.sum(axis=1)                   # 行和：一单位产出的总供给推动
        in_deg = (z > 0).sum(axis=0)              # 入度：向该部门供货的部门数
        out_deg = (z > 0).sum(axis=1)             # 出度：该部门销售到的部门数
        di = dmap.loc[y]
        tmp = pd.DataFrame({
            "year": y, "sector": p.sector.values, "name": p.name.values,
            "go": go, "va": va, "gdp": gdp, "domar": go / gdp,
            "backward": backward, "forward": forward,
            "in_degree": in_deg, "out_degree": out_deg,
            "leontief_diag": np.diag(L),
            "deflator_pct": di.deflator_pct, "deflator_index": di.deflator_index,
        })
        rows.append(tmp)
        agg_rows.append({
            "year": y, "gdp": gdp, "go_total": go.sum(),
            "inter_ratio": p.TII.sum() / gdp,
            "leontief_disp": L.std(), "leontief_mean": L.mean(),
            "domar_hhi": ((go / gdp) ** 2).sum(), "n_links": int((z > 0).sum()),
            "deflator_pct": di.deflator_pct, "gdp_nominal": gdp,
            "deflator_index": di.deflator_index,
        })

    pn = pd.concat(rows, ignore_index=True).sort_values(["sector", "year"]).reset_index(drop=True)
    pn["va_real"] = pn.va / pn.deflator_index
    # 实际增加值增长率：简单百分比变化（与原整理数据集口径一致）
    pn["g"] = pn.groupby("sector")["va_real"].transform(lambda s: s.pct_change())
    lo, hi = pn.g.quantile(WINSOR_PCT[0]), pn.g.quantile(WINSOR_PCT[1])
    pn["gw"] = pn.g.clip(lo, hi)

    agg = pd.DataFrame(agg_rows).sort_values("year").reset_index(drop=True)
    agg["gdp_real"] = agg.gdp_nominal / agg.deflator_index
    agg["gdp_growth"] = agg.gdp_real.pct_change()

    # 建筑 + 房地产合并序列（04表）
    cr = (pn[pn.sector.isin(SECTOR_GROUPS["建筑房地产"])]
          .groupby("year").agg(va=("va", "sum"), go=("go", "sum")).reset_index())
    cr = cr.merge(agg[["year", "gdp"]], on="year")
    cr["va_share"] = cr.va / cr.gdp

    pn.drop(columns=["name"]).to_csv(DATA_DERIVED / "panel_network.csv", index=False, encoding="utf-8-sig")
    agg.to_csv(DATA_DERIVED / "country_agg.csv", index=False, encoding="utf-8-sig")
    cr.to_csv(DATA_DERIVED / "construction_realestate.csv", index=False, encoding="utf-8-sig")

    log.info(f"部门—年面板 {pn.shape}，年份 {pn.year.min()}–{pn.year.max()}")
    log.info(f"增长率 g 可用观测 {pn.g.notna().sum()}；缩尾阈值 [{lo:.4f}, {hi:.4f}]；"
             f"gw 均值 {pn.gw.mean():.4f}，标准差 {pn.gw.std():.4f}")
    a0 = agg.iloc[0]; a1 = agg[agg.year == 2007].iloc[0]; a2 = agg.iloc[-1]
    log.info(f"中间品投入比率：1981={a0.inter_ratio:.3f} → 2007={a1.inter_ratio:.3f} → 2023={a2.inter_ratio:.3f}")
    lmax = agg.loc[agg.leontief_disp.idxmax()]
    log.info(f"Leontief 离散度峰值：{int(lmax.year)} 年 = {lmax.leontief_disp:.4f}")
    log.info("02_network_metrics 完成")


if __name__ == "__main__":
    main()
