# -*- coding: utf-8 -*-
"""04_descriptives.py —— 样本漏斗、描述性统计、最终需求结构事实与关键数字。"""
import numpy as np
import pandas as pd

from config import DATA_DERIVED, OUT_TABLES, SAMPLE_START, get_logger
from panel_builder import build_analysis_panel

log = get_logger("04_descriptives")


def main():
    d = build_analysis_panel()
    ex = pd.read_csv(DATA_DERIVED / "02_final_demand_exposure.csv")
    comp = pd.read_csv(DATA_DERIVED / "02_demand_composition.csv")
    cd = pd.read_csv(DATA_DERIVED / "02_country_demand.csv")
    facts = pd.read_csv(DATA_DERIVED / "02_network_facts.csv")

    # ---------- 样本漏斗
    n_raw = len(d)
    n_growth = int(d.gw.notna().sum())
    n_lag = int((d.gw.notna() & d.sE_lag.notna()).sum())
    s = d[d.year >= SAMPLE_START]
    n_sample = int(s.dropna(subset=["gw", "XE", "ZE", "domar_lag", "backward_lag", "forward_lag"]).shape[0])
    n_did = int(s.dropna(subset=["gw", "Epost", "Cpost", "domar_lag", "backward_lag"]).shape[0])
    funnel = pd.DataFrame([
        {"step": "原始 部门×年 面板（1981—2023）", "dropped": 0, "remaining": n_raw,
         "note": "37部门×43年，RUCioD V2.0"},
        {"step": "实际增加值增长率可计算", "dropped": n_raw - n_growth, "remaining": n_growth,
         "note": "1981年无上期实际值"},
        {"step": "加入滞后一期需求暴露", "dropped": n_growth - n_lag, "remaining": n_lag,
         "note": "1982年暴露滞后项可得以外"},
        {"step": "基准样本（2000—2023）", "dropped": n_lag - n_sample, "remaining": n_sample,
         "note": "出口内容暴露滞后项+控制变量齐全，24年×37部门"},
        {"step": "再平衡DID样本（2000—2023）", "dropped": n_sample - n_did, "remaining": n_did,
         "note": "基期暴露取2000—2007年均值"},
    ])
    funnel.to_csv(OUT_TABLES / "table0_sample_funnel.csv", index=False, encoding="utf-8-sig")

    # ---------- 描述性统计（2000—2023 部门×年；国家序列单独统计）
    q = d[d.year >= SAMPLE_START].copy()
    vars_ = [("gw", "实际增加值增长率 gw"), ("sE", "出口内容暴露 sE"), ("sC", "消费内容暴露 sC"),
             ("sI", "投资内容暴露 sI"), ("dE", "直接出口依赖 dE"), ("sEind", "间接出口暴露 sEind"),
             ("domar", "多玛权重 Domar"), ("backward", "后向关联 Backward"),
             ("forward", "前向关联 Forward")]
    rows = []
    for v, nm in vars_:
        x = q[v].dropna()
        rows.append({"variable": v, "label": nm, "N": int(len(x)), "mean": x.mean(), "sd": x.std(),
                     "p5": x.quantile(0.05), "p25": x.quantile(0.25), "median": x.median(),
                     "p75": x.quantile(0.75), "p95": x.quantile(0.95)})
    desc = pd.DataFrame(rows)
    desc.to_csv(OUT_TABLES / "table1_descriptives.csv", index=False, encoding="utf-8-sig")

    # 国家层面序列描述（2000—2023）
    cq = cd[cd.year >= SAMPLE_START]
    rows = []
    for v, nm in [("gC", "实际消费增长率"), ("gI", "实际资本形成增长率"), ("gE", "实际出口增长率")]:
        x = cq[v].dropna()
        rows.append({"variable": v, "label": nm, "N": int(len(x)), "mean": x.mean(), "sd": x.std(),
                     "p5": x.quantile(0.05), "p25": x.quantile(0.25), "median": x.median(),
                     "p75": x.quantile(0.75), "p95": x.quantile(0.95)})
    pd.DataFrame(rows).to_csv(OUT_TABLES / "table1b_country_demand_stats.csv", index=False, encoding="utf-8-sig")

    # ---------- 最终需求结构与暴露事实（表2/表3）
    yrs = [1981, 1990, 2000, 2007, 2012, 2019, 2023]
    tab = comp[comp.year.isin(yrs)][["year", "share_C", "share_I", "share_E"]].merge(
        facts[["year", "mean_sE", "weighted_sE", "mean_dE", "sd_sE"]], on="year").sort_values("year")
    tab.to_csv(OUT_TABLES / "table2_demand_facts.csv", index=False, encoding="utf-8-sig")

    # 关键数字
    key = {}
    key["n_raw"], key["n_growth"], key["n_sample"], key["n_did"] = n_raw, n_growth, n_sample, n_did
    for y in [1981, 2000, 2007, 2012, 2023]:
        c = comp[comp.year == y].iloc[0]
        f = facts[facts.year == y].iloc[0]
        key[f"shareC_{y}"], key[f"shareI_{y}"], key[f"shareE_{y}"] = c.share_C, c.share_I, c.share_E
        key[f"mean_sE_{y}"], key[f"weighted_sE_{y}"], key[f"mean_dE_{y}"] = f.mean_sE, f.weighted_sE, f.mean_dE
    key["sd_sE_sample"] = q.sE.std()
    key["sd_sE_lag_sample"] = q.sE_lag.std()
    key["sd_gE_sample"] = q.gE.std()
    key["mean_gw_sample"] = q.gw.mean()
    key["sd_gw_sample"] = q.gw.std()
    pd.Series(key).to_csv(OUT_TABLES / "facts_key_numbers.csv", header=["value"], encoding="utf-8-sig")

    # ---------- 2007年与2023年出口内容暴露最高的部门
    top = []
    for y in [2000, 2007, 2023]:
        z = ex[ex.year == y].nlargest(8, "sE")[["year", "sector", "name", "sE", "dE", "sC", "sI"]]
        top.append(z)
    pd.concat(top).to_csv(OUT_TABLES / "table2b_top_export_sectors.csv", index=False, encoding="utf-8-sig")

    log.info("样本漏斗:\n" + funnel.to_string(index=False))
    log.info("描述统计（2000—2023）:\n" + desc.round(3).to_string(index=False))
    log.info("最终需求结构与暴露:\n" + tab.round(3).to_string(index=False))
    log.info(f"关键样本统计：sd(sE)={key['sd_sE_sample']:.3f}, sd(gE)={key['sd_gE_sample']:.3f}, "
             f"mean(gw)={key['mean_gw_sample']:.3f}, sd(gw)={key['sd_gw_sample']:.3f}")
    log.info("2007年出口内容暴露前8:\n" + pd.concat(top).query("year == 2007").round(3).to_string(index=False))
    log.info("04_descriptives 完成")


if __name__ == "__main__":
    main()
