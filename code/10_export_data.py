# -*- coding: utf-8 -*-
"""10_export_data.py —— 汇总整理数据集（Excel，多工作表）并复制表到 data/tables/。"""
import shutil
import numpy as np
import pandas as pd

from config import PKG_ROOT, DATA_DERIVED, OUT_TABLES, OUT_FIGS, get_logger
from panel_builder import build_analysis_panel

log = get_logger("10_export_data")


def main():
    d = build_analysis_panel()
    tables = {p.stem: p for p in sorted(OUT_TABLES.glob("*.csv"))}
    read = lambda n: pd.read_csv(tables[n]) if n in tables else pd.DataFrame()

    # 复制表到 data/tables（供论文与复核直接读取）
    for p in sorted(OUT_TABLES.glob("*.csv")):
        shutil.copy(p, PKG_ROOT / "data" / "tables" / p.name)

    raw = pd.read_csv(DATA_DERIVED / "01_io_panel.csv")
    sectors = pd.read_csv(DATA_DERIVED / "00_sectors.csv")
    net = pd.read_csv(DATA_DERIVED / "panel_network.csv")
    expo = pd.read_csv(DATA_DERIVED / "02_final_demand_exposure.csv")
    cd = pd.read_csv(DATA_DERIVED / "02_country_demand.csv")
    comp = pd.read_csv(DATA_DERIVED / "02_demand_composition.csv")
    facts = pd.read_csv(DATA_DERIVED / "02_network_facts.csv")
    comp2 = comp.merge(facts[["year", "mean_sE", "weighted_sE", "mean_dE", "sd_sE"]], on="year")

    readme = pd.DataFrame({"项目": [
        "数据集名称", "论文题目", "样本", "数据来源", "复现方式", "工作表说明", "单位", "注意"],
        "内容": [
            "RUCioD 1981—2023 最终需求内容暴露与产业增长分析数据集",
            "《外需暴露的沿链传导与增长再平衡——基于中国1981—2023年投入产出表的出口内容分析》",
            "37个产品部门×43年（1981—2023）；基准回归 2000—2023，N=888",
            "中国人民大学应用经济学院 RUCioD V2.0；世界银行 GDP 平减指数",
            "在包根目录执行：python code/run_all.py",
            "00_README；01_原始面板；02_部门代码；03_网络指标；04_需求内容暴露；05_国家需求序列；06_最终需求结构；07_分析面板；08_样本漏斗；09_描述统计；10_基准IV；11_DID；12_事件研究；13_长差分；14_稳健性；15_SVAR方差分解；16_SVAR脉冲响应；17_SVAR结构冲击；18_关键数字",
            "原始表为当年生产者价格、万元；增长率为小数（0.1=10%）",
            "sE/sC/sI 为毛最终需求口径（未剔除进口含量）；详见 data/数据说明与授权.md",
        ]})

    sheets = {
        "00_README": readme,
        "01_原始面板": raw,
        "02_部门代码": sectors,
        "03_网络指标": net,
        "04_需求内容暴露": expo,
        "05_国家需求序列": cd,
        "06_最终需求结构": comp2,
        "07_分析面板": d,
        "08_样本漏斗": read("table0_sample_funnel"),
        "09_描述统计": read("table1_descriptives"),
        "10_基准IV": read("table4_baseline_iv"),
        "11_DID": read("table5_did"),
        "12_事件研究": read("table5c_event_study_full"),
        "13_长差分": read("table5b_longdiff"),
        "14_稳健性": read("table6_robustness"),
        "15_SVAR方差分解": read("table7_fevd"),
        "16_SVAR脉冲响应": read("table7c_irf"),
        "17_SVAR结构冲击": read("table8_structural_shocks"),
        "18_关键数字": read("facts_key_numbers"),
    }
    out = PKG_ROOT / "data" / "RUCioD_最终需求暴露与产业增长_整理数据集.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        for nm, df in sheets.items():
            df.to_excel(w, sheet_name=nm, index=False)
    log.info(f"已写出 {out.name}，工作表 {len(sheets)} 个")

    # 变量定义表
    vardef = pd.DataFrame([
        ("gw", "部门实际增加值增长率", "VA_real_it / VA_real_i,t-1 − 1，1%/99%缩尾；VA_real=VA/平减指数", "RUCioD+世界银行", "部门×年"),
        ("sC", "消费内容暴露", "L_t f^C_t 占 L_t(f^C+f^I+f^E) 的份额；f^C=TC（居民+政府消费）", "作者计算", "部门×年"),
        ("sI", "投资内容暴露", "同上，f^I=max(GCF,0)（资本形成）", "作者计算", "部门×年"),
        ("sE", "出口内容暴露", "同上，f^E=EX（出口）；含直接与间接出口含量", "作者计算", "部门×年"),
        ("dE", "直接出口依赖", "EX_it / GO_it", "作者计算", "部门×年"),
        ("sEind", "间接出口暴露", "max(sE_it − dE_it, 0)", "作者计算", "部门×年"),
        ("gE/gC/gI", "实际出口/消费/投资增长率", "名义值用 GDP 平减指数折算后取百分比变化", "RUCioD+世界银行", "年度"),
        ("resE", "AR(1)出口冲击", "gE 对常数与一阶滞后回归的残差", "作者计算", "年度"),
        ("XE", "出口传导交互项", "sE_{i,t-1} × gE_t", "作者构造", "部门×年"),
        ("ZE", "Bartik工具变量", "sE_{i,1995–1998} × gE_t", "作者构造", "部门×年"),
        ("Epre/Cpre", "基期出口/消费暴露", "部门 2000—2007 年 sE / sC 均值", "作者构造", "部门"),
        ("Epost/Cpost", "再平衡DID交互项", "Epre_i × 1{t≥2008}；Cpre_i × 1{t≥2008}", "作者构造", "部门×年"),
        ("Domar", "多玛权重", "GO_it / GDP_t", "作者计算", "部门×年"),
        ("Backward", "后向关联", "Leontief逆 L_t 列和", "作者计算", "部门×年"),
        ("Forward", "前向关联", "Leontief逆 L_t 行和", "作者计算", "部门×年"),
    ], columns=["variable", "label", "definition", "source", "level"])
    vardef.to_csv(PKG_ROOT / "data" / "变量定义表.csv", index=False, encoding="utf-8-sig")
    shutil.copy(OUT_TABLES / "table0_sample_funnel.csv", PKG_ROOT / "data" / "样本筛选漏斗表.csv")
    log.info("10_export_data 完成")


if __name__ == "__main__":
    main()
