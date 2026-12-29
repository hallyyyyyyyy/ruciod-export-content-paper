# -*- coding: utf-8 -*-
"""09_charts.py —— 生成论文图1—图4（300 dpi，同时复制到 paper/figures/）。"""
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from config import (PKG_ROOT, DATA_DERIVED, OUT_TABLES, OUT_FIGS, get_logger)

log = get_logger("09_charts")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False
NAVY, ORANGE, TEAL, RED, GREY = "#1f3a5f", "#d97706", "#0f766e", "#b91c1c", "#6b7280"


def main():
    comp = pd.read_csv(DATA_DERIVED / "02_demand_composition.csv")
    facts = pd.read_csv(DATA_DERIVED / "02_network_facts.csv")
    ex = pd.read_csv(DATA_DERIVED / "02_final_demand_exposure.csv")
    ev = pd.read_csv(OUT_TABLES / "table5c_event_study_full.csv")
    irf = pd.read_csv(OUT_TABLES / "table7c_irf.csv")
    fe = pd.read_csv(OUT_TABLES / "table7_fevd.csv")
    shocks = pd.read_csv(OUT_TABLES / "table8_structural_shocks.csv")

    # ---------- 图1：最终需求结构
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    ax.plot(comp.year, comp.share_C * 100, color=NAVY, lw=2.2, label="消费（TC）")
    ax.plot(comp.year, comp.share_I * 100, color=ORANGE, lw=2.2, label="资本形成（GCF）")
    ax.plot(comp.year, comp.share_E * 100, color=TEAL, lw=2.2, label="出口（EX）")
    for yr in [1981, 2007, 2023]:
        r = comp[comp.year == yr].iloc[0]
        ax.scatter([yr] * 3, [r.share_C * 100, r.share_I * 100, r.share_E * 100],
                   color=[NAVY, ORANGE, TEAL], s=26, zorder=5)
    ax.axvspan(2001, 2007, color="#e5e7eb", alpha=0.55)
    ax.text(2004, 66, "入世后出口扩张", ha="center", fontsize=9, color=GREY)
    ax.axvline(2008, color=GREY, ls="--", lw=1)
    ax.text(2008.6, 64, "2008", fontsize=9, color=GREY)
    ax.annotate("2023: 48.4%", xy=(2023, comp[comp.year == 2023].share_C.iloc[0] * 100),
                xytext=(2015.5, 54), fontsize=9, color=NAVY,
                arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.8))
    ax.set_xlim(1981, 2023)
    ax.set_ylim(0, 72)
    ax.set_xlabel("年份")
    ax.set_ylabel("占最终使用（TFU）比重，%")
    ax.set_title("图1  中国最终需求结构演变（1981—2023）", fontsize=12, loc="left")
    ax.legend(ncol=3, frameon=False, loc="upper right", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", ls=":", alpha=0.35)
    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig1_final_demand_structure.png", dpi=300)
    plt.close(fig)

    # ---------- 图2：出口内容暴露
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    ax.plot(facts.year, facts.mean_sE * 100, color=NAVY, lw=2.2, label="部门平均出口内容暴露")
    ax.plot(facts.year, facts.mean_dE * 100, color=ORANGE, lw=2.0, ls="--", label="部门平均直接出口依赖")
    ax.fill_between(facts.year, (facts.mean_sE - facts.sd_sE) * 100,
                    (facts.mean_sE + facts.sd_sE) * 100, color=NAVY, alpha=0.10)
    ax.axvline(2008, color=GREY, ls=":", lw=1)
    ax.set_xlim(1981, 2023)
    ax.set_ylim(0, 55)
    ax.set_xlabel("年份")
    ax.set_ylabel("%")
    ax.set_title("(a) 平均出口内容暴露与直接出口依赖", fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8.3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", ls=":", alpha=0.35)

    ax = axes[1]
    sel = [(20, "通信电子", NAVY), (7, "纺织品", ORANGE), (21, "仪器仪表", TEAL),
           (8, "纺织服装", "#7c3aed"), (15, "金属制品", "#a16207")]
    for sec, nm, c in sel:
        z = ex[ex.sector == sec].sort_values("year")
        ax.plot(z.year, z.sE * 100, lw=1.9, color=c, label=nm)
    ax.axvline(2008, color=GREY, ls=":", lw=1)
    ax.set_xlim(1981, 2023)
    ax.set_ylim(0, 75)
    ax.set_xlabel("年份")
    ax.set_ylabel("出口内容暴露 sE，%")
    ax.set_title("(b) 典型部门出口内容暴露", fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8.3, ncol=2, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", ls=":", alpha=0.35)
    fig.suptitle("图2  出口内容暴露的测算：网络口径与直接口径（1981—2023）", x=0.02, ha="left", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_FIGS / "fig2_export_exposure.png", dpi=300)
    plt.close(fig)

    # ---------- 图3：事件研究
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    x = ev.year.values
    y = ev.E_coef.values
    se = ev.E_se.values
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(2007.5, color=GREY, ls="--", lw=1)
    ax.fill_between(x, y - 1.96 * se, y + 1.96 * se, color=NAVY, alpha=0.16, label="95%置信区间")
    ax.plot(x, y, color=NAVY, lw=1.8, marker="o", ms=4.2, label="Epre×年份系数")
    ax.scatter([2007], [0], color=RED, s=36, zorder=5)
    ax.annotate("基期2007", xy=(2007, 0), xytext=(2003.2, 0.46), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=RED, lw=0.8), color=RED)
    ax.annotate("2005年为+0.62\n(t=1.43)", xy=(2005, ev.loc[ev.year == 2005, "E_coef"].iloc[0]),
                xytext=(2001.5, 0.63), fontsize=8.5, color=GREY)
    ax.set_xlim(1999.5, 2023.5)
    ax.set_ylim(-0.85, 0.90)
    ax.set_xlabel("年份")
    ax.set_ylabel("系数（Epre×年度虚拟变量）")
    ax.set_title("图3  2008年需求再平衡的事件研究（被解释变量：实际增加值增长率）", fontsize=11.5, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", ls=":", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_FIGS / "fig3_event_study.png", dpi=300)
    plt.close(fig)

    # ---------- 图4：SVAR 三面板
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5), gridspec_kw={"width_ratios": [1.15, 1.15, 1.0]})
    ax = axes[0]
    cols = {"出口冲击": TEAL, "消费冲击": NAVY, "投资冲击": ORANGE, "GDP自身冲击": GREY}
    for sh, c in cols.items():
        z = irf[(irf.variable == "GDP增长") & (irf.shock == sh)].sort_values("horizon")
        ax.plot(z.horizon, z.cum_median * 100, color=c, lw=1.9, label=sh)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xlabel("期数（年）")
    ax.set_ylabel("GDP增长的累积响应，百分点")
    ax.set_title("(a) 累积脉冲响应", fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", ls=":", alpha=0.3)

    ax = axes[1]
    for sh, c in [("出口冲击", TEAL), ("消费冲击", NAVY), ("投资冲击", ORANGE)]:
        z = shocks[shocks.shock == sh].sort_values("year")
        ax.plot(z.year, z.median_pp, color=c, lw=1.5, label=sh, alpha=0.9)
    ax.axhline(0, color="black", lw=0.7)
    ax.axvline(2008, color=GREY, ls=":", lw=1)
    ax.axvline(2020, color=GREY, ls=":", lw=1)
    ax.set_xlim(1984, 2023)
    ax.set_xlabel("年份")
    ax.set_ylabel("结构冲击，百分点")
    ax.set_title("(b) 结构冲击估计", fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", ls=":", alpha=0.3)

    ax = axes[2]
    g = fe[fe.variable == "GDP增长"].copy()
    order = ["出口冲击", "消费冲击", "投资冲击", "GDP自身冲击"]
    g["shock"] = pd.Categorical(g.shock, categories=order, ordered=True)
    g = g.sort_values("shock")
    bars = ax.barh(g.shock.astype(str), g.median_pct, color=[TEAL, NAVY, ORANGE, GREY], alpha=0.9)
    for b, v in zip(bars, g.median_pct):
        ax.text(v + 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, 78)
    ax.set_xlabel("解释份额，%")
    ax.set_title("(c) GDP增长方差分解（h=8）", fontsize=10.5, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", ls=":", alpha=0.3)

    fig.suptitle("图4  四变量贝叶斯SVAR：出口、消费、投资与实际GDP增长（1984—2023）",
                 x=0.02, ha="left", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_FIGS / "fig4_svar.png", dpi=300)
    plt.close(fig)

    # 复制到论文目录
    for f in OUT_FIGS.glob("fig*.png"):
        shutil.copy(f, PKG_ROOT / "paper" / "figures" / f.name)
    log.info("已生成图1—图4并复制到 paper/figures/")
    log.info("09_charts 完成")


if __name__ == "__main__":
    main()
