# -*- coding: utf-8 -*-
"""run_all.py —— 从原始数据一键复现全部结果（表、图、整理数据集）。

用法（在交付包根目录下）：
    python code/run_all.py            # 顺序执行 01→10，并自动运行金标准校验
    python code/run_all.py --no-verify  # 只复现、不校验
    python code/run_all.py --from 4     # 从 04 号脚本开始（前序产物已存在时可节省时间）

说明：
  - 所有脚本均以本文件所在目录为工作目录运行，输出路径由 code/config.py 统一管理；
  - 任一步骤非零退出即中止，不吞错；
  - 全流程不含随机性（SVAR 后验抽样固定 seed=20240101），重复运行结果逐位一致。
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent

SCRIPTS = [
    ("01_parse_io.py", "解析 RUCioD 原始表 → 部门×年面板 + 中间流量长表 + 部门名单"),
    ("02_network_metrics.py", "网络指标：多玛权重、后向/前向关联、度中心性、Leontief 对角元"),
    ("03_final_demand_content.py", "Leontief 逆分配最终需求 → 出口/消费/投资内容暴露 + 国家需求序列"),
    ("04_descriptives.py", "样本漏斗、描述统计、需求结构事实、典型出口部门"),
    ("05_panel_transmission.py", "基准面板：OLS 与 Bartik-IV（2SLS），部门聚类标准误"),
    ("06_rebalancing_did.py", "2008 需求再平衡 DID、事件研究、前期趋势检验、长差分"),
    ("07_robustness.py", "稳健性 10 个设定（基期、冲击口径、样本区间、间接暴露）"),
    ("08_svar.py", "四变量贝叶斯 SVAR：FEVD、累积 IRF、结构冲击（2000 draws, seed 20240101）"),
    ("09_charts.py", "生成图 1—图 4（300 dpi）并复制到 paper/figures/"),
    ("10_export_data.py", "汇总整理数据集 xlsx（19 个工作表）+ 复制表到 data/tables/"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-verify", action="store_true", help="跳过 verify_results.py")
    ap.add_argument("--from", dest="start", type=int, default=1, help="从第 N 步开始（1-10）")
    args = ap.parse_args()

    start = max(1, min(10, args.start))
    t_all = time.time()
    print("=" * 72)
    print(f"论文交付包一键复现  |  Python {sys.version.split()[0]}  |  共 {len(SCRIPTS) - start + 1} 步")
    print("=" * 72)

    for i, (script, desc) in enumerate(SCRIPTS, 1):
        if i < start:
            continue
        t0 = time.time()
        print(f"\n[{i:02d}/10] {script} —— {desc}")
        r = subprocess.run([sys.executable, script], cwd=str(CODE_DIR))
        if r.returncode != 0:
            print(f"\n[失败] {script} 退出码 {r.returncode}，已中止。")
            sys.exit(r.returncode)
        print(f"[完成] {script}  用时 {time.time() - t0:.1f}s")

    print(f"\n全部 {len(SCRIPTS) - start + 1} 步完成，总用时 {time.time() - t_all:.1f}s")

    if args.no_verify:
        return
    print("\n" + "=" * 72)
    print("开始金标准校验：verify_results.py")
    print("=" * 72)
    r = subprocess.run([sys.executable, "verify_results.py"], cwd=str(CODE_DIR))
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
