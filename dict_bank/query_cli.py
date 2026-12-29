# -*- coding: utf-8 -*-
"""query_cli.py —— 命令行检索词典银行：python query_cli.py "工具变量 外生性" --topk 5 --section 方法"""
import argparse
from retrieve import DictBank

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--section", default=None, help="引言/文献/理论/数据/变量/方法/结果/稳健/结论/过渡/批判/强调/展望")
    a = ap.parse_args()
    bank = DictBank()
    secs = [a.section] if a.section else None
    for h in bank.search(a.query, top_k=a.topk, sections=secs):
        print(f"[{h['score']:>6}] ({h['section']}) {h['pattern']}")
        print(f"        例：{h['exemplar']}   〔{h['usage']}〕")
