# -*- coding: utf-8 -*-
"""retrieve.py —— 词典银行 BM25 检索器（纯标准库，无依赖）。

用法：
    from retrieve import DictBank
    bank = DictBank()
    hits = bank.search("工具变量 外生性 检验", top_k=5, sections=["方法"])
"""
from __future__ import annotations
import json
import math
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
STOP = set("的了是在和与及对为以于而将其之个中被把等这那有此也就都但并或则所从到由能会将不没有一".split())


def tokenize(text: str) -> list[str]:
    """中文按字二元组 + 英文/数字词切分。"""
    text = text.lower()
    toks = re.findall(r"[a-z0-9_.]+", text)
    zh = re.sub(r"[^\u4e00-\u9fff]", "", text)
    toks += [zh[i:i + 2] for i in range(len(zh) - 1)]
    return [t for t in toks if t not in STOP]


class DictBank:
    def __init__(self, files: list[str] | None = None, max_year: int = 2023):
        files = files or [HERE / "seed_lexicon.jsonl", HERE / "corpus_lexicon.jsonl"]
        self.docs = []
        for fp in files:
            p = Path(fp)
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        d = json.loads(line)
                        if int(d.get("year", 0) or 0) <= max_year:
                            self.docs.append(d)
        self.tf = [Counter(tokenize(d.get("pattern", "") + " " + d.get("exemplar", "") + " " +
                                    d.get("usage", "") + " " + " ".join(d.get("tags", [])))) for d in self.docs]
        self.df = Counter()
        for c in self.tf:
            self.df.update(c.keys())
        self.N = max(len(self.docs), 1)
        self.avgdl = sum(sum(c.values()) for c in self.tf) / self.N

    def _score(self, q_toks, i, k1=1.5, b=0.75):
        c = self.tf[i]
        dl = sum(c.values()) or 1
        s = 0.0
        for t in q_toks:
            f = c.get(t, 0)
            if f == 0:
                continue
            idf = math.log(1 + (self.N - self.df[t] + 0.5) / (self.df[t] + 0.5))
            s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self.avgdl))
        return s

    def search(self, query: str, top_k: int = 5, sections: list[str] | None = None):
        q = tokenize(query)
        scored = []
        for i, d in enumerate(self.docs):
            if sections and d.get("section") not in sections:
                continue
            sc = self._score(q, i)
            if sc > 0:
                scored.append((sc, d))
        scored.sort(key=lambda x: -x[0])
        return [{"score": round(s, 2), **d} for s, d in scored[:top_k]]


if __name__ == "__main__":
    bank = DictBank()
    print(f"词典银行已加载 {len(bank.docs)} 条")
    for h in bank.search("工具变量 内生性 外生性 检验", top_k=3):
        print(f"[{h['score']}] {h['pattern']}  ←  {h['exemplar']}")
