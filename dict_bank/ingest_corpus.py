# -*- coding: utf-8 -*-
"""ingest_corpus.py —— 从 2023 年以前中文顶刊 PDF/TXT/MD 中抽取"主—谓—宾"句式并入词典银行。

用法：
    python ingest_corpus.py --dir corpus/ --journal 经济研究 --year 2022 --out corpus_lexicon.jsonl
说明：
  * 仅支持可提取文本的 PDF（扫描版需先 OCR）；若无 pdfplumber/PyPDF2，则请先把 PDF 转成 .txt 再摄入。
  * 抽取规则：按句号/分号切句 → 匹配"学术谓语"（表明/发现/显示/检验/构造/识别/估计/指出/认为/意味着/揭示/证实/说明）
    → 取谓语前的片段为主语、谓语后的片段为宾语（截断至60字），生成一条记录。
  * 这是轻量规则抽取；如追求高质量，可替换为 HanLP / LTP 依存句法分析，取根节点谓词及其 sbv/vob。
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path

VERBS = ["研究表明", "研究发现", "结果表明", "结果显示", "本文发现", "本文认为", "进一步发现",
         "实证结果表明", "检验结果表明", "回归结果显示", "表明", "发现", "显示", "指出", "认为",
         "意味着", "揭示", "证实", "说明", "检验", "构造", "识别", "估计"]
SENT_SPLIT = re.compile(r"[。；;!?！？\n]")


def read_text(p: Path) -> str:
    if p.suffix.lower() in {".txt", ".md"}:
        return p.read_text(encoding="utf-8", errors="ignore")
    if p.suffix.lower() == ".pdf":
        try:
            import pdfplumber  # type: ignore
            with pdfplumber.open(str(p)) as pdf:
                return "\n".join((pg.extract_text() or "") for pg in pdf.pages)
        except Exception:
            try:
                from PyPDF2 import PdfReader  # type: ignore
                return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
            except Exception as e:  # noqa: BLE001
                raise RuntimeError(f"PDF 解析失败（可先转为 txt 再摄入）：{p.name}: {e}")
    return ""


def extract(sent: str):
    for v in sorted(VERBS, key=len, reverse=True):
        if v in sent:
            a, b = sent.split(v, 1)
            a, b = a.strip(" ，,"), b.strip(" ，,")
            if 2 <= len(a) <= 30 and 4 <= len(b) <= 80:
                return a, v, b[:60]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--journal", default="中文顶刊")
    ap.add_argument("--year", type=int, required=True, help="发表年份（必须<=2023才符合语料要求）")
    ap.add_argument("--author", default="")
    ap.add_argument("--out", default="corpus_lexicon.jsonl")
    args = ap.parse_args()
    if args.year > 2023:
        raise SystemExit("语料要求为 2023 年以前中文顶刊，year 必须 ≤ 2023")

    out_p = Path(__file__).resolve().parent / args.out
    n = 0
    with out_p.open("a", encoding="utf-8") as fo:
        for p in sorted(Path(args.dir).glob("*")):
            if p.suffix.lower() not in {".pdf", ".txt", ".md"}:
                continue
            try:
                text = read_text(p)
            except RuntimeError as e:
                print("跳过：", e); continue
            for sent in SENT_SPLIT.split(text):
                sent = re.sub(r"\s+", "", sent)
                if not (12 <= len(sent) <= 120):
                    continue
                r = extract(sent)
                if not r:
                    continue
                subj, verb, obj = r
                rec = {"id": "C" + hashlib.md5(sent.encode()).hexdigest()[:8], "year": args.year,
                       "source": f"{args.author}（{args.year}），{args.journal}，{p.name}",
                       "section": "自动抽取", "subject": subj, "verb": verb, "object": obj,
                       "pattern": f"{subj}—{verb}—{obj}", "exemplar": sent[:60],
                       "usage": "顶刊原句检索对照", "tags": ["顶刊语料", args.journal]}
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
    print(f"摄入 {n} 条 → {out_p}")


if __name__ == "__main__":
    main()
