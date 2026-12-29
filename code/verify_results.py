# -*- coding: utf-8 -*-
"""verify_results.py —— 用金标准文件核对复现结果。

读取 code/golden_results.json 中的每一条检查，定位 code/output/tables/ 下的 CSV 目标行，
比较数值是否在容差内；同时检查必需的输出文件（表、图、整理数据集）是否存在。
退出码 0 表示全部通过，1 表示存在不一致（逐条打印差异）。
"""
import json
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
TABLES = CODE_DIR / "output" / "tables"
PKG_ROOT = CODE_DIR.parent
GOLD = CODE_DIR / "golden_results.json"


def _match(df: pd.DataFrame, flt: dict) -> pd.DataFrame:
    m = pd.Series(True, index=df.index)
    for k, v in flt.items():
        if k not in df.columns:
            raise KeyError(f"缺少列 {k}")
        col = df[k]
        if isinstance(v, (int, float)) and not isinstance(v, bool) and pd.api.types.is_numeric_dtype(col):
            m &= (col == v)
        else:
            m &= (col.astype(str).str.strip() == str(v).strip())
    return df[m]


def main() -> int:
    spec = json.loads(GOLD.read_text(encoding="utf-8"))
    checks = spec["checks"]
    required = spec.get("required_files", [])

    missing = [f for f in required if not (PKG_ROOT / f).exists()]
    cache, failures, passed = {}, [], 0

    for chk in checks:
        fname = chk["table"]
        if fname not in cache:
            path = TABLES / fname
            if not path.exists():
                failures.append((chk["name"], "CSV 缺失", str(path), None))
                continue
            cache[fname] = pd.read_csv(path, encoding="utf-8-sig")
        df = cache[fname]
        try:
            sub = _match(df, chk.get("filter", {}))
        except KeyError as e:
            failures.append((chk["name"], "过滤失败", str(e), None))
            continue
        if len(sub) == 0:
            failures.append((chk["name"], "未找到匹配行", str(chk.get("filter", {})), None))
            continue
        val = float(sub.iloc[0][chk["column"]])
        exp = float(chk["expected"])
        tol = float(chk.get("tol", 1e-3))
        if abs(val - exp) <= tol:
            passed += 1
        else:
            failures.append((chk["name"], f"期望 {exp:.6g}", f"实际 {val:.6g}", abs(val - exp)))

    total = len(checks) + len(required)
    print(f"金标准校验：数值检查 {len(checks)} 项，通过 {passed} 项，失败 {len(failures)} 项；"
          f"必需文件 {len(required)} 个，缺失 {len(missing)} 个。")
    for f in missing:
        print(f"  [缺失文件] {f}")
    for name, a, b, d in failures:
        extra = "" if d is None else f"（差 {d:.3g}）"
        print(f"  [不一致] {name}：{a} ｜ {b}{extra}")

    ok = (not failures) and (not missing)
    print("结果：全部通过 ✓" if ok else "结果：存在不一致 ✗，请检查上方条目。")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
