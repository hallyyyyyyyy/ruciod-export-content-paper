# -*- coding: utf-8 -*-
"""01_parse_io.py —— 解析 RUCioD 原始 43 张年度投入产出表。

输入： data/raw/RUCioD_1981-2023_V2.0.xlsx （工作表：说明 + 1981..2023，共43张年度表）
输出：
  data/derived/01_io_panel.csv  部门—年面板（37×43=1591行）
  data/derived/01_Z_long.csv    中间流量矩阵长表（43×37×37）
  data/derived/00_sectors.csv   37部门代码—名称对照

原始表版式（每张年度表相同）：
  第 4–6 行：表头；第 6 行为代码行（中间使用 37 列的代码 01..37，最终使用列代码 FU102..GO）
  第 7–43 行：37 个部门的中间投入行（第 3 列为部门代码，第 4–40 列为 Z_ij，第 54 列为总产出 GO）
  第 44 行：中间投入合计 TII（按列）；第 49 行：增加值合计 TVA；第 50 行：总投入 TI
列位置（1-based）：Z 起点=4，终使用区代码从第 41 列开始，GO 在第 54 列。
"""
import numpy as np
import pandas as pd
import openpyxl

from config import RAW_IO_XLSX, DATA_DERIVED, N_SECTORS, YEAR_MIN, YEAR_MAX, get_logger

log = get_logger("01_parse_io")

# 最终使用列（0-based 列下标），与第6行代码 FU102..GO 对应：
#   42=FU102(农村居民消费) 43=THC(居民消费合计) 44=FU103(政府消费) 45=TC(消费合计)
#   46=FU201(固定资本形成) 47=FU202(存货变动) 48=GCF(资本形成合计) 49=EX(出口)
#   50=TFU(最终使用合计) 51=IM(进口) 52=ERR(误差) 53=GO(总产出)
COL = {"FU102": 42, "HH": 43, "GOV": 44, "TC": 45, "FU201": 46, "FU202": 47,
       "GCF": 48, "EX": 49, "TFU": 50, "IM": 51, "ERR": 52, "GO": 53}


def parse_one_sheet(ws, year: int):
    rows = list(ws.iter_rows(min_row=1, max_row=52, min_col=1, max_col=56, values_only=True))
    # 列位置按第6行代码行动态定位（个别年份如2019年没有ERR列，GO列会左移一列）
    hdr = {}
    for j, v in enumerate(rows[5]):
        if v is not None:
            key = str(v).strip()
            if key not in hdr:
                hdr[key] = j
    need = ["THC", "FU103", "TC", "GCF", "EX", "TFU", "IM", "GO"]
    for k in need:
        if k not in hdr:
            raise KeyError(f"{year} 年表头缺少列代码 {k}")
    names, codes = [], []
    for i in range(N_SECTORS):
        r = rows[6 + i]
        codes.append(int(str(r[2]).strip()))
        names.append(str(r[1]).strip())
    # 中间流量矩阵 Z[i, j]：i 行（供给方），j 列（使用方）
    Z = np.array([[rows[6 + i][3 + j] for j in range(N_SECTORS)] for i in range(N_SECTORS)],
                 dtype=float)
    # 增加值合计行：按代码 TVA 定位（第49行）
    tva_row = next(rows[44 + k] for k in range(8) if str(rows[44 + k][2]).strip() == "TVA")
    GO = np.array([rows[6 + i][hdr["GO"]] for i in range(N_SECTORS)], dtype=float)
    VA = np.array([tva_row[3 + j] for j in range(N_SECTORS)], dtype=float)
    TII = Z.sum(axis=0)                # 中间投入合计（按列）
    TIU = Z.sum(axis=1)                # 中间使用合计（按行）
    HH = np.array([rows[6 + i][hdr["THC"]] for i in range(N_SECTORS)], dtype=float)
    GOV = np.array([rows[6 + i][hdr["FU103"]] for i in range(N_SECTORS)], dtype=float)
    TC = np.array([rows[6 + i][hdr["TC"]] for i in range(N_SECTORS)], dtype=float)
    GCF = np.array([rows[6 + i][hdr["GCF"]] for i in range(N_SECTORS)], dtype=float)
    EX = np.array([rows[6 + i][hdr["EX"]] for i in range(N_SECTORS)], dtype=float)
    TFU = np.array([rows[6 + i][hdr["TFU"]] for i in range(N_SECTORS)], dtype=float)
    IM = np.array([rows[6 + i][hdr["IM"]] for i in range(N_SECTORS)], dtype=float)
    df = pd.DataFrame({
        "year": year, "sector": codes, "name": names,
        "GO": GO, "TIU": TIU, "TII": TII, "HH": HH, "GOV": GOV, "TC": TC,
        "GCF": GCF, "EX": EX, "TFU": TFU, "IM": IM, "VA": VA,
    })
    # 平衡校验：总产出 = 中间投入合计 + 增加值
    gap = np.abs(GO - (TII + VA)).max()
    if gap > 1e-3:
        log.warning(f"{year} 年 GO != TII+VA，最大偏差 {gap:.4f}")
    return df, Z


def main():
    log.info(f"开始解析原始投入产出表：{RAW_IO_XLSX.name}")
    wb = openpyxl.load_workbook(RAW_IO_XLSX, read_only=True, data_only=True)
    panels, zlong, sectors = [], [], None
    for year in range(YEAR_MIN, YEAR_MAX + 1):
        ws = wb[str(year)]
        df, Z = parse_one_sheet(ws, year)
        panels.append(df)
        if sectors is None:
            sectors = df[["sector", "name"]].copy()
        ii, jj = np.nonzero(np.ones_like(Z, dtype=bool))
        zlong.append(pd.DataFrame({"year": year, "i": ii + 1, "j": jj + 1, "z": Z[ii, jj]}))
    wb.close()
    panel = pd.concat(panels, ignore_index=True)
    zl = pd.concat(zlong, ignore_index=True)
    panel.to_csv(DATA_DERIVED / "01_io_panel.csv", index=False, encoding="utf-8-sig")
    zl.to_csv(DATA_DERIVED / "01_Z_long.csv", index=False, encoding="utf-8-sig")
    sectors.to_csv(DATA_DERIVED / "00_sectors.csv", index=False, encoding="utf-8-sig")
    log.info(f"面板行数={len(panel)}（预期 {N_SECTORS*(YEAR_MAX-YEAR_MIN+1)}），"
             f"Z 长表行数={len(zl)}，部门数={panel.sector.nunique()}")
    log.info(f"样例：1981 年部门1 总产出={panel.query('year==1981 and sector==1').GO.iloc[0]:,.1f} 万元")
    log.info("01_parse_io 完成")


if __name__ == "__main__":
    main()
