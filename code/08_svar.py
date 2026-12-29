# -*- coding: utf-8 -*-
"""08_svar.py —— 四变量贝叶斯SVAR：出口、消费、投资与实际GDP增长。

变量顺序（递归识别，小国开放经济假设）：
    y1 = 实际出口增长率 gE（外部需求冲击先影响出口）
    y2 = 实际消费增长率 gC（国内消费）
    y3 = 实际资本形成增长率 gI（国内投资）
    y4 = 实际GDP增长率（总量产出）
模型：VAR(2)+常数；正态—逆Wishart共轭先验（S0=0.5·diag(Σ_OLS), ν0=6, V0=0.01I）；
      下三角Cholesky分解作为当期冲击矩阵；2000个后验抽样，随机种子20240101。
输出：
  table7_fevd.csv            预测误差方差分解（horizon=8，中位数与68%区间）
  table7c_irf.csv            脉冲响应与累积脉冲响应（horizon 0..8）
  table8_structural_shocks.csv  结构冲击估计（e_t × Ls 对角元，换算为百分点；中位数与68%区间）
  code/output/svar_draws.npz   后验抽样存档（供作图与复核）
"""
import numpy as np
import pandas as pd
from scipy.stats import invwishart

from config import OUT_TABLES, DATA_DERIVED, CODE_DIR, SEED, N_SVAR_DRAWS, SVAR_LAGS, SVAR_HORIZON, get_logger

log = get_logger("08_svar")
SHOCKS = ["出口冲击", "消费冲击", "投资冲击", "GDP自身冲击"]
VARS = ["出口增长", "消费增长", "投资增长", "GDP增长"]


def build_series():
    cd = pd.read_csv(DATA_DERIVED / "02_country_demand.csv")
    Y = cd[["year", "gE", "gC", "gI", "gdp_growth"]].dropna().reset_index(drop=True)
    return Y


def main():
    Ydf = build_series()
    years_all = Ydf.year.values
    Y = Ydf[["gE", "gC", "gI", "gdp_growth"]].values
    T, n = Y.shape
    assert (T, n) == (42, 4), (T, n)
    lag = SVAR_LAGS
    X = np.column_stack([np.ones(T - lag)] + [Y[lag - l:T - l] for l in range(1, lag + 1)])
    Yd = Y[lag:]
    k = X.shape[1]
    Bh = np.linalg.lstsq(X, Yd, rcond=None)[0]
    E = Yd - X @ Bh
    Sig = E.T @ E / (len(Yd) - k)

    B0 = np.zeros((k, n))
    V0 = np.eye(k) * 0.01
    S0 = np.diag(np.diag(Sig)) * 0.5
    nu0 = 6.0
    V0i = np.linalg.inv(V0)
    Vn = np.linalg.inv(V0i + X.T @ X)
    Bn = Vn @ (V0i @ B0 + X.T @ Yd)
    Sn = S0 + Yd.T @ Yd + B0.T @ V0i @ B0 - Bn.T @ np.linalg.inv(Vn) @ Bn
    nun = nu0 + len(Yd)
    LV = np.linalg.cholesky(Vn)

    rng = np.random.default_rng(SEED)
    N = N_SVAR_DRAWS
    H = SVAR_HORIZON
    fe_store = np.zeros((N, n, n))
    irf_store = np.zeros((N, H + 1, n, n))
    cum_store = np.zeros((N, H + 1, n, n))
    e_store = None
    diag_store = np.zeros((N, n))
    yss = years_all[lag:]

    for it in range(N):
        S = invwishart.rvs(df=nun, scale=Sn, random_state=rng)
        Ls = np.linalg.cholesky(S)
        diag_store[it] = np.diag(Ls)
        Bdraw = Bn + LV @ rng.standard_normal((k, n)) @ Ls.T
        B1 = Bdraw[1:1 + n].T
        B2 = Bdraw[1 + n:1 + 2 * n].T
        F = np.zeros((n * lag, n * lag))
        F[:n, :n] = B1
        F[:n, n:] = B2
        F[n:, :n] = np.eye(n)
        Hfull = max(H, len(Yd) - 1)
        Phi = np.eye(n * lag)
        irf_full = np.zeros((Hfull + 1, n, n))
        for h in range(Hfull + 1):
            irf_full[h] = Phi[:n, :n] @ Ls
            Phi = F @ Phi
        irf_store[it] = irf_full[:H + 1]
        cum_store[it] = np.cumsum(irf_full[:H + 1], axis=0)
        mse = np.sum(irf_full[:H + 1] @ irf_full[:H + 1].transpose(0, 2, 1), axis=0)
        den = np.diag(mse)
        fe_store[it] = np.array([[np.sum(irf_full[:H + 1, i, j] ** 2) / den[i]
                                  for j in range(n)] for i in range(n)])
        # 结构性冲击 e_t = Ls^{-1} u_t
        e = np.linalg.solve(Ls, E.T)          # n × Td
        if e_store is None:
            e_store = np.zeros((N, n, e.shape[1]))
        e_store[it] = e

    # ---------- 表7：FEVD（h=8）
    rows = []
    for i in range(n):
        for j in range(n):
            x = fe_store[:, i, j] * 100
            rows.append({"variable": VARS[i], "shock": SHOCKS[j], "median_pct": np.median(x),
                         "p16": np.percentile(x, 16), "p84": np.percentile(x, 84)})
            if i == 3:
                log.info(f"GDP增长 <- {SHOCKS[j]}: {np.median(x):.1f}% [{np.percentile(x,16):.1f}, {np.percentile(x,84):.1f}]")
    pd.DataFrame(rows).to_csv(OUT_TABLES / "table7_fevd.csv", index=False, encoding="utf-8-sig")

    # ---------- 表7c：IRF 与累积IRF
    rows = []
    for i in range(n):
        for j in range(n):
            for h in range(H + 1):
                x = irf_store[:, h, i, j]
                xc = cum_store[:, h, i, j]
                rows.append({"variable": VARS[i], "shock": SHOCKS[j], "horizon": h,
                             "median": np.median(x), "p16": np.percentile(x, 16), "p84": np.percentile(x, 84),
                             "cum_median": np.median(xc), "cum_p16": np.percentile(xc, 16),
                             "cum_p84": np.percentile(xc, 84)})
    pd.DataFrame(rows).to_csv(OUT_TABLES / "table7c_irf.csv", index=False, encoding="utf-8-sig")

    # ---------- 表8：结构性冲击估计（中位数，单位：百分点）
    years_d = years_all[lag:]
    rows = []
    for j in range(n):
        x = e_store[:, j, :] * diag_store[:, j, None] * 100
        for t, yr in enumerate(years_d):
            rows.append({"shock": SHOCKS[j], "year": int(yr), "median_pp": np.median(x[:, t]),
                         "p16_pp": np.percentile(x[:, t], 16), "p84_pp": np.percentile(x[:, t], 84)})
    es = pd.DataFrame(rows)
    es.to_csv(OUT_TABLES / "table8_structural_shocks.csv", index=False, encoding="utf-8-sig")
    wide = es.pivot(index="year", columns="shock", values="median_pp")
    for yr in [2007, 2008, 2009, 2010, 2015, 2019, 2020, 2021, 2023]:
        if yr in wide.index:
            log.info(f"{yr}: 出口{wide.loc[yr, '出口冲击']:.2f}, 消费{wide.loc[yr, '消费冲击']:.2f}, "
                     f"投资{wide.loc[yr, '投资冲击']:.2f}, GDP自身{wide.loc[yr, 'GDP自身冲击']:.2f} (百分点)")
    log.info(f"08_svar 完成：N_draws={N}, seed={SEED}")
    np.savez(CODE_DIR / "output" / "svar_draws.npz", fe=fe_store, cum=cum_store,
             e=e_store, diag=diag_store, years=np.array(years_d), actual=Yd[:, 3])


if __name__ == "__main__":
    main()
