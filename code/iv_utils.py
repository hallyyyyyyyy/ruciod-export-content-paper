# -*- coding: utf-8 -*-
"""iv_utils.py —— 双向固定效应面板 OLS / 2SLS 工具（LSDV 虚拟变量 + 部门聚类标准误）。

2SLS 方差采用 GMM 夹心公式并乘小样本调整 (n-1)/(n-k)*G/(G-1)。
支持多个内生变量与多个工具变量（恰好识别或过度识别）。
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm


def _dummies(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(df[["sector", "year"]].astype(str), drop_first=True, dtype=float)


def ols_fe(df: pd.DataFrame, y: str, xs, controls, cluster: str = "sector"):
    """双向固定效应 OLS；xs 可为字符串或列表。"""
    xs = [xs] if isinstance(xs, str) else list(xs)
    d = df.dropna(subset=[y, *xs, *controls]).reset_index(drop=True)
    D = _dummies(d)
    X = sm.add_constant(pd.concat([d[[*xs, *controls]], D], axis=1), has_constant="add")
    res = sm.OLS(d[y].astype(float), X.astype(float)).fit(
        cov_type="cluster", cov_kwds={"groups": d[cluster]})
    out = dict(n=int(len(d)), k=int(X.shape[1]), r2=float(res.rsquared),
               params=res.params, bse=res.bse, tvalues=res.tvalues, res=res)
    if len(xs) == 1:
        x = xs[0]
        out.update(coef=float(res.params[x]), se=float(res.bse[x]), t=float(res.tvalues[x]))
    return out


def first_stage(df: pd.DataFrame, endog: str, instr, controls, cluster: str = "sector"):
    instr = [instr] if isinstance(instr, str) else list(instr)
    d = df.dropna(subset=[endog, *instr, *controls]).reset_index(drop=True)
    D = _dummies(d)
    X = sm.add_constant(pd.concat([d[[*instr, *controls]], D], axis=1), has_constant="add")
    res = sm.OLS(d[endog].astype(float), X.astype(float)).fit(
        cov_type="cluster", cov_kwds={"groups": d[cluster]})
    out = dict(n=int(len(d)), params=res.params, bse=res.bse, tvalues=res.tvalues,
               r2=float(res.rsquared))
    if len(instr) == 1:
        z = instr[0]
        out.update(coef=float(res.params[z]), se=float(res.bse[z]),
                   t=float(res.tvalues[z]), F=float(res.tvalues[z] ** 2))
    return out


def iv2sls_fe(df: pd.DataFrame, y: str, endog, instr, controls, cluster: str = "sector"):
    """双向固定效应 2SLS，聚类稳健 GMM 夹心方差（含小样本调整）。"""
    endog = [endog] if isinstance(endog, str) else list(endog)
    instr = [instr] if isinstance(instr, str) else list(instr)
    d = df.dropna(subset=[y, *endog, *instr, *controls]).reset_index(drop=True)
    D = _dummies(d)
    Xd = pd.concat([d[[*endog, *controls]], D], axis=1)
    Zd = pd.concat([d[[*instr, *controls]], D], axis=1)
    Xdf = sm.add_constant(Xd, has_constant="add")
    Zdf = sm.add_constant(Zd, has_constant="add")
    X = Xdf.values.astype(float)
    Z = Zdf.values.astype(float)
    yv = d[y].values.astype(float)
    k, n = X.shape[1], len(d)
    ZZinv = np.linalg.inv(Z.T @ Z)
    XZ = X.T @ Z
    bread = np.linalg.inv(XZ @ ZZinv @ XZ.T)
    beta = bread @ (XZ @ ZZinv @ (Z.T @ yv))
    u = yv - X @ beta
    meat = np.zeros((k, k))
    for _, idx in d.groupby(cluster).groups.items():
        pos = np.asarray(list(idx))
        score = bread @ (XZ @ ZZinv @ (Z[pos].T @ u[pos]))
        meat += np.outer(score, score)
    G = d[cluster].nunique()
    V = meat * ((n - 1) / (n - k)) * (G / (G - 1))
    se = np.sqrt(np.diag(V))
    names = list(Xdf.columns)
    params = {nm: (float(beta[i]), float(se[i])) for i, nm in enumerate(names)}
    out = dict(n=int(n), k=int(k), names=names, params=params, se_all=se,
               beta=beta, V=V)
    if len(endog) == 1:
        out.update(coef=params[endog[0]][0], se=params[endog[0]][1],
                   t=params[endog[0]][0] / params[endog[0]][1])
    return out
