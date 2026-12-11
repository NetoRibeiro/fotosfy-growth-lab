"""Regression discontinuity: estimates, validity checks and plots' inputs.

The main estimator is `rdrobust` (Calonico, Cattaneo & Titiunik): local linear regression with
a triangular kernel, MSE-optimal bandwidth and robust bias-corrected confidence intervals.
A transparent local-linear implementation is included for bandwidth sensitivity and teaching.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def naive_difference(y, treated) -> float:
    y, treated = np.asarray(y, float), np.asarray(treated, bool)
    return float(y[treated].mean() - y[~treated].mean())


def local_linear(y, x, c: float, h: float, kernel: str = "triangular") -> dict:
    """Sharp RD by weighted least squares within bandwidth h: y ~ D + (x-c) + D*(x-c).

    Returns the jump at c with a heteroskedasticity-robust (HC1) standard error.
    """
    y, x = np.asarray(y, float), np.asarray(x, float)
    u = (x - c) / h
    keep = np.abs(u) <= 1
    y, x, u = y[keep], x[keep], u[keep]
    w = (1 - np.abs(u)) if kernel == "triangular" else np.ones_like(u)
    d = (x >= c).astype(float)
    X = np.column_stack([np.ones_like(x), d, x - c, d * (x - c)])
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], y * sw
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = yw - Xw @ beta
    bread = np.linalg.inv(Xw.T @ Xw)
    meat = (Xw * resid[:, None]).T @ (Xw * resid[:, None])
    n, k = Xw.shape
    vcov = bread @ meat @ bread * n / (n - k)
    se = float(np.sqrt(vcov[1, 1]))
    return {"h": h, "estimate": float(beta[1]), "se": se,
            "ci_low": float(beta[1] - 1.96 * se), "ci_high": float(beta[1] + 1.96 * se), "n": int(keep.sum())}


def rd(y, x, c: float, fuzzy=None, covs=None, h: float | None = None) -> dict:
    """rdrobust wrapper. Point estimate is the conventional one; CI and p-value are robust."""
    from rdrobust import rdrobust

    kwargs = {"c": c}
    if fuzzy is not None:
        kwargs["fuzzy"] = np.asarray(fuzzy, float)
    if covs is not None:
        kwargs["covs"] = covs
    if h is not None:
        kwargs["h"] = h
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = rdrobust(np.asarray(y, float), np.asarray(x, float), **kwargs)
    return {
        "estimate": float(r.coef.iloc[0, 0]),
        "se_robust": float(r.se.iloc[2, 0]),
        "ci_low": float(r.ci.iloc[2, 0]),
        "ci_high": float(r.ci.iloc[2, 1]),
        "p_value": float(r.pv.iloc[2, 0]),
        "h": float(r.bws.iloc[0, 0]),
        "n_effective": int(sum(r.N_h)),
    }


def bandwidth_sensitivity(y, x, c: float, bandwidths) -> pd.DataFrame:
    return pd.DataFrame([local_linear(y, x, c, h) for h in bandwidths]).set_index("h")


def placebo_cutoffs(y, x, c: float, placebos) -> pd.DataFrame:
    """RD at fake cutoffs, using only data on the same side of the real cutoff."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    rows = []
    for pc in placebos:
        side = x < c if pc < c else x >= c
        rows.append({"cutoff": pc, **rd(y[side], x[side], pc)})
    return pd.DataFrame(rows).set_index("cutoff")


def density_test(x, c: float) -> dict:
    """Cattaneo-Jansson-Ma density discontinuity test (manipulation check)."""
    from rddensity import rddensity

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = rddensity(X=np.asarray(x, float), c=c)
    return {"t": float(r.test["t_jk"]), "p_value": float(r.test["p_jk"]),
            "density_left": float(r.hat["left"]), "density_right": float(r.hat["right"])}


def covariate_balance(df: pd.DataFrame, covariates, x: str, c: float) -> pd.DataFrame:
    """Pre-determined covariates should not jump at the cutoff."""
    return pd.DataFrame({cov: rd(df[cov], df[x], c) for cov in covariates}).T


def binned_means(y, x, c: float, width: float = 2.0) -> pd.DataFrame:
    """Means of y in bins of x that never straddle the cutoff (for RD plots)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    edges = np.concatenate([np.arange(c, x.min() - width, -width)[::-1], np.arange(c + width, x.max() + width, width)])
    bins = pd.cut(x, edges, right=False)
    out = pd.DataFrame({"x": x, "y": y, "bin": bins}).groupby("bin", observed=True).agg(
        x=("x", "mean"), y=("y", "mean"), n=("y", "size"))
    return out[out["n"] >= 20].reset_index(drop=True)
