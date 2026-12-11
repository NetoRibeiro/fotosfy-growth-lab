"""Geo-experiment analysis: diff-in-diff, event study, synthetic control, inference and power.

Setting: a channel is switched off in a set of treated geos during [start, end]. The estimand is
the channel's incremental installs in the treated geos while it was off (the ATT, reported as a
positive "installs lost" number so it reads as the channel's lift).

Geos differ a lot in size, and seasonality is multiplicative, so most estimators here work on
installs *normalized by market share* (installs / w_g). Under randomization both versions are
unbiased; normalizing makes geos comparable and cuts the variance. Results are converted back
to installs per treated geo-day by multiplying by the average treated weight.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class GeoData:
    """Panel reshaped to a geo x date matrix with geo attributes aligned to its rows."""

    Y: pd.DataFrame  # geo x date outcome
    weight: pd.Series
    treated: pd.Series
    country: pd.Series

    @classmethod
    def from_panel(cls, panel: pd.DataFrame, outcome: str = "installs") -> "GeoData":
        Y = panel.pivot(index="geo", columns="date", values=outcome).astype(float)
        attrs = panel.groupby("geo")[["geo_weight", "treated", "country"]].first().loc[Y.index]
        return cls(Y, attrs["geo_weight"], attrs["treated"].astype(bool), attrs["country"])

    def masks(self, start, end, pre_days: int):
        dates = self.Y.columns
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        pre = (dates < start) & (dates >= start - pd.Timedelta(days=pre_days))
        post = (dates >= start) & (dates <= end)
        return np.asarray(pre), np.asarray(post)

    def normalized(self) -> pd.DataFrame:
        """Installs per unit of market share, rescaled to an average treated geo."""
        return self.Y.div(self.weight, axis=0) * self.weight[self.treated].mean()


@dataclass
class Estimate:
    method: str
    lost_per_geo_day: float  # incremental installs per treated geo per day (positive = channel helps)
    n_treated: int
    se: float = np.nan
    ci_low: float = np.nan
    ci_high: float = np.nan

    @property
    def lost_per_day(self) -> float:
        return self.lost_per_geo_day * self.n_treated

    def as_row(self) -> dict:
        return {
            "method": self.method,
            "installs lost / treated geo / day": self.lost_per_geo_day,
            "installs lost / day (all treated)": self.lost_per_day,
            "SE": self.se,
            "CI low": self.ci_low,
            "CI high": self.ci_high,
        }


# ------------------------------------------------------------------ point estimators


def _did(Y: np.ndarray, treated: np.ndarray, pre: np.ndarray, post: np.ndarray) -> float:
    """2x2 difference in means. Returns installs *lost* (control change minus treated change)."""
    t, c = Y[treated], Y[~treated]
    return (c[:, post].mean() - c[:, pre].mean()) - (t[:, post].mean() - t[:, pre].mean())


def naive_post_difference(geo: GeoData, start, end) -> Estimate:
    """Control mean minus treated mean during the test. Ignores pre-existing differences."""
    _, post = geo.masks(start, end, pre_days=0)
    Y, tr = geo.Y.to_numpy(), geo.treated.to_numpy()
    lost = Y[~tr][:, post].mean() - Y[tr][:, post].mean()
    return Estimate("naive post difference", lost, int(tr.sum()))


def did(geo: GeoData, start, end, pre_days: int = 56, normalize: bool = True) -> Estimate:
    pre, post = geo.masks(start, end, pre_days)
    Y = geo.normalized() if normalize else geo.Y
    lost = _did(Y.to_numpy(), geo.treated.to_numpy(), pre, post)
    name = "DiD, normalized" if normalize else "DiD, levels"
    return Estimate(name, lost, int(geo.treated.sum()))


def _long(geo: GeoData, start, end, pre_days, normalize, extra_post_days=0):
    pre, post = geo.masks(start, end, pre_days)
    keep = pre | post
    if extra_post_days:
        dates = geo.Y.columns
        keep |= np.asarray((dates > pd.Timestamp(end)) & (dates <= pd.Timestamp(end) + pd.Timedelta(days=extra_post_days)))
    Y = (geo.normalized() if normalize else geo.Y).loc[:, keep]
    long = Y.stack().rename("y").reset_index()
    long["treated"] = geo.treated.loc[long["geo"]].to_numpy().astype(int)
    long["post"] = ((long["date"] >= pd.Timestamp(start)) & (long["date"] <= pd.Timestamp(end))).astype(int)
    long["treat_post"] = long["treated"] * long["post"]
    long["geo"] = long["geo"].astype("string")
    long["day"] = (long["date"] - long["date"].min()).dt.days.astype("int64")
    return long


def twfe(geo: GeoData, start, end, pre_days: int = 56, normalize: bool = True) -> Estimate:
    """Two-way fixed effects (geo + date), SEs clustered by geo. Equals the 2x2 DiD here
    (balanced panel, single start date), but gives regression-based inference."""
    import pyfixest as pf

    long = _long(geo, start, end, pre_days, normalize)
    fit = pf.feols("y ~ treat_post | geo + day", data=long, vcov={"CRV1": "geo"})
    coef, se = float(fit.coef()["treat_post"]), float(fit.se()["treat_post"])
    lo, hi = fit.confint().loc["treat_post"]
    return Estimate("TWFE, geo-clustered SE", -coef, int(geo.treated.sum()), se, -hi, -lo)


def event_study(geo: GeoData, start, end, pre_days: int = 56, after_days: int = 42,
                normalize: bool = True) -> pd.DataFrame:
    """Weekly treated-vs-control gaps relative to the week before the test (week -1 = 0).

    Pre-period weeks near zero support parallel trends; weeks after `end` show carryover.
    Values are installs lost per treated geo per day.
    """
    import pyfixest as pf

    long = _long(geo, start, end, pre_days, normalize, extra_post_days=after_days)
    long["rel_week"] = ((long["date"] - pd.Timestamp(start)).dt.days // 7).astype(int)
    fit = pf.feols("y ~ i(rel_week, treated, ref=-1) | geo + day", data=long, vcov={"CRV1": "geo"})
    ci = fit.confint()
    out = pd.DataFrame({"coef": fit.coef(), "ci_low": ci.iloc[:, 0], "ci_high": ci.iloc[:, 1]})
    out["rel_week"] = [int(s.split("::")[1].split(":")[0]) for s in out.index]
    ref = pd.DataFrame({"coef": [0.0], "ci_low": [0.0], "ci_high": [0.0], "rel_week": [-1]})
    out = pd.concat([out, ref]).set_index("rel_week").sort_index()
    # Flip sign so that positive = installs lost because the channel was off.
    lost = pd.DataFrame({"lost": -out["coef"], "ci_low": -out["ci_high"], "ci_high": -out["ci_low"]})
    lost["period"] = np.select(
        [lost.index < 0, lost.index * 7 <= (pd.Timestamp(end) - pd.Timestamp(start)).days],
        ["pre", "test"], "after",
    )
    return lost


def synthetic_control(geo: GeoData, start, end, pre_days: int = 120) -> tuple[Estimate, pd.DataFrame]:
    """Treated total built as a non-negative combination of control geos fit on the pre-period.

    Returns the estimate and a daily frame with actual and synthetic treated installs.
    """
    from scipy.optimize import nnls

    pre, post = geo.masks(start, end, pre_days)
    Y, tr = geo.Y.to_numpy(), geo.treated.to_numpy()
    target, donors = Y[tr].sum(axis=0), Y[~tr]
    weights, _ = nnls(donors[:, pre].T, target[pre])
    synthetic = weights @ donors
    lost_per_day = float((synthetic[post] - target[post]).mean())
    pre_rmse = float(np.sqrt(np.mean((synthetic[pre] - target[pre]) ** 2)))
    daily = pd.DataFrame({"actual": target, "synthetic": synthetic}, index=geo.Y.columns)
    est = Estimate("synthetic control", lost_per_day / tr.sum(), int(tr.sum()))
    daily.attrs["pre_rmse"] = pre_rmse
    daily.attrs["n_donors_used"] = int((weights > 1e-9).sum())
    return est, daily


# ------------------------------------------------------------------ inference and power


def _permute_within_country(treated: np.ndarray, country: np.ndarray, rng) -> np.ndarray:
    out = np.empty_like(treated)
    for c in np.unique(country):
        idx = np.flatnonzero(country == c)
        out[idx] = rng.permutation(treated[idx])
    return out


def randomization_inference(geo: GeoData, start, end, pre_days: int = 56, n_perm: int = 2000,
                            seed: int = 0) -> dict:
    """Re-run the normalized DiD under every reshuffle of who was treated (within country).

    Valid because treatment *was* randomized by country: the p-value needs no model of the errors.
    Normalization is held at the actual treated group's average weight so units stay comparable.
    """
    rng = np.random.default_rng(seed)
    pre, post = geo.masks(start, end, pre_days)
    Yn = geo.normalized().to_numpy()
    tr, country = geo.treated.to_numpy(), geo.country.to_numpy()
    observed = _did(Yn, tr, pre, post)
    null = np.array([_did(Yn, _permute_within_country(tr, country, rng), pre, post) for _ in range(n_perm)])
    p_value = float((np.sum(np.abs(null) >= abs(observed)) + 1) / (n_perm + 1))
    return {"observed": observed, "null": null, "p_value": p_value}


def placebo_estimates(geo: GeoData, before, window_days: int, pre_days: int = 56,
                      n_placebos: int = 300, seed: int = 0) -> np.ndarray:
    """Fake tests on data before `before` (no treatment there): random start, random assignment.

    The spread of these estimates is the noise floor of the design for a given test length.
    """
    rng = np.random.default_rng(seed)
    dates = geo.Y.columns
    first = dates[0] + pd.Timedelta(days=pre_days)
    last = pd.Timestamp(before) - pd.Timedelta(days=window_days)
    candidates = dates[(dates >= first) & (dates <= last)]
    if len(candidates) == 0:
        raise ValueError("not enough history before `before` for this window")
    Yn = geo.normalized().to_numpy()
    tr, country = geo.treated.to_numpy(), geo.country.to_numpy()
    out = np.empty(n_placebos)
    for i in range(n_placebos):
        start = candidates[rng.integers(len(candidates))]
        pre = np.asarray((dates < start) & (dates >= start - pd.Timedelta(days=pre_days)))
        post = np.asarray((dates >= start) & (dates < start + pd.Timedelta(days=window_days)))
        out[i] = _did(Yn, _permute_within_country(tr, country, rng), pre, post)
    return out


def minimum_detectable_effect(placebo: np.ndarray, alpha: float = 0.05, power: float = 0.8) -> float:
    """MDE for a two-sided test: (z_{1-alpha/2} + z_power) x noise SD."""
    from scipy.stats import norm

    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * np.std(placebo, ddof=1))
