"""Bayesian marketing mix model (MMM) calibrated with a geo lift test, and budget allocation.

Model for national daily installs y_t (NumPyro, NUTS):

    y_t      ~ LogNormal(log mu_t, sigma)
    mu_t     = S_t * (base_t + sum_c beta_c * hill(a_{c,t}; K_c, s_c))
    S_t      = exp(day-of-week + annual Fourier terms)          (multiplicative seasonality)
    base_t   = b0 * exp(g * t / 365)                            (organic trend)
    a_{c,t}  = geometric adstock of spend with decay d_c, in units of the channel's average steady-state adstock

The channel tested in the geo holdout is modeled as two spend series, treated and control geos, each weighted by
its market share. That keeps the national model correct during the test, when the channel was off in half the
market, and lets the model state how many installs the test should have lost. Calibration adds that number as an
extra observation: lift_obs ~ Normal(lift_model, lift_se).

The structure mirrors the simulator (adstock, Hill curve, multiplicative seasonality), so this is a best case for an
MMM: errors come from identification and noise, not from a wrong functional form.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .simulator import SimulationResult, true_response_curve

N_LAGS = 42


@dataclass
class MMMData:
    dates: pd.DatetimeIndex
    y: np.ndarray                      # (T,) national installs
    channels: list[str]
    spend: np.ndarray                  # (C, T) national spend
    series_spend: np.ndarray           # (S, T) spend series fed to the model
    series_channel: np.ndarray         # (S,) channel index of each series
    series_weight: np.ndarray          # (S,) market share covered by each series (1 for national series)
    mean_spend: np.ndarray             # (C,) average national daily spend
    test_channel: str | None = None
    window: np.ndarray | None = None   # (T,) bool, days of the geo test
    treated_bau: np.ndarray | None = None  # (T,) business-as-usual spend of the treated geos (counterfactual)
    controls: np.ndarray | None = None     # (K, T) log of observed control variables (multiplicative)
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_sim(cls, sim: SimulationResult, pre_days: int = 120, demand_control: bool = False) -> "MMMData":
        panel = sim.panel
        channels = sim.channel_names
        nat = panel.groupby("date")[[f"spend_{c}" for c in channels] + ["installs"]].sum()
        dates = nat.index
        spend = nat[[f"spend_{c}" for c in channels]].to_numpy().T
        series, s_ch, s_w = [], [], []
        h = sim.config.holdout
        window = treated_bau = None
        for i, c in enumerate(channels):
            if h is not None and c == h.channel:
                by = panel.groupby(["treated", "date"])[f"spend_{c}"].sum().unstack("date")
                w_t = panel.groupby("geo").first().query("treated")["geo_weight"].sum()
                x_t, x_c = by.loc[True].to_numpy(), by.loc[False].to_numpy()
                series += [x_t, x_c]
                s_ch += [i, i]
                s_w += [w_t, 1 - w_t]
                window = np.asarray((dates >= pd.Timestamp(h.start)) & (dates <= pd.Timestamp(h.end)))
                pre = np.asarray((dates < pd.Timestamp(h.start)) & (dates >= pd.Timestamp(h.start) - pd.Timedelta(days=pre_days)))
                ratio = x_t[pre].sum() / x_c[pre].sum()
                treated_bau = np.where(window, x_c * ratio, x_t)
            else:
                series.append(spend[i])
                s_ch.append(i)
                s_w.append(1.0)
        return cls(dates=dates, y=nat["installs"].to_numpy(float), channels=channels, spend=spend,
                   series_spend=np.array(series), series_channel=np.array(s_ch), series_weight=np.array(s_w),
                   mean_spend=spend.mean(axis=1), test_channel=h.channel if h else None,
                   window=window, treated_bau=treated_bau,
                   controls=np.log(sim.demand_index.to_numpy())[None, :] if demand_control else None)


def _lags(x: np.ndarray, n_lags: int = N_LAGS) -> np.ndarray:
    """(..., T) -> (..., T, L) with x[t - l] (zero before the start)."""
    T = x.shape[-1]
    out = np.zeros(x.shape + (n_lags,))
    for lag in range(n_lags):
        out[..., lag:, lag] = x[..., : T - lag]
    return out


def _seasonal_design(dates: pd.DatetimeIndex, n_fourier: int = 2) -> np.ndarray:
    doy = dates.day_of_year.to_numpy()
    cols = []
    for k in range(1, n_fourier + 1):
        cols += [np.sin(2 * np.pi * k * doy / 365.25), np.cos(2 * np.pi * k * doy / 365.25)]
    return np.column_stack(cols)


def _hill(x, K, s):
    import jax.numpy as jnp

    xs = jnp.power(jnp.maximum(x, 1e-9), s)
    return xs / (xs + jnp.power(K, s))


def _model(lag_spend, series_channel, series_weight, mean_spend, fourier, dow, t_years, y=None,
           lift=None, lift_lags=None, lift_weight=None, lift_series=None, window=None, n_channels=5, y_scale=1.0, controls=None):
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    C = n_channels
    decay = numpyro.sample("decay", dist.Beta(2.0, 2.0).expand([C]))
    K = numpyro.sample("K", dist.LogNormal(0.0, 0.7).expand([C]))
    slope = numpyro.sample("slope", dist.LogNormal(0.0, 0.3).expand([C]))
    beta = numpyro.sample("beta", dist.HalfNormal(1.0).expand([C]))          # in units of y_scale
    b0 = numpyro.sample("b0", dist.LogNormal(jnp.log(0.5), 1.0))
    growth = numpyro.sample("growth", dist.Normal(0.0, 0.5))
    gamma = numpyro.sample("fourier", dist.Normal(0.0, 0.2).expand([fourier.shape[1]]))
    dow_raw = numpyro.sample("dow", dist.Normal(0.0, 0.2).expand([7]))
    sigma = numpyro.sample("sigma", dist.HalfNormal(0.2))

    powers = decay[:, None] ** jnp.arange(lag_spend.shape[-1])[None, :]          # (C, L)

    def response(lags, ch, weight):
        """beta * weight * hill(adstock / weight) for spend series with lag tensor (S, T, L)."""
        p = powers[ch]                                                           # (S, L)
        ad = jnp.einsum("stl,sl->st", lags, p)
        norm = mean_spend[ch] / (1 - decay[ch])                                  # (S,)
        a = ad / (weight[:, None] * norm[:, None])
        return beta[ch][:, None] * weight[:, None] * _hill(a, K[ch][:, None], slope[ch][:, None])

    contrib_series = response(lag_spend, series_channel, series_weight)          # (S, T)
    contrib = jnp.zeros((C, contrib_series.shape[1])).at[series_channel].add(contrib_series)
    dow_eff = dow_raw - dow_raw.mean()
    log_season = fourier @ gamma + dow_eff[dow]
    if controls is not None:
        coef = numpyro.sample("control_coef", dist.Normal(0.0, 1.0).expand([controls.shape[0]]))
        log_season = log_season + coef @ controls
    season = jnp.exp(log_season)
    base = b0 * jnp.exp(growth * t_years)
    mu = season * (base + contrib.sum(0))
    numpyro.deterministic("contrib", season[None, :] * contrib * y_scale)
    numpyro.deterministic("season", season)
    numpyro.sample("y", dist.LogNormal(jnp.log(mu), sigma), obs=y)

    if lift_lags is not None:
        ch = jnp.array([lift_series])
        w = jnp.array([lift_weight])
        bau = response(lift_lags[0][None], ch, w)[0]
        act = response(lift_lags[1][None], ch, w)[0]
        lift_model = jnp.sum(season * (bau - act) * window) * y_scale
        numpyro.deterministic("lift_model", lift_model)
        if lift is not None:
            numpyro.sample("lift_obs", dist.Normal(lift_model, lift[1]), obs=lift[0])


@dataclass
class MMMFit:
    data: MMMData
    samples: dict
    y_scale: float
    calibrated: bool

    def contributions(self) -> pd.DataFrame:
        """Posterior of each channel's total incremental installs over the whole period."""
        tot = self.samples["contrib"].sum(axis=2)  # (draws, C)
        return pd.DataFrame(tot, columns=self.data.channels)

    def curve(self, channel: str, spend_grid) -> np.ndarray:
        """Posterior draws of steady-state incremental installs/day at constant national spend (average season)."""
        i = self.data.channels.index(channel)
        s = self.samples
        grid = np.asarray(spend_grid, float)
        a = grid[None, :] / self.data.mean_spend[i]          # steady-state adstock in units of the average one
        K, sl = s["K"][:, i][:, None], s["slope"][:, i][:, None]
        h = a ** sl / (a ** sl + K ** sl)
        season_mean = s["season"].mean(axis=1)[:, None]
        return season_mean * s["beta"][:, i][:, None] * h * self.y_scale

    def marginal_cpi(self, channel: str, spend: float, eps: float = 1.0) -> np.ndarray:
        """Posterior draws of the cost of one more incremental install at a given daily spend."""
        c = self.curve(channel, [spend - eps, spend + eps])
        return 2 * eps / (c[:, 1] - c[:, 0])

    def summary(self, var: str) -> pd.DataFrame:
        v = self.samples[var]
        return pd.DataFrame({"mean": v.mean(0), "q05": np.quantile(v, 0.05, 0), "q95": np.quantile(v, 0.95, 0)},
                            index=self.data.channels if v.ndim == 2 and v.shape[1] == len(self.data.channels) else None)


def fit_mmm(data: MMMData, lift: tuple[float, float] | None = None, num_warmup: int = 800, num_samples: int = 800,
            num_chains: int = 2, seed: int = 0, progress_bar: bool = False,
            chain_method: str = "parallel") -> MMMFit:
    """Fit with NUTS. `lift` = (installs lost in the test window, standard error), from the geo experiment."""
    import jax
    import jax.numpy as jnp
    from numpyro.infer import MCMC, NUTS

    y_scale = float(data.y.mean())
    lag_spend = _lags(data.series_spend)
    t_years = np.arange(len(data.y)) / 365.25
    kwargs = dict(
        lag_spend=jnp.asarray(lag_spend), series_channel=jnp.asarray(data.series_channel),
        series_weight=jnp.asarray(data.series_weight), mean_spend=jnp.asarray(data.mean_spend),
        fourier=jnp.asarray(_seasonal_design(data.dates)), dow=jnp.asarray(data.dates.day_of_week.to_numpy()),
        t_years=jnp.asarray(t_years), n_channels=len(data.channels), y_scale=y_scale,
        controls=None if data.controls is None else jnp.asarray(data.controls),
    )
    if data.window is not None:
        i = data.channels.index(data.test_channel)
        treated_idx = int(np.flatnonzero(data.series_channel == i)[0])
        kwargs.update(
            lift_lags=jnp.asarray(_lags(np.stack([data.treated_bau, data.series_spend[treated_idx]]))),
            lift_weight=float(data.series_weight[treated_idx]), lift_series=i, window=jnp.asarray(data.window),
            lift=None if lift is None else (float(lift[0]), float(lift[1])),
        )
    mcmc = MCMC(NUTS(_model, target_accept_prob=0.9), num_warmup=num_warmup, num_samples=num_samples,
                num_chains=num_chains, chain_method=chain_method, progress_bar=progress_bar)
    mcmc.run(jax.random.PRNGKey(seed), y=jnp.asarray(data.y / y_scale), **kwargs)
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    fit = MMMFit(data, samples, y_scale, calibrated=lift is not None)
    fit.mcmc = mcmc
    return fit


# ---------------------------------------------------------------- budget allocation


def optimize_allocation(curves: dict, budget: float, bounds: dict) -> dict:
    """Maximize sum_c curves[c](spend_c) subject to sum spend = budget and per-channel bounds (SLSQP)."""
    from scipy.optimize import minimize

    names = list(curves)
    lo = np.array([bounds[n][0] for n in names])
    hi = np.array([bounds[n][1] for n in names])
    x0 = np.clip(np.full(len(names), budget / len(names)), lo, hi)
    x0 = x0 * budget / x0.sum()
    scale = budget

    def obj(x):
        return -sum(curves[n](x[i] * scale) for i, n in enumerate(names)) / 1000

    best = None
    for start in [x0, (lo + hi) / 2]:
        start = np.clip(start * budget / start.sum(), lo, hi) / scale
        res = minimize(obj, start, method="SLSQP", bounds=list(zip(lo / scale, hi / scale)),
                       constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1.0}],
                       options={"maxiter": 500, "ftol": 1e-10})
        if best is None or res.fun < best.fun:
            best = res
    return {n: float(best.x[i] * scale) for i, n in enumerate(names)}


def true_curves(sim: SimulationResult) -> dict:
    return {c.name: (lambda x, c=c: float(true_response_curve(c, x))) for c in sim.config.channels}


def model_curves(fit: MMMFit) -> dict:
    """Posterior-mean response curve of each channel as a callable."""
    def make(ch):
        return lambda x: float(fit.curve(ch, [x]).mean())
    return {ch: make(ch) for ch in fit.data.channels}


def total_installs(curves: dict, allocation: dict) -> float:
    return float(sum(curves[c](allocation[c]) for c in allocation))
