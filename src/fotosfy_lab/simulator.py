"""Simulated user-acquisition (UA) environment for Fotosfy, a photo app planned for launch.

Every number produced here is synthetic. What makes the simulator useful is that its causal
structure is known: each channel's true carryover (adstock), saturation curve and incremental
contribution are returned next to the observed data, so forecasting and causal estimators can
be scored against the truth instead of against another model.

Data-generating process, per geo g, day t and paid channel c:

    adstock[g,t,c]  = spend[g,t,c] + decay_c * adstock[g,t-1,c]
    contrib[g,t,c]  = max_installs_c * w_g * demand[g,t] * hill(adstock[g,t,c] / w_g; K_c, s_c)
    baseline[g,t]   = organic_base * w_g * trend[t] * demand[g,t]
    mu[g,t]         = baseline[g,t] + sum_c contrib[g,t,c]
    installs[g,t]   ~ Poisson(mu[g,t] * lognormal noise with mean 1)
    trials[g,t]     ~ Binomial(installs[g,t], p_trial[country])
    paid[g,t]       ~ Binomial(trials[g,t - trial_days], p_convert[country])
    revenue[g,t]    = paid[g,t] * first_payment_usd[country]

w_g is the geo's share of the total market, so dividing adstocked spend by w_g expresses it in
"national-equivalent" dollars and the same K_c applies to every geo.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ChannelParams:
    """True parameters of one paid channel. Spend and K are national USD per day."""

    name: str
    base_daily_spend: float
    adstock_decay: float
    half_saturation: float
    hill_slope: float
    max_installs: float
    spend_volatility: float = 0.25
    pulsed: bool = False  # flighted campaigns (weeks on / weeks off) instead of always-on


@dataclass(frozen=True)
class CountryParams:
    """Market and funnel assumptions for one launch country (hypothetical figures)."""

    code: str
    n_geos: int
    market_share: float
    p_trial: float
    p_convert: float
    first_payment_usd: float


@dataclass(frozen=True)
class GeoHoldout:
    """Geo experiment: switch one channel off in a random half of the geos of each country."""

    channel: str
    start: str
    end: str  # inclusive
    treated_share: float = 0.5
    seed: int = 7


DEFAULT_CHANNELS: tuple[ChannelParams, ...] = (
    ChannelParams("search", 900, 0.10, 1200, 1.2, 1100, 0.15),
    ChannelParams("social", 1100, 0.35, 1500, 1.0, 1400, 0.25),
    ChannelParams("video", 600, 0.55, 1400, 1.4, 700, 0.30, pulsed=True),
    ChannelParams("ad_network", 500, 0.15, 400, 0.9, 450, 0.25),
    ChannelParams("influencer", 300, 0.65, 900, 1.6, 400, 0.40, pulsed=True),
)

DEFAULT_COUNTRIES: tuple[CountryParams, ...] = (
    CountryParams("BR", 16, 0.40, 0.30, 0.25, 14.99),
    CountryParams("MX", 10, 0.20, 0.28, 0.22, 19.99),
    CountryParams("US", 8, 0.25, 0.38, 0.40, 39.99),
    CountryParams("ES", 6, 0.15, 0.33, 0.32, 29.99),
)

# Mon..Sun: a photo app is used more on weekends.
WEEKLY_PATTERN = np.array([0.92, 0.90, 0.92, 0.97, 1.03, 1.15, 1.11])


@dataclass(frozen=True)
class SimulationConfig:
    start: str = "2027-01-04"  # a Monday; dates are illustrative (planned launch)
    n_days: int = 730
    seed: int = 42
    channels: tuple[ChannelParams, ...] = DEFAULT_CHANNELS
    countries: tuple[CountryParams, ...] = DEFAULT_COUNTRIES
    organic_base: float = 1500.0  # national organic installs/day at launch, average season
    organic_growth: float = 0.25  # yearly log-growth of organic demand
    annual_amplitude: float = 0.15  # December holiday peak
    install_noise_sd: float = 0.08
    geo_spend_noise_sd: float = 0.20
    geo_channel_mix_sd: float = 0.30
    trial_days: int = 7
    # Unobserved national demand shocks (press, virality): AR(1) on log demand with this stationary sd.
    # Off by default. Channels listed in spend_demand_elasticity raise spend when demand is up (e.g. search
    # auto-bidding captures more queries), which confounds a naive MMM.
    demand_shock_sd: float = 0.0
    demand_shock_phi: float = 0.9
    spend_demand_elasticity: tuple[tuple[str, float], ...] = ()
    demand_index_noise_sd: float = 0.03
    holdout: GeoHoldout | None = field(
        default_factory=lambda: GeoHoldout("social", "2028-09-04", "2028-10-15")
    )


@dataclass
class SimulationResult:
    config: SimulationConfig
    panel: pd.DataFrame  # observed data: one row per geo x date
    truth: pd.DataFrame  # expected baseline and per-channel contributions, same rows
    holdout_truth: dict | None
    # Observed, noisy index of the unobserved demand shocks (like app-store search interest); None if shocks are off.
    demand_index: pd.Series | None = None

    @property
    def channel_names(self) -> list[str]:
        return [c.name for c in self.config.channels]

    def national(self) -> pd.DataFrame:
        """Daily national totals of the observed data."""
        cols = [f"spend_{c}" for c in self.channel_names] + [
            "installs", "trials", "paid_subs", "revenue"
        ]
        return self.panel.groupby("date")[cols].sum()


def geometric_adstock(x: np.ndarray, decay: float) -> np.ndarray:
    """Geometric carryover along the last axis: a_t = x_t + decay * a_{t-1}."""
    out = np.empty_like(x, dtype=float)
    carry = np.zeros(x.shape[:-1])
    for t in range(x.shape[-1]):
        carry = x[..., t] + decay * carry
        out[..., t] = carry
    return out


def hill(x: np.ndarray, half_saturation: float, slope: float) -> np.ndarray:
    """Hill saturation in [0, 1): reaches 0.5 at x = half_saturation."""
    x = np.maximum(x, 0.0)
    xs = x**slope
    return xs / (xs + half_saturation**slope)


def true_response_curve(channel: ChannelParams, national_daily_spend) -> np.ndarray:
    """Steady-state incremental installs/day for a constant national spend, average season.

    Assumes spend is spread across geos in proportion to market size, so it ignores the
    geo-level spend noise; good enough as the "true curve" for budget-allocation benchmarks.
    """
    spend = np.asarray(national_daily_spend, dtype=float)
    steady_adstock = spend / (1.0 - channel.adstock_decay)
    return channel.max_installs * hill(steady_adstock, channel.half_saturation, channel.hill_slope)


def _geo_table(cfg: SimulationConfig, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for country in cfg.countries:
        sizes = rng.lognormal(0.0, 0.6, country.n_geos)
        weights = country.market_share * sizes / sizes.sum()
        for i, w in enumerate(weights, start=1):
            rows.append({"geo": f"{country.code}-{i:02d}", "country": country.code, "geo_weight": w})
    geos = pd.DataFrame(rows)
    geos["geo_weight"] /= geos["geo_weight"].sum()
    return geos


def _demand(cfg: SimulationConfig, dates: pd.DatetimeIndex) -> np.ndarray:
    weekly = WEEKLY_PATTERN / WEEKLY_PATTERN.mean()
    doy = dates.day_of_year.to_numpy()
    annual = 1.0 + cfg.annual_amplitude * np.cos(2 * np.pi * (doy - 355) / 365.25)
    annual += 0.05 * np.cos(2 * np.pi * (doy - 196) / 365.25)  # smaller mid-year travel bump
    return weekly[dates.day_of_week.to_numpy()] * annual


def _national_spend(cfg: SimulationConfig, rng: np.random.Generator) -> np.ndarray:
    """National spend per channel and day, shape (C, T)."""
    T = cfg.n_days
    spend = np.empty((len(cfg.channels), T))
    phi = 0.95
    for i, ch in enumerate(cfg.channels):
        # Slow-moving budget changes: AR(1) on log scale with stationary sd = volatility.
        shocks = rng.normal(0.0, ch.spend_volatility * np.sqrt(1 - phi**2), T)
        level = np.empty(T)
        level[0] = rng.normal(0.0, ch.spend_volatility)
        for t in range(1, T):
            level[t] = phi * level[t - 1] + shocks[t]
        multiplier = np.exp(level - ch.spend_volatility**2 / 2)
        if ch.pulsed:
            n_weeks = -(-T // 7)
            on = rng.random(n_weeks) < 0.5
            multiplier = multiplier * np.repeat(on, 7)[:T] * 2.0
        spend[i] = ch.base_daily_spend * multiplier
    return spend


def _expected(cfg, spend, weights, demand, trend):
    """Expected baseline and per-channel contributions for a spend array of shape (G, T, C)."""
    w = weights[:, None]
    baseline = cfg.organic_base * w * trend[None, :] * demand
    contrib = np.empty_like(spend)
    for i, ch in enumerate(cfg.channels):
        ad = geometric_adstock(spend[:, :, i], ch.adstock_decay)
        contrib[:, :, i] = (
            ch.max_installs * w * demand * hill(ad / w, ch.half_saturation, ch.hill_slope)
        )
    return baseline, contrib


def simulate(cfg: SimulationConfig | None = None) -> SimulationResult:
    cfg = cfg or SimulationConfig()
    rng = np.random.default_rng(cfg.seed)
    dates = pd.date_range(cfg.start, periods=cfg.n_days, freq="D")
    geos = _geo_table(cfg, rng)
    G, T, C = len(geos), cfg.n_days, len(cfg.channels)
    weights = geos["geo_weight"].to_numpy()
    channel_names = [c.name for c in cfg.channels]

    # Spend: national budget split by market size, a persistent geo x channel mix and daily noise.
    national = _national_spend(cfg, rng)
    shock = np.ones(T)
    demand_index = None
    if cfg.demand_shock_sd > 0:
        srng = np.random.default_rng([cfg.seed, 1])  # separate stream: other draws stay identical
        phi, sd = cfg.demand_shock_phi, cfg.demand_shock_sd
        z = np.empty(T)
        z[0] = srng.normal(0.0, sd)
        for t in range(1, T):
            z[t] = phi * z[t - 1] + srng.normal(0.0, sd * np.sqrt(1 - phi**2))
        shock = np.exp(z - sd**2 / 2)
        demand_index = pd.Series(shock * srng.lognormal(0.0, cfg.demand_index_noise_sd, T), index=dates,
                                 name="demand_index")
        for name, elasticity in cfg.spend_demand_elasticity:
            i = channel_names.index(name)
            national[i] = national[i] * np.exp(elasticity * z - (elasticity * sd) ** 2 / 2)
    sd_mix, sd_day = cfg.geo_channel_mix_sd, cfg.geo_spend_noise_sd
    mix = rng.lognormal(-sd_mix**2 / 2, sd_mix, (G, 1, C))
    daily = rng.lognormal(-sd_day**2 / 2, sd_day, (G, T, C))
    spend = weights[:, None, None] * national.T[None, :, :] * mix * daily

    # Geo-level demand: shared seasonality with a small persistent geo-specific amplitude.
    geo_amp = rng.normal(1.0, 0.15, (G, 1))
    demand = (1.0 + geo_amp * (_demand(cfg, dates)[None, :] - 1.0)) * shock[None, :]
    trend = np.exp(cfg.organic_growth * np.arange(T) / 365.25)

    treated = np.zeros(G, dtype=bool)
    holdout_truth = None
    if cfg.holdout is not None:
        h = cfg.holdout
        if h.channel not in channel_names:
            raise ValueError(f"unknown holdout channel {h.channel!r}")
        hrng = np.random.default_rng(h.seed)
        for code in geos["country"].unique():
            idx = np.flatnonzero(geos["country"].to_numpy() == code)
            n_treat = int(round(h.treated_share * len(idx)))
            treated[hrng.choice(idx, n_treat, replace=False)] = True
        window = (dates >= pd.Timestamp(h.start)) & (dates <= pd.Timestamp(h.end))
        if not window.any():
            raise ValueError("holdout window is outside the simulated period")
        c_idx = channel_names.index(h.channel)
        spend_bau = spend.copy()  # business as usual: the counterfactual
        spend[np.ix_(treated, window, [c_idx])] = 0.0
        _, contrib_bau = _expected(cfg, spend_bau, weights, demand, trend)

    baseline, contrib = _expected(cfg, spend, weights, demand, trend)
    mu = baseline + contrib.sum(axis=2)

    noise_sd = cfg.install_noise_sd
    installs = rng.poisson(mu * rng.lognormal(-noise_sd**2 / 2, noise_sd, mu.shape))

    country_of = geos["country"].to_numpy()
    cparams = {c.code: c for c in cfg.countries}
    p_trial = np.array([cparams[c].p_trial for c in country_of])[:, None]
    p_convert = np.array([cparams[c].p_convert for c in country_of])[:, None]
    price = np.array([cparams[c].first_payment_usd for c in country_of])[:, None]
    trials = rng.binomial(installs, p_trial)
    trials_due = np.zeros_like(trials)
    trials_due[:, cfg.trial_days:] = trials[:, : T - cfg.trial_days]
    paid = rng.binomial(trials_due, p_convert)
    revenue = paid * price

    if cfg.holdout is not None:
        lost = (contrib_bau[:, :, c_idx] - contrib[:, :, c_idx])[treated]
        after = dates > pd.Timestamp(cfg.holdout.end)
        holdout_truth = {
            "channel": cfg.holdout.channel,
            "start": cfg.holdout.start,
            "end": cfg.holdout.end,
            "n_treated_geos": int(treated.sum()),
            "n_window_days": int(window.sum()),
            # Expected installs lost in treated geos while the channel was off (the ATT, summed).
            "installs_lost_in_window": float(lost[:, window].sum()),
            "att_installs_per_geo_day": float(lost[:, window].mean()),
            # Carryover: installs still lost after the channel came back on (adstock refills).
            "installs_lost_after_window": float(lost[:, after].sum()),
            # Spend the plan had for the treated geos in the window and that was not spent.
            "spend_withheld_usd": float(spend_bau[np.ix_(treated, window, [c_idx])].sum()),
        }

    idx = pd.MultiIndex.from_product([geos["geo"], dates], names=["geo", "date"])
    geo_cols = geos.set_index("geo").loc[idx.get_level_values("geo")]
    panel = pd.DataFrame(
        {
            "country": geo_cols["country"].to_numpy(),
            "geo_weight": geo_cols["geo_weight"].to_numpy(),
            "treated": np.repeat(treated, T),
            **{f"spend_{n}": spend[:, :, i].ravel() for i, n in enumerate(channel_names)},
            "installs": installs.ravel(),
            "trials": trials.ravel(),
            "paid_subs": paid.ravel(),
            "revenue": revenue.ravel(),
        },
        index=idx,
    ).reset_index()

    truth = pd.DataFrame(
        {
            "baseline": baseline.ravel(),
            **{f"contrib_{n}": contrib[:, :, i].ravel() for i, n in enumerate(channel_names)},
            "mu": mu.ravel(),
        },
        index=idx,
    ).reset_index()

    return SimulationResult(cfg, panel, truth, holdout_truth, demand_index)
