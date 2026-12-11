"""User-level simulation of a paywall discount assigned by an engagement-score cutoff.

Scenario: at the end of the 7-day trial, users whose engagement score (0-100, computed from the
first days of use) is at or above a cutoff are shown a discount on the annual plan. Engaged users
convert more anyway, so comparing "offered" with "not offered" mixes the discount's effect with
engagement. Regression discontinuity compares users just above and just below the cutoff instead.

The true effect at the cutoff is known and returned with the data. Options reproduce the problems
an analyst meets in practice: imperfect compliance (fuzzy RDD) and manipulation of the score.
All figures are synthetic planning assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .simulator import DEFAULT_COUNTRIES

IOS_SHARE = {"BR": 0.15, "MX": 0.20, "US": 0.55, "ES": 0.35}
COUNTRY_LOGIT = {"BR": -1.2, "MX": -1.35, "US": -0.55, "ES": -0.85}


@dataclass(frozen=True)
class PaywallConfig:
    n_users: int = 40_000
    cutoff: float = 60.0
    seed: int = 42
    effect_at_cutoff: float = 0.06  # lift in trial -> paid conversion probability at the cutoff
    effect_slope: float = 0.0015  # effect grows with engagement: the RDD only sees the cutoff
    discount: float = 0.40
    score_slope: float = 0.045  # how fast baseline conversion (logit) rises with the score
    compliance_above: float = 1.0  # eligible users who actually see the offer (1 = sharp design)
    leakage_below: float = 0.0  # ineligible users who see it anyway
    manipulation_share: float = 0.0  # high-intent users just below the cutoff who push over it
    manipulation_window: float = 5.0


@dataclass
class PaywallResult:
    config: PaywallConfig
    users: pd.DataFrame
    truth: dict


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def simulate_paywall(cfg: PaywallConfig | None = None) -> PaywallResult:
    cfg = cfg or PaywallConfig()
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_users

    codes = [c.code for c in DEFAULT_COUNTRIES]
    shares = np.array([c.market_share for c in DEFAULT_COUNTRIES])
    price_of = {c.code: c.first_payment_usd for c in DEFAULT_COUNTRIES}
    country = rng.choice(codes, size=n, p=shares / shares.sum())
    ios = rng.random(n) < np.vectorize(IOS_SHARE.get)(country)
    intent = rng.normal(0.0, 1.0, n)  # unobserved purchase intent, independent of the score
    score = 100 * rng.beta(2.2, 2.8, n)

    def baseline_logit(s):
        return (np.vectorize(COUNTRY_LOGIT.get)(country) + cfg.score_slope * (s - cfg.cutoff)
                + 0.35 * ios + 0.5 * intent)

    def effect(s):
        return cfg.effect_at_cutoff + cfg.effect_slope * (s - cfg.cutoff)

    price = np.vectorize(price_of.get)(country)

    # Truth, before any manipulation: everyone placed exactly at the cutoff.
    p0_c = _sigmoid(baseline_logit(np.full(n, cfg.cutoff)))
    p1_c = np.clip(p0_c + cfg.effect_at_cutoff, 0, 1)
    truth = {
        "cutoff": cfg.cutoff,
        "conversion_effect_at_cutoff": float(np.mean(p1_c - p0_c)),
        "baseline_conversion_at_cutoff": float(np.mean(p0_c)),
        "revenue_effect_at_cutoff": float(np.mean(price * (p1_c * (1 - cfg.discount) - p0_c))),
        "baseline_revenue_at_cutoff": float(np.mean(price * p0_c)),
    }

    manipulated = np.zeros(n, dtype=bool)
    if cfg.manipulation_share > 0:
        near = (score >= cfg.cutoff - cfg.manipulation_window) & (score < cfg.cutoff) & (intent > 0)
        manipulated = near & (rng.random(n) < cfg.manipulation_share)
        score = np.where(manipulated, cfg.cutoff + rng.uniform(0, 2, n), score)
    truth["n_manipulated"] = int(manipulated.sum())

    eligible = score >= cfg.cutoff
    saw_offer = np.where(eligible, rng.random(n) < cfg.compliance_above, rng.random(n) < cfg.leakage_below)
    p0 = _sigmoid(baseline_logit(score))
    p = np.where(saw_offer, np.clip(p0 + effect(score), 0, 1), p0)
    converted = rng.random(n) < p
    revenue = converted * price * np.where(saw_offer, 1 - cfg.discount, 1.0)

    users = pd.DataFrame({
        "user_id": np.arange(n),
        "country": country,
        "ios": ios.astype(int),
        "score": score,
        "eligible": eligible.astype(int),
        "saw_offer": saw_offer.astype(int),
        "converted": converted.astype(int),
        "revenue": revenue,
    })
    return PaywallResult(cfg, users, truth)
