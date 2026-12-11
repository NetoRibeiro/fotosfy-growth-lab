"""The simulator is the ground truth for every other module, so it gets tested first."""

import numpy as np
import pandas as pd
import pytest

from fotosfy_lab import (
    DEFAULT_CHANNELS,
    GeoHoldout,
    SimulationConfig,
    geometric_adstock,
    hill,
    simulate,
    true_response_curve,
)


@pytest.fixture(scope="module")
def result():
    return simulate()


def test_same_seed_same_data():
    a, b = simulate(SimulationConfig(seed=1)), simulate(SimulationConfig(seed=1))
    pd.testing.assert_frame_equal(a.panel, b.panel)
    assert not simulate(SimulationConfig(seed=2)).panel.equals(a.panel)


def test_panel_shape_and_sanity(result):
    cfg = result.config
    n_geos = sum(c.n_geos for c in cfg.countries)
    assert len(result.panel) == n_geos * cfg.n_days
    numeric = result.panel.select_dtypes("number")
    assert (numeric >= 0).all().all()
    assert (result.panel["trials"] <= result.panel["installs"]).all()
    assert result.panel.groupby("geo")["geo_weight"].first().sum() == pytest.approx(1.0)


def test_truth_decomposes_expected_installs(result):
    t = result.truth
    parts = t["baseline"] + t[[f"contrib_{c}" for c in result.channel_names]].sum(axis=1)
    np.testing.assert_allclose(parts, t["mu"])


def test_observed_installs_match_expectation(result):
    ratio = result.panel["installs"].sum() / result.truth["mu"].sum()
    assert ratio == pytest.approx(1.0, abs=0.01)


def test_adstock_and_hill_basics():
    np.testing.assert_allclose(geometric_adstock(np.array([1.0, 0, 0]), 0.5), [1, 0.5, 0.25])
    assert hill(np.array(100.0), 100.0, 1.7) == pytest.approx(0.5)


@pytest.mark.parametrize("channel", DEFAULT_CHANNELS, ids=lambda c: c.name)
def test_response_curves_saturate(channel):
    spend = np.linspace(0, 10 * channel.base_daily_spend, 200)
    curve = true_response_curve(channel, spend)
    assert np.all(np.diff(curve) >= 0)
    assert curve[-1] < channel.max_installs
    # Diminishing returns at the planned budget: doubling spend less than doubles installs.
    base = channel.base_daily_spend
    assert true_response_curve(channel, 2 * base) < 2 * true_response_curve(channel, base)


def test_holdout_switches_channel_off(result):
    h = result.holdout_truth
    p = result.panel
    window = (p["date"] >= h["start"]) & (p["date"] <= h["end"])
    assert (p.loc[window & p["treated"], f"spend_{h['channel']}"] == 0).all()
    assert (p.loc[window & ~p["treated"], f"spend_{h['channel']}"] > 0).all()
    assert h["installs_lost_in_window"] > 0
    # Treatment is stratified by country.
    share = p.groupby("country")["treated"].mean()
    assert share.between(0.4, 0.6).all()


def ratio_did(panel, start, end, pre_days=42):
    """Simple ratio diff-in-diff on daily installs, totals by arm. Lost installs per day."""
    d = panel["date"]
    window = (d >= start) & (d <= end)
    pre = (d < start) & (d >= pd.Timestamp(start) - pd.Timedelta(days=pre_days))

    def daily_mean(mask, treated):
        sel = panel[mask & (panel["treated"] == treated)]
        return sel.groupby("date")["installs"].sum().mean()

    counterfactual = daily_mean(pre, True) * daily_mean(window, False) / daily_mean(pre, False)
    return counterfactual - daily_mean(window, True)


@pytest.mark.parametrize("seed", [11, 22, 33])
def test_naive_did_lands_near_truth(seed):
    """Not the causal module yet: a sanity check that the holdout effect is recoverable at all."""
    cfg = SimulationConfig(seed=seed, holdout=GeoHoldout("social", "2028-09-04", "2028-10-15"))
    r = simulate(cfg)
    h = r.holdout_truth
    truth_per_day = h["installs_lost_in_window"] / h["n_window_days"]
    assert ratio_did(r.panel, h["start"], h["end"]) == pytest.approx(truth_per_day, rel=0.25)


def test_no_holdout():
    r = simulate(SimulationConfig(holdout=None))
    assert r.holdout_truth is None
    assert not r.panel["treated"].any()


def test_bad_holdout_channel():
    with pytest.raises(ValueError):
        simulate(SimulationConfig(holdout=GeoHoldout("tv", "2028-09-04", "2028-10-15")))
