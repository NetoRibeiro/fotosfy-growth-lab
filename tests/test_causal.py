"""Causal estimators are scored against the simulator's holdout_truth."""

import numpy as np
import pytest

from fotosfy_lab import SimulationConfig, simulate
from fotosfy_lab.causal import (
    GeoData,
    did,
    event_study,
    minimum_detectable_effect,
    naive_post_difference,
    placebo_estimates,
    randomization_inference,
    synthetic_control,
    twfe,
)


@pytest.fixture(scope="module")
def default():
    sim = simulate()
    return GeoData.from_panel(sim.panel), sim.holdout_truth


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_normalized_did_recovers_truth(seed):
    sim = simulate(SimulationConfig(seed=seed))
    h = sim.holdout_truth
    est = did(GeoData.from_panel(sim.panel), h["start"], h["end"])
    assert est.lost_per_geo_day == pytest.approx(h["att_installs_per_geo_day"], rel=0.2)


def test_twfe_matches_did_and_covers_truth(default):
    geo, h = default
    t, d = twfe(geo, h["start"], h["end"]), did(geo, h["start"], h["end"])
    assert t.lost_per_geo_day == pytest.approx(d.lost_per_geo_day, rel=1e-6)
    assert t.ci_low <= h["att_installs_per_geo_day"] <= t.ci_high


def test_naive_comparison_is_worse_than_did_on_average():
    """In one world the naive comparison can get lucky; across worlds it is far off."""
    naive_err, did_err = [], []
    for seed in range(8):
        sim = simulate(SimulationConfig(seed=seed))
        h, geo = sim.holdout_truth, GeoData.from_panel(sim.panel)
        truth = h["att_installs_per_geo_day"]
        naive_err.append(abs(naive_post_difference(geo, h["start"], h["end"]).lost_per_geo_day / truth - 1))
        did_err.append(abs(did(geo, h["start"], h["end"]).lost_per_geo_day / truth - 1))
    assert np.mean(did_err) < 0.15
    assert np.mean(naive_err) > 3 * np.mean(did_err)


def test_event_study_pre_trends_flat_and_effect_during_test(default):
    geo, h = default
    es = event_study(geo, h["start"], h["end"])
    pre = es[es["period"] == "pre"].drop(index=-1)
    covers_zero = (pre["ci_low"] <= 0) & (pre["ci_high"] >= 0)
    assert covers_zero.mean() >= 0.75
    assert (es.loc[es["period"] == "test", "ci_low"] > 0).all()


def test_synthetic_control_close_to_truth(default):
    geo, h = default
    est, daily = synthetic_control(geo, h["start"], h["end"])
    assert est.lost_per_geo_day == pytest.approx(h["att_installs_per_geo_day"], rel=0.25)
    assert daily.attrs["n_donors_used"] > 0


def test_randomization_inference_detects_real_effect(default):
    geo, h = default
    ri = randomization_inference(geo, h["start"], h["end"], n_perm=500)
    assert ri["p_value"] < 0.01


def test_randomization_inference_on_a_fake_test():
    sim = simulate(SimulationConfig(holdout=None))
    panel = sim.panel.copy()
    rng = np.random.default_rng(5)
    geos = panel["geo"].unique()
    fake = set(rng.choice(geos, len(geos) // 2, replace=False))
    panel["treated"] = panel["geo"].isin(fake)
    ri = randomization_inference(GeoData.from_panel(panel), "2028-09-04", "2028-10-15", n_perm=500)
    assert ri["p_value"] > 0.05


def test_placebos_centered_and_longer_tests_detect_smaller_effects(default):
    geo, h = default
    short = placebo_estimates(geo, h["start"], window_days=14, n_placebos=150, seed=1)
    long = placebo_estimates(geo, h["start"], window_days=56, n_placebos=150, seed=1)
    assert abs(short.mean()) < 0.5 * short.std()
    assert minimum_detectable_effect(long) < minimum_detectable_effect(short)
