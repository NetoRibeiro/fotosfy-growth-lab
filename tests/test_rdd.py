"""RDD estimators scored against the paywall simulator's known effect at the cutoff."""

import numpy as np
import pytest

from fotosfy_lab.paywall import PaywallConfig, simulate_paywall
from fotosfy_lab.rdd import (
    bandwidth_sensitivity,
    binned_means,
    density_test,
    local_linear,
    naive_difference,
    placebo_cutoffs,
    rd,
)

C = 60.0


@pytest.fixture(scope="module")
def sharp():
    return simulate_paywall()


def test_truth_matches_config(sharp):
    t = sharp.truth
    assert t["conversion_effect_at_cutoff"] == pytest.approx(sharp.config.effect_at_cutoff, abs=1e-3)
    assert t["revenue_effect_at_cutoff"] < 0  # the discount costs more than the extra conversions bring
    assert t["n_manipulated"] == 0


def test_sharp_design(sharp):
    u = sharp.users
    assert (u["saw_offer"] == (u["score"] >= C)).all()


def test_rd_covers_truth_and_naive_does_not(sharp):
    u, truth = sharp.users, sharp.truth["conversion_effect_at_cutoff"]
    est = rd(u["converted"], u["score"], C)
    assert est["ci_low"] <= truth <= est["ci_high"]
    assert naive_difference(u["converted"], u["saw_offer"]) > 3 * truth


def test_rd_small_error_across_worlds():
    errors = []
    for seed in range(8):
        r = simulate_paywall(PaywallConfig(seed=seed))
        errors.append(rd(r.users["converted"], r.users["score"], C)["estimate"] - r.truth["conversion_effect_at_cutoff"])
    assert abs(np.mean(errors)) < 0.02
    assert np.sqrt(np.mean(np.square(errors))) < 0.04


def test_local_linear_matches_rdrobust_at_same_bandwidth(sharp):
    u = sharp.users
    ours = local_linear(u["converted"], u["score"], C, h=12.0)
    theirs = rd(u["converted"], u["score"], C, h=12.0)
    assert ours["estimate"] == pytest.approx(theirs["estimate"], abs=1e-8)


def test_revenue_effect_is_negative(sharp):
    u = sharp.users
    est = rd(u["revenue"], u["score"], C)
    assert est["ci_high"] < 0
    assert est["ci_low"] <= sharp.truth["revenue_effect_at_cutoff"] <= est["ci_high"]


def test_placebo_cutoffs_show_nothing(sharp):
    u = sharp.users
    placebo = placebo_cutoffs(u["converted"], u["score"], C, [40, 50, 70, 80])
    assert (placebo["p_value"] > 0.05).all()


def test_density_test_flags_manipulation_only_when_present(sharp):
    assert density_test(sharp.users["score"], C)["p_value"] > 0.05
    gamed = simulate_paywall(PaywallConfig(manipulation_share=0.5))
    assert gamed.truth["n_manipulated"] > 0
    assert density_test(gamed.users["score"], C)["p_value"] < 0.01


def test_fuzzy_rd_recovers_effect_of_seeing_the_offer():
    r = simulate_paywall(PaywallConfig(compliance_above=0.8, leakage_below=0.1))
    u, truth = r.users, r.truth["conversion_effect_at_cutoff"]
    first_stage = rd(u["saw_offer"], u["score"], C)["estimate"]
    assert first_stage == pytest.approx(0.7, abs=0.05)
    fuzzy = rd(u["converted"], u["score"], C, fuzzy=u["saw_offer"])
    assert fuzzy["ci_low"] <= truth <= fuzzy["ci_high"]


def test_helpers(sharp):
    u = sharp.users
    sens = bandwidth_sensitivity(u["converted"], u["score"], C, [5, 10, 20])
    assert list(sens.index) == [5, 10, 20]
    assert (sens["se"].diff().dropna() < 0).all()  # wider bandwidth, more data, smaller SE
    bins = binned_means(u["converted"], u["score"], C)
    assert bins["n"].min() >= 20
