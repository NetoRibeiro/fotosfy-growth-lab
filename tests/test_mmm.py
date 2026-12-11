import numpy as np
import pytest

from fotosfy_lab import GeoHoldout, SimulationConfig, simulate
from fotosfy_lab.mmm import MMMData, _lags, fit_mmm, optimize_allocation, total_installs, true_curves

CONFOUNDED = dict(demand_shock_sd=0.12, spend_demand_elasticity=(("search", 1.5),),
                  holdout=GeoHoldout("search", "2028-09-04", "2028-10-15"))


@pytest.fixture(scope="module")
def sim():
    return simulate()


def test_demand_shocks_are_opt_in_and_leave_other_draws_alone(sim):
    assert sim.demand_index is None
    shocked = simulate(SimulationConfig(**CONFOUNDED))
    assert shocked.demand_index is not None
    # Channels that don't follow demand keep exactly the same spend.
    assert np.allclose(sim.panel["spend_ad_network"], shocked.panel["spend_ad_network"])
    nat = shocked.national()
    r = np.corrcoef(np.log(shocked.demand_index), np.log(nat["spend_search"]))[0, 1]
    assert r > 0.3


def test_lags():
    x = np.arange(1, 6, dtype=float)
    L = _lags(x, 3)
    assert L.shape == (5, 3)
    assert list(L[4]) == [5, 4, 3] and list(L[0]) == [1, 0, 0]


def test_mmm_data_splits_the_tested_channel(sim):
    d = MMMData.from_sim(sim)
    i = d.channels.index("social")
    social = d.series_spend[d.series_channel == i]
    assert len(social) == 2
    assert np.allclose(social.sum(0), d.spend[i])
    assert d.series_weight[d.series_channel == i].sum() == pytest.approx(1.0)
    # Outside the test the counterfactual equals what was spent; inside, the treated geos spent nothing.
    assert np.allclose(d.treated_bau[~d.window], social[0][~d.window])
    assert social[0][d.window].sum() == 0 and d.treated_bau[d.window].min() > 0


def test_optimizer_equalizes_marginal_cpi(sim):
    tc = true_curves(sim)
    cur = {c.name: c.base_daily_spend for c in sim.config.channels}
    budget = sum(cur.values())
    bounds = {c: (0.0, 10 * v) for c, v in cur.items()}
    alloc = optimize_allocation(tc, budget, bounds)
    assert sum(alloc.values()) == pytest.approx(budget, rel=1e-4)
    assert total_installs(tc, alloc) >= total_installs(tc, cur)
    mcpi = [2.0 / (tc[c](x + 1) - tc[c](x - 1)) for c, x in alloc.items()]
    assert max(mcpi) / min(mcpi) < 1.05


def test_mmm_recovers_tested_channel(sim):
    d = MMMData.from_sim(sim)
    fit = fit_mmm(d, num_warmup=200, num_samples=200, num_chains=1, chain_method="sequential")
    truth = sim.truth["contrib_social"].sum()
    est = fit.contributions()["social"].mean()
    assert abs(est / truth - 1) < 0.2
    lost = sim.holdout_truth["installs_lost_in_window"]
    assert abs(fit.samples["lift_model"].mean() / lost - 1) < 0.25
