import numpy as np
import pandas as pd
import pytest

from fotosfy_lab.uplift import (
    HILLSTROM_FEATURES,
    WINBACK_FEATURES,
    ResponseModel,
    SLearner,
    TLearner,
    XLearner,
    arm_policy_contrast,
    arm_policy_value,
    ate,
    load_hillstrom,
    policy_value,
    qini_coefficient,
    qini_curve,
    simulate_winback,
    targeting_profit,
    treatment_frame,
    uplift_by_bin,
)


@pytest.fixture(scope="module")
def world():
    w = simulate_winback(n=40_000, seed=3)
    return w.iloc[:20_000], w.iloc[20_000:]


def test_simulator_ate_matches_truth():
    w = simulate_winback(n=60_000, seed=1)
    r = ate(w["y"], w["t"])
    assert abs(r["ate"] - w["tau"].mean()) < 3 * r["se"]
    assert (w["tau"] < 0).mean() > 0.03  # sleeping dogs exist
    assert np.corrcoef(w["p0"], w["tau"])[0, 1] < 0  # responders are not the persuadables


def test_qini_curve_ends_at_total_incremental():
    rng = np.random.default_rng(0)
    y, t, s = rng.integers(0, 2, 1000), rng.integers(0, 2, 1000), rng.random(1000)
    c = qini_curve(y, t, s)
    total = y[t == 1].sum() - y[t == 0].sum() * (t == 1).sum() / (t == 0).sum()
    assert c["qini"].iloc[-1] == pytest.approx(total)
    assert c["frac"].iloc[0] == 0 and c["frac"].iloc[-1] == 1


def test_oracle_beats_random(world):
    _, te = world
    oracle = qini_coefficient(te["y"], te["t"], te["tau"])
    rng = np.random.default_rng(0)
    rand = np.mean([qini_coefficient(te["y"], te["t"], rng.random(len(te))) for _ in range(20)])
    assert oracle > 0.15
    assert abs(rand) < 0.05


@pytest.mark.parametrize("cls", [SLearner, TLearner, XLearner])
def test_meta_learners_recover_heterogeneity(world, cls):
    tr, te = world
    s = cls().fit(tr[WINBACK_FEATURES].to_numpy(float), tr["t"].to_numpy(), tr["y"].to_numpy()).predict(
        te[WINBACK_FEATURES].to_numpy(float))
    assert np.corrcoef(s, te["tau"])[0, 1] > 0.5
    assert abs(s.mean() - te["tau"].mean()) < 0.01


def test_response_model_targets_the_wrong_users(world):
    tr, te = world
    X, Xte = tr[WINBACK_FEATURES].to_numpy(float), te[WINBACK_FEATURES].to_numpy(float)
    resp = ResponseModel().fit(X, tr["t"].to_numpy(), tr["y"].to_numpy()).predict(Xte)
    xl = XLearner().fit(X, tr["t"].to_numpy(), tr["y"].to_numpy()).predict(Xte)
    assert qini_coefficient(te["y"], te["t"], xl) > qini_coefficient(te["y"], te["t"], resp) + 0.05


def test_policy_value_treat_all_minus_none_is_ate(world):
    _, te = world
    e = te["t"].mean()
    n = len(te)
    diff = policy_value(te["y"], te["t"], np.ones(n, int), e) - policy_value(te["y"], te["t"], np.zeros(n, int), e)
    assert diff == pytest.approx(ate(te["y"], te["t"])["ate"], abs=1e-9)


def test_arm_policy_matches_binary_policy(world):
    _, te = world
    e = te["t"].mean()
    arm = np.where(te["t"] == 1, "offer", "none")
    treat = (te["days_lapsed"] < 60).astype(int).to_numpy()
    chosen = np.where(treat == 1, "offer", "none")
    v = arm_policy_value(te["y"], arm, chosen, {"offer": e, "none": 1 - e})
    assert v["value"] == pytest.approx(policy_value(te["y"], te["t"], treat, e))
    c = arm_policy_contrast(te["y"], arm, chosen, chosen, {"offer": e, "none": 1 - e})
    assert c["diff"] == 0


def test_targeting_profit_and_bins(world):
    _, te = world
    prof = targeting_profit(te["y"], te["t"], te["tau"], value=10, cost=0.2)
    assert prof["profit_per_1000"].iloc[0] == 0
    assert prof["profit_per_1000"].max() > prof["profit_per_1000"].iloc[-1]  # treating everyone is not optimal
    bins = uplift_by_bin(te["y"], te["t"], te["tau"], bins=5)
    assert len(bins) == 5 and bins["observed"].iloc[0] > bins["observed"].iloc[-1]


def test_hillstrom_loader():
    try:
        h = load_hillstrom()
    except OSError:
        pytest.skip("Hillstrom CSV not cached and not downloadable")
    assert len(h) == 64_000
    assert set(HILLSTROM_FEATURES) <= set(h.columns)
    d = treatment_frame(h)
    assert set(d["segment"]) == {"Mens E-Mail", "No E-Mail"} and d["t"].mean() == pytest.approx(0.5, abs=0.01)
