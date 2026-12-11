"""Uplift modeling: who should receive a win-back offer?

Real data: the Hillstrom (MineThatData, 2008) e-mail experiment. 64,000 customers who bought in the last
12 months were randomized into three equal groups: a men's merchandise e-mail, a women's merchandise e-mail,
or no e-mail. Outcomes over the next two weeks: site visit, conversion, spend.

Real data has no per-customer ground truth, so the learners are also run on a small synthetic
"lapsed Fotosfy users" generator with a known treatment effect for every user (`simulate_winback`).

Meta-learners use LightGBM base models. Because treatment is randomized, the propensity is a known constant.
"""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

HILLSTROM_URL = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
HILLSTROM_SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
HILLSTROM_FEATURES = ["recency", "history", "mens", "womens", "newbie",
                      "zip_Rural", "zip_Surburban", "zip_Urban",
                      "channel_Multichannel", "channel_Phone", "channel_Web"]


# ---------------------------------------------------------------- data


def load_hillstrom(cache_dir: str | Path | None = None, url: str = HILLSTROM_URL) -> pd.DataFrame:
    """Download (once) and load the Hillstrom CSV; the file's SHA-256 is checked."""
    cache_dir = Path(cache_dir) if cache_dir else Path(__file__).resolve().parents[2] / "data" / "raw"
    path = cache_dir / "hillstrom.csv"
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != HILLSTROM_SHA256:
        raise ValueError(f"{path} has SHA-256 {digest}, expected {HILLSTROM_SHA256}")
    df = pd.read_csv(path)
    dummies = pd.get_dummies(df[["zip_code", "channel"]], prefix=["zip", "channel"], dtype=int)
    return pd.concat([df, dummies], axis=1)


def treatment_frame(df: pd.DataFrame, treatment: str = "Mens E-Mail", control: str = "No E-Mail") -> pd.DataFrame:
    """Keep one treatment arm and the control; add t (0/1)."""
    out = df[df["segment"].isin([treatment, control])].copy()
    out["t"] = (out["segment"] == treatment).astype(int)
    return out.reset_index(drop=True)


def simulate_winback(n: int = 40_000, seed: int = 0, p_treat: float = 0.5) -> pd.DataFrame:
    """Synthetic lapsed users with a known individual effect `tau` of a win-back offer on 14-day reactivation.

    The offer moves recently lapsed, moderately engaged users most. Heavy former subscribers are the most
    likely to come back *anyway* and are slightly annoyed by the offer ("sleeping dogs"), so the users a
    response model ranks first are not the users the offer moves.
    """
    rng = np.random.default_rng(seed)
    days_lapsed = rng.integers(7, 181, n)
    photos_edited = rng.gamma(1.5, 20, n)
    was_subscriber = rng.random(n) < 0.25
    ios = rng.random(n) < 0.45
    country = rng.choice(["BR", "MX", "US", "ES"], n, p=[0.4, 0.2, 0.25, 0.15])

    logit0 = -2.2 - 0.008 * days_lapsed + 0.02 * photos_edited + 1.2 * was_subscriber + 0.2 * ios
    base = 1 / (1 + np.exp(-logit0))
    recent = np.exp(-days_lapsed / 60)
    moderate = np.exp(-(((photos_edited - 25) / 25) ** 2))
    tau = 0.14 * recent * moderate + 0.02 * (country == "BR") - 0.06 * (was_subscriber & (photos_edited > 40))
    tau = np.clip(tau, -base, 1 - base)

    t = (rng.random(n) < p_treat).astype(int)
    y = (rng.random(n) < base + t * tau).astype(int)
    df = pd.DataFrame({"days_lapsed": days_lapsed, "photos_edited": photos_edited,
                       "was_subscriber": was_subscriber.astype(int), "ios": ios.astype(int)})
    for c in ["BR", "MX", "US", "ES"]:
        df[f"country_{c}"] = (country == c).astype(int)
    df["t"], df["y"], df["tau"], df["p0"] = t, y, tau, base
    return df


WINBACK_FEATURES = ["days_lapsed", "photos_edited", "was_subscriber", "ios",
                    "country_BR", "country_MX", "country_US", "country_ES"]


# ---------------------------------------------------------------- learners


def _lgbm(binary: bool, seed: int = 0, **overrides):
    from lightgbm import LGBMClassifier, LGBMRegressor

    params = dict(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=200,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1)
    params.update(overrides)
    return LGBMClassifier(**params) if binary else LGBMRegressor(**params)


def _predict(model, X):
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.predict(X)


def _is_binary(y) -> bool:
    return set(np.unique(y)) <= {0, 1}


@dataclass
class SLearner:
    """One model with the treatment flag as a feature; uplift = f(x, 1) - f(x, 0)."""
    seed: int = 0

    def fit(self, X, t, y):
        Xt = np.column_stack([X, t])
        self.model = _lgbm(_is_binary(y), self.seed).fit(Xt, y)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        ones, zeros = np.ones(len(X)), np.zeros(len(X))
        return _predict(self.model, np.column_stack([X, ones])) - _predict(self.model, np.column_stack([X, zeros]))


@dataclass
class TLearner:
    """Separate outcome models for treated and control; uplift = mu1(x) - mu0(x)."""
    seed: int = 0

    def fit(self, X, t, y):
        X, t, y = np.asarray(X, float), np.asarray(t), np.asarray(y)
        b = _is_binary(y)
        self.mu1 = _lgbm(b, self.seed).fit(X[t == 1], y[t == 1])
        self.mu0 = _lgbm(b, self.seed).fit(X[t == 0], y[t == 0])
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        return _predict(self.mu1, X) - _predict(self.mu0, X)


@dataclass
class XLearner:
    """Künzel et al. (2019). Impute individual effects with the other arm's model, then regress them on X."""
    seed: int = 0

    def fit(self, X, t, y):
        X, t, y = np.asarray(X, float), np.asarray(t), np.asarray(y)
        b = _is_binary(y)
        mu1 = _lgbm(b, self.seed).fit(X[t == 1], y[t == 1])
        mu0 = _lgbm(b, self.seed).fit(X[t == 0], y[t == 0])
        d1 = y[t == 1] - _predict(mu0, X[t == 1])
        d0 = _predict(mu1, X[t == 0]) - y[t == 0]
        self.tau1 = _lgbm(False, self.seed).fit(X[t == 1], d1)
        self.tau0 = _lgbm(False, self.seed).fit(X[t == 0], d0)
        self.e = float(t.mean())  # randomized: the propensity is a constant
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        return self.e * self.tau0.predict(X) + (1 - self.e) * self.tau1.predict(X)


@dataclass
class TransformedOutcome:
    """Regress Z = y (t - e) / (e (1 - e)) on X; E[Z | X] equals the uplift when e is the true propensity."""
    seed: int = 0

    def fit(self, X, t, y):
        X, t, y = np.asarray(X, float), np.asarray(t), np.asarray(y, float)
        e = float(t.mean())
        z = y * (t - e) / (e * (1 - e))
        self.model = _lgbm(False, self.seed, min_child_samples=400).fit(X, z)
        return self

    def predict(self, X):
        return self.model.predict(np.asarray(X, float))


@dataclass
class ResponseModel:
    """The common mistake: score P(y = 1 | x, treated), i.e. who responds, not who is moved."""
    seed: int = 0

    def fit(self, X, t, y):
        X, t, y = np.asarray(X, float), np.asarray(t), np.asarray(y)
        self.model = _lgbm(_is_binary(y), self.seed).fit(X[t == 1], y[t == 1])
        return self

    def predict(self, X):
        return _predict(self.model, np.asarray(X, float))


LEARNERS = {"S-learner": SLearner, "T-learner": TLearner, "X-learner": XLearner,
            "Transformed outcome": TransformedOutcome, "Response model": ResponseModel}


# ---------------------------------------------------------------- evaluation


def ate(y, t) -> dict:
    """Difference in means with a Neyman standard error."""
    y, t = np.asarray(y, float), np.asarray(t)
    y1, y0 = y[t == 1], y[t == 0]
    est = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return {"ate": float(est), "se": float(se), "ci_low": float(est - 1.96 * se),
            "ci_high": float(est + 1.96 * se), "n_t": int(len(y1)), "n_c": int(len(y0))}


def qini_curve(y, t, score) -> pd.DataFrame:
    """Incremental outcomes when targeting the top fraction of users ranked by score.

    qini(k) = Y_t(k) - Y_c(k) * N_t(k) / N_c(k): treated outcomes in the top k minus control outcomes
    rescaled to the treated count. Its last value equals the total incremental outcomes in the sample.
    """
    y, t, score = np.asarray(y, float), np.asarray(t), np.asarray(score, float)
    order = np.argsort(-score, kind="stable")
    y, t = y[order], t[order]
    n_t, n_c = np.cumsum(t), np.cumsum(1 - t)
    y_t, y_c = np.cumsum(y * t), np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(n_c > 0, y_t - y_c * n_t / np.maximum(n_c, 1), 0.0)
    frac = np.arange(1, len(y) + 1) / len(y)
    return pd.DataFrame({"frac": np.r_[0, frac], "qini": np.r_[0, q]})


def qini_coefficient(y, t, score) -> float:
    """Area between the Qini curve and the random-targeting line, as a share of the total incremental outcome.

    0 = no better than random; it can be negative. Same normalization for every model on the same sample.
    """
    c = qini_curve(y, t, score)
    total = c["qini"].iloc[-1]
    gap = c["qini"] - c["frac"] * total
    area = np.trapezoid(gap, c["frac"]) if hasattr(np, "trapezoid") else np.trapz(gap, c["frac"])
    return float(area / abs(total)) if total != 0 else float("nan")


def uplift_by_bin(y, t, score, bins: int = 10) -> pd.DataFrame:
    """Observed uplift (difference in means) inside each score decile, highest predicted uplift first."""
    df = pd.DataFrame({"y": np.asarray(y, float), "t": np.asarray(t), "s": np.asarray(score, float)})
    df["bin"] = pd.qcut(df["s"].rank(method="first", ascending=False), bins, labels=False) + 1
    rows = []
    for b, g in df.groupby("bin"):
        r = ate(g["y"], g["t"])
        rows.append({"bin": int(b), "predicted": g["s"].mean(), "observed": r["ate"], "se": r["se"], "n": len(g)})
    return pd.DataFrame(rows)


def policy_value(y, t, treat, e: float) -> float:
    """IPW estimate of the mean outcome if the policy `treat` (0/1 per user) were applied to everyone.

    Unbiased when treatment was randomized with known probability e.
    """
    y, t, treat = np.asarray(y, float), np.asarray(t), np.asarray(treat)
    p = np.where(treat == 1, e, 1 - e)
    return float(np.mean(y * (t == treat) / p))


def targeting_profit(y, t, score, value: float, cost: float, fractions=None) -> pd.DataFrame:
    """Profit per 1,000 users from treating the top fraction by score, versus treating nobody.

    profit = value * incremental outcome - cost * share treated, both estimated by IPW on a randomized sample.
    """
    y, t, score = np.asarray(y, float), np.asarray(t), np.asarray(score, float)
    e = float(t.mean())
    fractions = np.linspace(0, 1, 21) if fractions is None else np.asarray(fractions)
    base = policy_value(y, t, np.zeros(len(y), int), e)
    rank = pd.Series(score).rank(method="first", ascending=False).to_numpy() / len(score)
    rows = []
    for f in fractions:
        treat = (rank <= f).astype(int)
        incr = policy_value(y, t, treat, e) - base
        rows.append({"frac": float(f), "incremental": incr, "profit_per_1000": 1000 * (value * incr - cost * f)})
    return pd.DataFrame(rows)


def compare_learners(train: pd.DataFrame, test: pd.DataFrame, features, outcome: str,
                     learners=None, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Fit each learner on train, score Qini on test. Returns (table, test-set scores)."""
    learners = learners or LEARNERS
    Xtr, Xte = train[features].to_numpy(float), test[features].to_numpy(float)
    scores, rows = {}, []
    for name, cls in learners.items():
        m = cls(seed=seed).fit(Xtr, train["t"].to_numpy(), train[outcome].to_numpy())
        s = m.predict(Xte)
        scores[name] = s
        top = uplift_by_bin(test[outcome], test["t"], s, bins=5).iloc[0]
        rows.append({"model": name, "qini": qini_coefficient(test[outcome], test["t"], s),
                     "uplift_top20": top["observed"], "se_top20": top["se"]})
    return pd.DataFrame(rows).set_index("model"), scores


def repeated_splits(df: pd.DataFrame, features, outcome: str, n_splits: int = 10,
                    learners=None, test_size: float = 0.5) -> pd.DataFrame:
    """Qini coefficient of each learner across random train/test splits (honest spread, not one lucky split)."""
    rows = []
    for s in range(n_splits):
        rng = np.random.default_rng(1000 + s)
        is_test = rng.random(len(df)) < test_size
        table, _ = compare_learners(df[~is_test], df[is_test], features, outcome, learners, seed=s)
        table = table.reset_index()
        table["split"] = s
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def _ipw_terms(y, arm, chosen, probs: dict) -> np.ndarray:
    y, arm, chosen = np.asarray(y, float), np.asarray(arm), np.asarray(chosen)
    p = pd.Series(chosen).map(probs).to_numpy(float)
    return y * (arm == chosen) / p


def arm_policy_value(y, arm, chosen, probs: dict) -> dict:
    """IPW value (mean outcome per user) of a policy that assigns each user one of several randomized arms."""
    z = _ipw_terms(y, arm, chosen, probs)
    se = z.std(ddof=1) / np.sqrt(len(z))
    return {"value": float(z.mean()), "se": float(se)}


def arm_policy_contrast(y, arm, chosen_a, chosen_b, probs: dict) -> dict:
    """Value of policy A minus policy B on the same users, with a paired standard error."""
    d = _ipw_terms(y, arm, chosen_a, probs) - _ipw_terms(y, arm, chosen_b, probs)
    est, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    return {"diff": float(est), "se": float(se), "ci_low": float(est - 1.96 * se), "ci_high": float(est + 1.96 * se)}
