# fotosfy-growth-lab

**A measurement and budget-allocation playbook for user acquisition (UA), tested against a simulated world where the true answer is known.**

[Fotosfy](https://www.fotosfy.com) is a photo app I built and run. This lab uses a simulated version of it, with no data from the real app, to work out
how I will forecast installs and revenue, how I will measure what each channel *really* adds, and how I will split the budget.
This repository is that playbook.

> **All Fotosfy data in this repository is synthetic.** Spend, installs, prices and conversion rates are planning
> assumptions produced by the simulator in [`src/fotosfy_lab/simulator.py`](src/fotosfy_lab/simulator.py).
> Modules that use real public datasets say so explicitly.

## Why a simulator?

Real marketing data never reveals the true incremental effect of a channel, so you can't tell whether
a diff-in-diff, an uplift model or an MMM got it right. Here the simulator returns the ground truth next to the data:

- each channel's true **carryover** (geometric adstock) and **saturation** (Hill curve);
- the expected **incremental installs** of every channel, per geo and day;
- the true effect of a **geo holdout** experiment (social switched off in half of the geos for six weeks);
- a **funnel** install → 7-day trial → paid subscription, with country-specific rates and prices.

Every method in this lab is scored by how close it gets to that truth, and the tests in [`tests/`](tests/) check that it stays recoverable.

## Modules

| # | Notebook | Question | Methods | Scored against | Status |
|---|---|---|---|---|---|
| 00 | [Simulator](notebooks/00_simulator.ipynb) | What does the UA world look like? | adstock, Hill saturation, seasonality, funnel | — | ✅ |
| 01 | [Forecasting](notebooks/01_forecasting.ipynb) | Installs and revenue for the next 8 weeks? | seasonal naive, ETS/ARIMA, LightGBM with lags and spend plan, rolling-origin backtests, conformal intervals | 6 held-out 8-week windows | ✅ |
| 01b | Forecasting on real data | Does the pipeline hold up outside the simulator? | same pipeline | M5 (Walmart, public) | ⏳ |
| 02 | [Geo holdout DiD](notebooks/02_geo_holdout_did.ipynb) | How many installs does *social* really drive? | diff-in-diff, TWFE, event study, synthetic control, randomization inference, power/MDE | `holdout_truth` + 30 simulated worlds | ✅ |
| 03 | [Paywall RDD](notebooks/03_paywall_rdd.ipynb) | Does a discount shown above an engagement score lift conversion, and does it pay? | sharp and fuzzy RDD (`rdrobust`), bandwidth sensitivity, density test, covariate balance, placebo cutoffs | known effect at the cutoff + 40 simulated worlds | ✅ |
| 04 | [Win-back uplift](notebooks/04_winback_uplift.ipynb) | Who should receive the offer, and which one? | S-/T-/X-learner, transformed outcome vs. a response model, Qini curves, IPW policy value and targeting profit | Hillstrom (real, randomized) + synthetic users with known individual effects | ✅ |
| 05 | [MMM + allocation](notebooks/05_mmm_allocation.ipynb) | How should the budget be split? | Bayesian MMM (NumPyro), demand control, calibration and validation with a geo test, constrained optimizer with guardrails | true response curves and true optimum | ✅ |

## The scenario in numbers (default seed)

- 40 geos in 4 markets (BR, MX, US, ES), 730 days, ~3,800 installs/day of which ~52% organic.
- 5 paid channels: search, social, video (flighted), ad network, influencer (flighted).
- True marginal CPI at the planned budget ranges from about **$1.9 (influencer) to $5.1 (ad network)**, while average
  CPIs all sit between $1.5 and $1.9. Average CPI hides where the next dollar should go, and notebook 05 checks whether an MMM can see it.

## Results

**01 · Forecasting** (installs, 6 rolling-origin windows of 56 days)

| Model | WAPE | MASE | 80% interval coverage |
|---|---|---|---|
| LightGBM + spend plan | **6.2%** | 0.86 | 67% |
| AutoARIMA | 7.0% | 1.00 | 67% |
| AutoETS | 7.4% | 1.03 | 65% |
| Seasonal naive | 7.5% | 1.05 | 66% |
| LightGBM, no spend | 8.0% | 1.10 | 70% |

- Using the spend plan is what beats the baselines. Without it, LightGBM is worse than the seasonal naive.
- For **revenue** the ranking flips: AutoETS wins 5 of 6 windows. Pick the model per target, by backtest.
- Conformal 80% intervals covered only ~65–70%, with some windows far lower around regime changes. This is reported, not hidden.
- Asked "what if social spend +30%?", the forecasting model predicts **42% of the true lift**: budget scenarios need causal models (02, 05), not forecasters.

**02 · Geo holdout** (social off for 6 weeks in 20 of 40 geos, randomized within country; 30 simulated worlds)

| Estimator | Bias | RMSE | 95% CI coverage |
|---|---|---|---|
| Synthetic control | +1.1% | **6.7%** | — |
| TWFE / DiD normalized by market share | +1.7% | 7.0% | 93% |
| DiD in levels | +5.1% | 18.2% | — |
| Naive post-period difference | +35.7% | 163.6% | — |

- Default world: TWFE estimates 20.4 installs lost per treated geo per day (95% CI 17.7–23.0) vs. a true 18.7. Randomization inference p < 0.001.
- Event study: flat pre-trends, a clear effect during the test, no meaningful carryover after.
- Power analysis on placebo tests: even 2 weeks detect social (MDE ≈ 20% of its effect). This is how to size tests for smaller channels.
- Incremental CPI of social: **$1.42 estimated (95% CI 1.26–1.63) vs. $1.55 true**. That is the channel's *average* iCPI; its *marginal* CPI is about $3.17, which is why reallocation needs the MMM (05).

**03 · Paywall RDD** (40% discount shown to trial users with engagement score ≥ 60; 40,000 simulated users)

| | Estimate | Truth |
|---|---|---|
| Naive offered vs. not offered | +33.5 pp | +6.0 pp |
| RD (`rdrobust`, robust 95% CI) | **+6.8 pp** (2.6 to 11.9) | +6.0 pp |
| RD on first-year revenue per trial user | **−$2.13** (−3.08 to −1.00) | −$2.37 |

- Across 40 worlds: bias +0.75 pp, RMSE 2.2 pp, robust CI coverage 90% (nominal 95%).
- Validity checks: density test, covariate balance (including one honest false alarm, handled by re-estimating with covariates), placebo cutoffs, bandwidth sensitivity.
- In a manipulated scenario the estimate jumps to +14.5 pp, and the density test flags it (p < 0.001).
- Fuzzy RD (80% compliance, 10% leakage) recovers +7.2 pp vs. a true +6.0 pp.
- **Decision:** the discount raises conversion but loses about a quarter of first-year revenue per user at the cutoff.

**04 · Win-back uplift** (Hillstrom e-mail experiment, real and randomized, plus 40,000 synthetic lapsed users with known individual effects)

| | Qini coefficient (higher is better) |
|---|---|
| Synthetic: oracle (true effect) / S-learner / X-learner / response model | 0.28 / 0.18 / 0.15 / 0.03 |
| Hillstrom men's e-mail, visits, 10 train/test splits: response model | **0.049 ± 0.013** (best in 10 of 10) |
| Same, best uplift learner (S-learner) | 0.019 ± 0.016 |

- **Uplift ≠ response.** In the synthetic world the users most likely to come back are not the ones the offer moves, and a response model is barely better than random. The meta-learners recover the true effects (correlation 0.6–0.75).
- **On the real campaign the response model wins**, because there uplift grows with baseline intent (top quintile by response score: +11.7 pp vs. about +7 pp elsewhere). This is reported as found: whether uplift modeling pays off has to be tested per campaign.
- **Targeting decides profit near break-even.** With illustrative economics (\$10 per incremental visit, \$0.80 per offer), e-mailing everyone loses about \$43 per 1,000 customers while the top 15–20% earns about \$45, averaged over 10 held-out halves.
- Choosing the men's or women's e-mail per customer (by rule or by model) did **not** measurably beat sending everyone the men's e-mail (+0.3 pp, 95% CI −0.5 to +1.0).

**05 · MMM and budget allocation** (world where search spend follows unobserved demand shocks; search geo test as in 02)

| Bayesian MMM | Search credit vs. truth | Test result it implies (measured: 11,200) | Reallocation within ±10%: share of the attainable gain | Free reallocation (50–200%) |
|---|---|---|---|---|
| Plain | +163% | 30,100 | −38% | −141 installs/day |
| + geo-test calibration | +46% | 18,500 | −38% | −104 |
| + demand control | +11% | 12,000 | **94%** | −32 |
| + both | +6% | 11,500 | **94%** | −32 |

- A plain MMM credits demand it can't see to the channel that follows demand. The geo test exposes it immediately (30,100 implied vs. 11,200 measured).
- Calibrating a misspecified MMM with one test moves the error to another channel (ad network +443%). The fix was a demand control; the test's main value was as a validation check.
- Even the best MMM gets marginal CPIs wrong (search \$1.69 vs. a true \$2.76): a lift test pins a curve's level at today's spend, not its slope. Unconstrained reallocation loses installs; guarded ±10% steps capture 94% of the gain.
- Today's split is already within 1.7% of the true optimum, so the main job of the MMM here is to avoid moving budget the wrong way.

## Quick start

```bash
git clone https://github.com/NetoRibeiro/fotosfy-growth-lab.git
cd fotosfy-growth-lab
pip install -e ".[dev]"
pytest
jupyter notebook notebooks/00_simulator.ipynb
```

```python
from fotosfy_lab import simulate, SimulationConfig

sim = simulate(SimulationConfig(seed=42))
sim.panel          # observed: geo x date spend, installs, trials, paid subs, revenue
sim.truth          # hidden: baseline and per-channel incremental installs
sim.holdout_truth  # the effect a geo experiment should recover
```

## Limitations (read before trusting any number)

- **Synthetic world, simple structure.** Channels don't interact, there's no competitor reaction, and organic demand doesn't respond to paid spend (no halo effect).
  Real channels overlap and real organic growth is partly caused by paid growth.
- **Observed spend is clean.** In production, spend and installs come from ad platforms and an MMP with attribution noise, delays and
  privacy limits (SKAdNetwork / AdAttributionKit on iOS). Here the lab sees exact daily geo-level spend.
- **Funnel rates are assumptions**, not benchmarks, and the funnel stops at the first payment (no renewals/LTV curve yet).
- **The MMM has the simulator's functional form** (adstock + Hill + multiplicative seasonality) and is fitted on one world and one seed, because each fit takes minutes. Real MMMs never get the curve shape for free.
- **Hillstrom is a 2008 US retail e-mail test**, not app users: it is used for its real randomization, and its lessons are about method, not Fotosfy's numbers. The notebook downloads it (~4 MB) from MineThatData and checks its SHA-256.
- **Methods that work here can still fail in production** when their identification assumptions break (parallel trends, no manipulation at the cutoff, randomization).
  Each notebook states those assumptions and what would break them.

## Resumo em português

Laboratório de mensuração de UA para o Fotosfy, meu app de fotos, que já está no ar. O laboratório não usa dados do app real. Um simulador com **ground truth conhecido**
(adstock, saturação, sazonalidade, funil de assinatura, geo holdout) serve de base para avaliar forecasting, diff-in-diff,
regression discontinuity, uplift modeling e alocação de orçamento via MMM. **Todos os dados do Fotosfy aqui são simulados**;
os módulos que usam datasets públicos reais indicam isso.

## License

MIT
