# fotosfy-growth-lab

**A measurement and budget-allocation playbook for user acquisition (UA), built before launch and tested against a simulated world where the true answer is known.**

Fotosfy is a photo app I plan to launch. Before spending the first dollar on paid acquisition, I want to know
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
| 02 | Geo holdout DiD | How many installs does *social* really drive? | diff-in-diff, event study, synthetic control, power/MDE | `holdout_truth` | ⏳ |
| 03 | Paywall RDD | Does a discount shown above an engagement score lift conversion? | sharp RDD, bandwidth choice, density and placebo tests | known jump at the cutoff | ⏳ |
| 04 | Win-back uplift | Who should receive the offer? | T-/X-learner, causal forest, Qini/AUUC | Criteo Uplift / Hillstrom (real, randomized) | ⏳ |
| 05 | MMM + allocation | How should the budget be split? | Bayesian MMM calibrated with the lift test, constrained optimizer | true response curves and true optimum | ⏳ |

## The scenario in numbers (default seed)

- 40 geos in 4 launch markets (BR, MX, US, ES), 730 days, ~3,800 installs/day of which ~52% organic.
- 5 paid channels: search, social, video (flighted), ad network, influencer (flighted).
- True marginal CPI at the planned budget ranges from about **$1.9 (influencer) to $5.1 (ad network)**, while average
  CPIs all sit between $1.5 and $1.9. Average CPI hides where the next dollar should go, and notebook 05 checks whether an MMM can see it.

## Results so far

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

## Quick start

```bash
git clone https://github.com/<your-user>/fotosfy-growth-lab.git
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
- **Methods that work here can still fail in production** when their identification assumptions break (parallel trends, no manipulation at the cutoff, randomization).
  Each notebook states those assumptions and what would break them.

## Resumo em português

Laboratório de mensuração de UA para o Fotosfy, um app de fotos que pretendo lançar. Um simulador com **ground truth conhecido**
(adstock, saturação, sazonalidade, funil de assinatura, geo holdout) serve de base para avaliar forecasting, diff-in-diff,
regression discontinuity, uplift modeling e alocação de orçamento via MMM. **Todos os dados do Fotosfy aqui são simulados**;
os módulos que usam datasets públicos reais indicam isso.

## License

MIT
