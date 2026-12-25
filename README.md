# options-vol-surface

[![tests](https://github.com/JosephBL27/options-vol-surface/actions/workflows/tests.yml/badge.svg)](https://github.com/JosephBL27/options-vol-surface/actions/workflows/tests.yml)

Implied volatility surfaces from raw end-of-day option quotes. Forwards come from put-call parity, IVs are Black-76 on bid, mid and ask, each expiry gets an SVI smile that is checked for butterfly and calendar arbitrage, and risk-neutral odds are read straight off the fitted smile.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/smiles-dark.png">
  <img alt="MU implied volatility smiles for four expiries on 20 November 2026, each quote's bid-ask IV shown as a bar with the fitted SVI curve through them" src="figures/smiles-light.png">
</picture>

This is a standalone version of the surface engine behind a private options desk, where it refits intraday from a live feed. The private build adds a C++ fitting kernel and a trading-session clock; everything here runs on numpy and scipy.

## Quick start

```bash
pip install -e ".[dev]"
python -m volsurface data/sample/MU_2026-11-20.csv --rates data/tbill_13wk.csv
pytest -q
```

```python
from volsurface import build_surface
from volsurface.data import load_chain
from volsurface.rates import load_tbill_csv, rate_on

chain = load_chain("data/sample/SPY_2026-11-20.csv")
surf = build_surface(chain, r=rate_on("2026-11-20", load_tbill_csv("data/tbill_13wk.csv")))
surf.summary()                       # ATM vol, 25-delta risk reversal and butterfly, fit error, per expiry
surf.vol("2026-12-18", K=650.0)      # smile vol at any strike
surf.strike_for_delta("2026-12-18", 0.25, call=False)
```

## Results on the sample chains

Three names at the 20 Nov 2026 close, four expiries each (14 to 56 days), 13-week bill at 4.21% continuous.

| | quotes fitted | fit error (RMSE, vol pts) | fit inside the bid-ask | arbitrage checks | build time (laptop) |
|---|---|---|---|---|---|
| MU | 97 | 0.26 to 0.91 | 100% | butterfly and calendar pass | 0.55 s |
| SPY | 88 | 0.27 to 0.34 | 29% to 63% | butterfly and calendar pass | 0.85 s |
| NVDA | 70 | 0.29 to 1.68 | 96% to 100% | butterfly and calendar pass | 0.43 s |

SPY's spreads are a few tenths of a vol point wide, so a smooth five-parameter smile lands inside fewer of them while still missing by about 0.3 points. Single names have wider markets and the fit sits inside nearly every one.

Checked against the data vendor's own columns (which the library never reads as inputs): own IV minus vendor IV has a median within 0.1 vol points on all three names, and own gamma over vendor gamma has a median of 1.016 (MU), 0.987 (SPY) and 0.984 (NVDA) across the near-the-money quotes.

## How it works

**Forward.** For each expiry, `forward.parity_forward` fits C - P = DF·(F - K) on near-the-money strike pairs with a soft-L1 loss, residuals scaled by the average half-spread, so a stale or crossed pair cannot move F much. Dividends, borrow and funding all end up inside F, which is why everything downstream works on the forward rather than on spot.

**Discount factor.** DF comes from the 13-week Treasury bill, not from the chain. Letting the regression fit DF as well shows why: on these chains the implied rate comes back between -12.6% and +77% with standard errors of 1.0 to 25.6 percentage points. Parity cannot identify the rate at listed tenors.

**Implied vol.** `black76.implied_total_std` solves for σ√T on the out-of-the-money side of each strike (through parity), where the price carries the most information. Newton starts at the inflection point s = √(2|ln F/K|), and a bisection bracket catches any step that leaves it. Out-of-the-money round trips agree to 1e-9 relative at vols from 5% to 300%.

**Smile.** Raw SVI, w(k) = a + b(ρ(k - m) + √((k - m)² + σ²)), fitted in IV space with weights of one over the IV spread. Starting points come from the quasi-explicit reduction: with (m, σ) fixed the other three parameters are a linear least-squares problem, so a coarse grid of about 17 by 16 points gives six good starts for the nonlinear fit. Three penalties keep the smile admissible: Gatheral and Jacquier's density factor g(k) ≥ 0 on a grid half a unit of log-moneyness past the quotes, a non-negative variance floor, and Lee's wing bound b(1 + |ρ|) ≤ 2.

**Term structure.** `svi.calendar_check` requires total variance to rise with maturity at every log-moneyness both fits cover.

**Odds.** `density.density` is the Breeden-Litzenberger density in closed form through g(k), so it is non-negative exactly where the smile is free of butterfly arbitrage. `density.prob_above` keeps the skew term, N(d₂) - n(d₂)·w′(k)/(2√w); without it the odds of a large rally come out too high.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/spy_density-dark.png">
  <img alt="SPY risk-neutral density from the fitted smile against a flat-vol lognormal, with the priced odds of a 20% fall and a 10% rise" src="figures/spy_density-light.png">
</picture>

**American exercise.** Listed equity options are American and the inversion assumes European. `american.early_exercise_premium_put` measures the gap as American minus European on one Cox-Ross-Rubinstein tree, which cancels most of the tree's own error. The premium is concentrated in deep in-the-money puts, which the fit does not use.

## Skew through time

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/mu_history-dark.png">
  <img alt="MU 30-day at-the-money implied volatility and 25-delta risk reversal from one chain a month, October 2024 to November 2026, with three months missing from the sample" src="figures/mu_history-light.png">
</picture>

Each point is a whole surface, fitted exactly as above and then read at 30 days: at-the-money vol interpolated in total variance, and the 25-delta risk reversal (call vol minus put vol, so a negative number means puts are dearer) on the expiry closest to 30 days. Across 23 monthly chains, MU's 30-day vol ran from 38.7% in July 2025 to 102.6% in June 2026, with a median of 55.4%. The risk reversal was below zero in 18 of the 23 months, with a median of -2.0 vol points, and the most put-skewed reading is the last one, -7.0 on 2 November 2026. Level and skew barely moved together: their correlation is 0.07 in levels and -0.03 in month-to-month changes. The sample has no MU chain for September 2025, April 2026 or May 2026, so the lines break there.

## Layout

```
volsurface/
  black76.py   prices, implied vol, greeks on the forward
  forward.py   put-call parity forward, soft-L1 loss
  rates.py     T-bill discount yield to a continuous rate
  svi.py       raw SVI fit, butterfly factor, calendar check
  density.py   risk-neutral density and priced odds
  american.py  early exercise premium on a CRR tree
  surface.py   one chain in, a fitted surface out
scripts/       figures and a DoltHub fetcher
data/          sample chains and bill rates (see data/README.md)
tests/         21 tests, including the three sample chains end to end
```

## Limitations

End-of-day quotes only, one snapshot per day, so there is no intraday synchronisation of call and put quotes. The sample chains list about 25 strikes per expiry. Time runs on a calendar-day clock. SVI is a parametric smile and will not chase a single kinked quote; that is the point of it, but a kink the market really has gets smoothed away too.

## Data and licence

Code: MIT. Sample option data: DoltHub's `post-no-preference/options` (CC BY-SA 4.0), so the sample files and figures derived from them are CC BY-SA 4.0 as well. Bill rates: U.S. Treasury, public domain. Details in [data/README.md](data/README.md).

## References

- F. Black (1976), The pricing of commodity contracts. *Journal of Financial Economics* 3.
- D. Breeden and R. Litzenberger (1978), Prices of state-contingent claims implicit in option prices. *Journal of Business* 51.
- J. Cox, S. Ross and M. Rubinstein (1979), Option pricing: a simplified approach. *Journal of Financial Economics* 7.
- R. Lee (2004), The moment formula for implied volatility at extreme strikes. *Mathematical Finance* 14.
- Zeliade Systems (2009), Quasi-explicit calibration of Gatheral's SVI model. White paper.
- J. Gatheral and A. Jacquier (2014), Arbitrage-free SVI volatility surfaces. *Quantitative Finance* 14.
