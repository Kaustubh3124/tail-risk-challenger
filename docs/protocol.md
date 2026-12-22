# Test protocol

Written and committed before any model was scored on the hold-out period. Changes after that point
are listed at the bottom, with the reason.

## Question

A bank measures one-day market risk with a conventional model (the *champion*). Can a machine
learning model (the *challenger*) measure it better, and would it pass the bank's own validation?

## Data split

| Period | Use |
|---|---|
| 2018-01 to 2019-12 | training only |
| 2020-01 to 2021-12 | **design**: choose features, hyper-parameters, conformal step size |
| 2022-01 to 2026-10 | **hold-out**: scored once, with everything frozen |

Inside both test periods, forecasts are walk-forward. A forecast for day t+1 uses data up to the
close of day t. ML models are refitted every quarter on an expanding window.

COVID falls in the design period, so the hold-out has no crash of that size. Both are reported.

## Books

Eight rule-based books, re-formed quarterly from data available at the time. None is used to train
the ML models. They train on randomly generated portfolios instead, so every book is a desk the
model has never seen.

## Measures

One-day 99% VaR, 97.5% VaR and 97.5% Expected Shortfall.

## Models

Champion: GJR-GARCH filtered historical simulation (FHS). It is the strongest conventional model,
chosen on purpose: beating plain historical simulation would prove little.
Other benchmarks: historical simulation (250 days), RiskMetrics EWMA, GARCH-t.
Challengers: gradient boosting (quantile loss), a small neural network (joint VaR-ES loss), each with and
without an online conformal correction. The champion also gets the same correction, so that any gain
from it is not credited to ML.

## Frozen after the design period

| Choice | Value | Evidence (design period, FZ loss, lower is better) |
|---|---|---|
| ML starting point | champion's volatility forecast | first version used EWMA volatility: best score −2.845, against −3.030 for the champion |
| Capacity control | last 20% of training days decide training length, then refit on all | without it, more trees or epochs always scored worse |
| Gradient boosting | 4 leaves, at least 4,000 rows per leaf | −3.055, best of 4 settings |
| Neural network | 8 hidden units, weight decay 0.1 | −2.869, best of 4 settings |
| Conformal step | 0.05 | 0.1 scored slightly better but was at the edge of the grid and raised average VaR 5–14% |

In all, 9 gradient-boosting and 9 neural-network settings were tried across two rounds. With that
many tries, a 0.025 lead over the champion on two years could easily be luck. The hold-out decides.

**Candidate for approval:** gradient boosting with the conformal correction (GBM+CP).

## Hypotheses (hold-out, all books pooled)

- **H1** GBM+CP has a lower Fissler-Ziegel loss than the champion with the same correction
  (GJR-FHS+CP). Diebold-Mariano on the daily cross-book average loss, HAC errors, one-sided 5%.
  GBM against GJR-FHS, both uncorrected, is reported next to it.
- **H2** The conformal correction brings 99% VaR exceedances closer to 1% for the challenger.
- **H3** GBM+CP needs less capital than the uncorrected champion (Basel 2.5 formula, multiplier included).

## Approval rule

The challenger replaces the champion only if all four hold on the hold-out:

1. H1 is supported.
2. Kupiec's test (5%) is passed by at least 7 of 8 books at 99%.
3. No book is ever in the Basel red zone.
4. The Acerbi-Szekely ES test (5%) is passed by at least 7 of 8 books.

Otherwise the recommendation is to keep the champion, and the report says so.

## Changes after the hold-out was scored

None.
