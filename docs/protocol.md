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
Challengers: gradient boosting (quantile loss), neural network (joint VaR-ES loss), each with and
without an online conformal correction. The champion also gets the same correction, so that any gain
from it is not credited to ML.

## Hypotheses (hold-out, all books pooled)

- **H1** The better challenger on the design period has a lower Fissler-Ziegel loss than the champion.
  Diebold-Mariano on the daily cross-book average loss, HAC errors, one-sided 5%.
- **H2** The conformal correction brings 99% VaR exceedances closer to 1% for the challenger.
- **H3** The challenger needs less capital than the champion (Basel 2.5 formula, multiplier included).

## Approval rule

The challenger replaces the champion only if all four hold on the hold-out:

1. H1 is supported.
2. Kupiec's test (5%) is passed by at least 7 of 8 books at 99%.
3. No book is ever in the Basel red zone.
4. The Acerbi-Szekely ES test (5%) is passed by at least 7 of 8 books.

Otherwise the recommendation is to keep the champion, and the report says so.

## Changes after the hold-out was scored

None.
