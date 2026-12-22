# tail-risk-challenger

Can machine learning measure market tail risk better than the model a bank already uses, and would it
survive the bank's own validation?

I built two ML models that forecast next-day Value at Risk and Expected Shortfall for eight Indian
equity books, and tested them against a strong conventional model on 1,188 days they had never seen.

**Answer: the ML model passed the approval rule I had fixed in advance. I still recommend against
replacing the existing model.** 93% of the gain came from 2022 and 2023, and from 2024 there is none.

![Cumulative advantage of the ML model](docs/img/edge.png)

Read [the validation report](docs/validation_report.pdf) (5 pages) for the full argument.

## Results on the hold-out (Jan 2022 to Oct 2026)

| Model | FZ loss (lower is better) | Days worse than 99% VaR | Kupiec passes | ES passes | Capital, % of book |
|---|---|---|---|---|---|
| Historical simulation | −3.326 | 1.32% | 7/8 | 6/8 | 30.9% |
| RiskMetrics EWMA | −3.362 | 2.35% | 0/8 | 0/8 | 28.9% |
| GARCH-t | −3.431 | 1.48% | 6/8 | 2/8 | 29.9% |
| **GJR-FHS (champion)** | −3.436 | 0.97% | 8/8 | 8/8 | 31.7% |
| Gradient boosting (GBM) | −3.463 | 1.00% | 8/8 | 7/8 | 31.3% |
| Neural network | −3.437 | 1.01% | 8/8 | 5/8 | 31.7% |
| **GBM + conformal (challenger)** | −3.453 | 0.86% | 8/8 | 8/8 | 32.6% |

What I checked after it passed:

- **Wrong opponent.** My rule compared it with a champion that had the same conformal correction, which
  turned out to hurt the champion. Against the plain champion, t = −1.3: not significant.
- **Luck.** Without its five best days, the win is no longer significant.
- **Seeds.** Four runs all point the same way, but only three are significant.
- **Is it even ML?** Pooling tail data across portfolios, with no ML, gives about a quarter of the GBM's gain.

## How it works

1. `books.py` forms eight books each quarter from data available at the time, plus 40 random portfolios
   for training. The ML models never see the eight books.
2. `benchmarks.py` has historical simulation, EWMA, GARCH-t and the champion, GJR-GARCH with filtered
   historical simulation.
3. `challengers.py` has the ML models. They start from the champion's volatility forecast and learn how
   the tail changes with market conditions: LightGBM on quantile loss, and a small JAX network on the
   Fissler-Ziegel loss, which scores VaR and ES jointly.
4. `conformal.py` corrects VaR online: up after a breach, slightly down otherwise.
5. `backtest.py` has Kupiec, Christoffersen, Acerbi-Szekely, Diebold-Mariano, Basel zones and capital.
6. `evaluate.py` applies the approval rule, and `robustness.py` attacks the result.

My first ML design lost to the champion on the design period, and got worse the more flexible it was.
40 portfolios over the same days are nowhere near 40 times the information. Starting from the
champion's volatility and letting a time-ordered validation window limit training fixed that.

## Run it

```bash
pip install -e ".[dev,app]"
```

```bash
tailrisk report
```

```bash
streamlit run app.py
```

```bash
pytest -q
```

`tailrisk report` scores the saved forecasts in seconds. `tailrisk forecast` refits everything (about
5 minutes on 4 cores) and `tailrisk robustness` reruns the extra checks (about 3 minutes).

The most important test is `tests/test_leakage.py`: it deletes the future and checks that no forecast changes.

## Data and limits

Daily NSE prices, Jan 2018 to Oct 2026, cleaned for splits, bonuses and demergers in my
[index-factory](https://github.com/Kaustubh3124/index-factory) project. The stock list comes from recent
NIFTY 500 lists, so some failed companies may be missing and real tails could be worse. The books hold cash
equities only. The hold-out has been used once and is no longer untouched. See [the protocol](docs/protocol.md).

Student project. Not investment advice.
