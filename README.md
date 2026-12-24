# tail-risk-challenger

How fast can a wrong risk model be caught?

[![The opening screen: losses of the S&P 500 in autumn 2008 break through the model's limit, and the AI inspector's rupee becomes 20](docs/img/page.png)](https://kaustubh3124.github.io/tail-risk-challenger/)

**[Play it in your browser](https://kaustubh3124.github.io/tail-risk-challenger/).** Bet ₹1 against a bank's risk
model on real days of the S&P 500. If you reach ₹20, you have proved the model wrong. An AI inspector bets alongside
you. (The same page runs on [Streamlit](https://tail-risk-challenger-ahcsmzeuj5zmg8rd3jszhs.streamlit.app/).)

**[Read the paper](docs/paper/paper.pdf)** (8 pages, with the proofs).

## The problem

A bank's risk model says every evening: "there is a 1% chance of losing more than this tomorrow". The next day brings
one loss. It does not bring the 1%. The true risk is never observed, not even afterwards, so nobody can look up
whether the model was right.

Regulators count how often the limit breaks. That is slow. Suppose a limit breaks twice as often as it should, at
random. A test that sees only the breaks, and may accuse a right model 1 time in 20, needs at least 3.1 years on average.
Basel's red zone has a 3% chance of noticing within a year.

## What I did

1. **Test by betting.** If the model is right, a ticket that pays ₹100 when the limit breaks is worth ₹1. Then nobody
   can turn ₹1 into ₹20 with a chance of more than 5%, however they bet and whenever they stop. So ₹20 is proof.
2. **Find the speed limit.** I prove how fast any test can possibly be, and split the evidence into three parts:
   how often the limit breaks, when, and how deep.
3. **Train an inspector.** A small neural network learns from many markets and places the bets. In two simulated
   worlds, where the truth is known, its bets gather 86% and 74% of all the evidence there is against historical
   simulation. Nobody has to trust the network. If it is wrong it loses money, and it still cannot prove a right model
   wrong more than 1 time in 20.
4. **Build a limit that is hard to prove wrong.** Five models bet against each other in a room and agree on one limit.
   Whatever markets do, nobody inside can get rich betting against it.

## What came out

36 markets, 1990 to 2026, 1,014 market-years. This data played no part in building anything. Number of times each model
was proved wrong:

| Model | AI inspector | Volatility inspector (no ML) | Published rule | Basel's red zone |
|---|---|---|---|---|
| Historical simulation | 716 | 643 | 146 | 80 |
| RiskMetrics | 526 | 466 | 306 | 77 |
| GARCH-t | 242 | 149 | 63 | 32 |
| GJR-FHS | 143 | 38 | 12 | 16 |
| **The room** | 26 | 15 | 9 | 7 |

If a model were right, an inspector that bets would prove it wrong at most twice in all 36 markets, on average.

![Every proof by the AI inspector, by market and date: 716 against historical simulation, 26 against the room](docs/img/proofs.png)

- The AI inspector proves historical simulation wrong once every 1.4 market-years. The red zone needs 12.7.
- Against the room it needs 39 market-years, against the best conventional model 7.1. Part of that is caution: the
  room's 99% limit averages 2.30%, against 2.26%. Raised to the same average, the conventional model is still proved
  wrong 120 times by the AI and 25 times by the inspector without ML. For the room it is 26 and 15 times.
- On eight Indian portfolios, 2022 to 2026, it proves historical simulation wrong on 8 of 8. The textbook test (Kupiec)
  had passed the same model on 7 of 8.
- I wrote down five predictions before I ran the test years ([protocol](docs/protocol_2.md)). All five held.

## Where it falls short

- **The effects shrank.** On the years I built it on, they were 1.3 to 3.1 times as large.
- **The AI is overconfident against good models.** Against GJR-FHS it expected 1.3 nats of evidence a year and got 0.5.
- **The room lives off the network.** Take the AI out, and the room is no better than the best conventional model: 131
  proofs instead of 26.
- **It is not always the best tool.** If a limit is simply 15% too low every day, a plain count finds it sooner. And
  against historical simulation an inspector without machine learning does nearly as well.
- **The data has gaps.** Share indices and gold end in 2015, because the public source does. One data error turned up
  after the first run. I fixed it and ran the study again; both results are in the protocol.
- **The pieces are not mine.** Betting tests go back to Ville and Kelly, the speed limit to Wald, and the ticket for
  Expected Shortfall is from Wang, Wang and Ziegel. The paper says what is known and what I add.

The original problem stays unsolved. Nobody can observe the true risk of a day. What can be known is how fast an
error shows, and how close one can get to that.

## The first study: can machine learning beat the bank's model?

Before this I built two ML models that forecast next-day Value at Risk and Expected Shortfall for eight Indian equity
portfolios, and tested them against a strong conventional model on 1,188 days they had never seen.

**The ML model passed the approval rule I had fixed in advance. I still recommend against replacing the existing
model.** 93% of the gain came from 2022 and 2023. Without its four best days the win is no longer significant.

| Model | FZ loss (lower is better) | Days worse than 99% VaR | Kupiec passes | ES passes | Capital, % of book |
|---|---|---|---|---|---|
| Historical simulation | −3.326 | 1.32% | 7/8 | 6/8 | 30.9% |
| RiskMetrics EWMA | −3.362 | 2.35% | 0/8 | 0/8 | 28.9% |
| GARCH-t | −3.431 | 1.48% | 6/8 | 2/8 | 29.9% |
| **GJR-FHS (champion)** | −3.436 | 0.97% | 8/8 | 8/8 | 31.7% |
| Gradient boosting (GBM) | −3.463 | 1.00% | 8/8 | 7/8 | 31.3% |
| Neural network | −3.437 | 1.01% | 8/8 | 5/8 | 31.7% |
| **GBM + conformal (challenger)** | −3.453 | 0.86% | 8/8 | 8/8 | 32.6% |

- **Wrong opponent.** My rule compared it with a champion that had the same conformal correction, which turned out to
  hurt the champion. Against the plain champion, t = −1.3: not significant.
- **Another score.** On the 99% quantile loss, which scores VaR alone, the two are level (t = −0.04).
- **Seeds.** Four runs all point the same way, but only three are significant.
- **Is it even ML?** Pooling tail data across portfolios, with no ML, gives about a quarter of the gain.

My first ML design lost to the champion, and got worse the more flexible it was. 40 portfolios over the same days are
nowhere near 40 times the information. Starting from the champion's volatility fixed that.

[Play the first study](https://kaustubh3124.github.io/tail-risk-challenger/docs/first/) ·
[Validation report](docs/validation_report.pdf) (5 pages) · [Protocol](docs/protocol.md)

## Where things are

| Second study | |
|---|---|
| `bets.py` | the tickets, the best split of the money, the betting rules, evidence |
| `inspector.py` | the network, trained on many markets, and its beliefs |
| `exchange.py` | the room in which models bet against each other |
| `markets.py`, `race.py` | 36 markets, and every inspector against every model on them |
| `lab.py` | two simulated worlds with a known truth |
| `web.py`, `web/` | the page. It runs the network in your browser, with no server behind it |
| `paper.py`, `docs/paper/` | the paper. Its numbers and figures come from `results/second` |

| First study | |
|---|---|
| `books.py`, `benchmarks.py` | eight portfolios, and the conventional models |
| `challengers.py`, `conformal.py` | the ML models, and the online correction of VaR |
| `backtest.py`, `evaluate.py`, `robustness.py` | backtests, the approval rule, and attacks on the result |
| `validation.py`, `web_first.py` | the validation report and the first page |

## Run it

```bash
pip install -e ".[dev,app,markets]"
```

```bash
pytest -q
```

```bash
tailrisk report
```

`tailrisk report` rebuilds the pages and the validation report from the saved results in seconds, and `tailrisk paper`
does the same for the paper. `tailrisk markets` downloads the prices of the 36 markets. `tailrisk race` and
`tailrisk lab` then run the second study again, in a few minutes each on 4 cores. `tailrisk forecast` refits the first
study (about 5 minutes). You can also open `docs/index.html` directly, or run `streamlit run app.py`.

The most useful tests: one deletes the future and checks that no forecast changes (`test_leakage.py`), one checks that a
right model is not accused too often (`test_bets.py`), and one checks that the page's JavaScript finds the same proofs on
the same days as the Python code (`test_page.py`).

## Data

Indian prices are daily NSE closes from January 2018 to October 2026, cleaned in my
[index-factory](https://github.com/Kaustubh3124/index-factory) project. The stock list comes from recent NIFTY 500
lists, so some failed companies may be missing and real tails could be worse. Exchange rates are from the Federal
Reserve and oil and gas prices from the EIA. Share indices and gold are from the R package qrmdata. The Indian years 2022
to 2026 have now been used twice.

Student project. Not investment advice.
