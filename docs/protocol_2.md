# Protocol of the second study

Written and committed before any inspector was run on the test years. Changes after that point are listed at
the bottom, with the reason.

## Question

The first study asked which risk model is better. This one asks something more basic. The true risk of a
portfolio is never observed, not even afterwards. So how would a bank find out that its model is wrong, and
how fast could anyone possibly find out?

## Idea

A model that says "a 1% chance of losing more than this" should be happy to sell, for ₹1, a ticket that pays
₹100 when it happens. An *inspector* starts with ₹1 and buys such tickets from the model at the model's own
prices. If the model is right, the chance of ever reaching ₹20 is at most 5%, no matter how the inspector bets
or how long it plays. So ₹20 is proof, at the usual 5% level.

There are three tickets: the loss passes the 99% VaR, it passes the 97.5% VaR, and one that pays by how far the
loss goes beyond the 97.5% VaR, priced from the Expected Shortfall. After a proof the inspector starts again with ₹1.

## Who plays

**Models under inspection:** historical simulation (HS, 250 days), RiskMetrics (EWMA), GARCH-t, GJR-FHS, the
AI inspector's own limits, and the room (below). In India also GBM+CP from the first study.

**Inspectors**

| | How it bets |
|---|---|
| AI | half the money follows a neural network trained on many markets, half follows the published rule |
| volatility | the same, but the belief comes from GJR-GARCH volatility and a pooled tail. No machine learning |
| published | GREM, from *E-backtesting* by Wang, Wang and Ziegel. It picks stakes from the past record |
| counter | the same kind of rule, but it only sees whether the 99% limit broke |
| red zone | Basel's count: 10 breaks within 250 days |

**The room:** HS, EWMA, GARCH-t, GJR-FHS and the AI start with ₹1 each. The room's limit is the loss that the
members, weighted by their money, think has a 1% chance of being passed. Every day they bet against each other
on whether it breaks.

## Data split

| Data | Period | Use |
|---|---|---|
| 36 other markets (22 currencies, 11 share indices, gold, oil, gas) | to 1989 | **design** |
| the same | 1990 to 2026 | **test**, scored once |
| eight Indian portfolios of the first study | 2020 to 2021 | **design** |
| the same | 2022 to 2026 | **test**, but used for the second time |

Share indices and gold end in 2015, because the public source does. A market counts on a given day only if under
10% of its prices were unchanged over the last 750 days and it had at least 220 prices in the last year. This
drops pegged currencies and uses the past only.

The network is trained again every three years, only on days before that date. For India it is trained on the
other markets alone, so it never sees an Indian portfolio.

## What I already know about the test data

- The first study scored all conventional models on India 2022 to 2026. I know, for example, that HS broke its
  99% limit on 1.32% of days and passed Kupiec's test on 7 of 8 portfolios. India is therefore not a blind test.
- While loading the index files I printed the standard deviation and worst day of each over its full history.
  No forecast was made and no bet was scored on them.
- 1998, 2008 and 2020 are no secret to anyone.

## Frozen after the design years

| Choice | Value | What was tried (evidence in the design years) |
|---|---|---|
| Belief | network on the market's own past returns | gradient boosting from the first study came first. As an inspector it was no better than plain volatility |
| Network | 8 hidden units, separate scales for losses and gains, weight decay 0.001 | 10 versions, from 0.92 to 1.99 nats per market-year. This one was the best |
| Boldness | half on the network, half on the published rule | 10 rules. Everything on the network gives more proofs (461 against 403) but lost everything on the Korean won, a managed currency |
| Published opponent | GREM | the strongest of their three: 161 proofs, against 123 for GREE and 103 for GREL |
| The room | one question a day (did the 1% limit break?), no tax on wealth | 4 sets of questions, with and without a tax. All scored about the same, so I took the simplest |

Design result, proofs in 193 market-years, 1975 to 1989 (3 nats of evidence are worth one proof):

| Inspector | HS | EWMA | GARCH-t | GJR-FHS | AI's limits | The room |
|---|---|---|---|---|---|---|
| AI | 122 | 147 | 70 | 64 | – | 12 |
| volatility | 81 | 108 | 34 | 21 | 23 | 5 |
| published | 29 | 91 | 27 | 12 | 20 | 5 |
| counter | 10 | 37 | 16 | 4 | 10 | 3 |
| red zone | 10 | 17 | 10 | 6 | 7 | 3 |

With this much choice the design numbers flatter the AI and the room. The test decides.

## Hypotheses

On the other markets, 1990 to 2026:

- **H1** The AI inspector gathers more evidence per market-year than the published rule (average over the four
  conventional models).
- **H2** It also gathers more than the volatility inspector, so the network earns its place.
- **H3** The room is harder to prove wrong than the best conventional model: the AI inspector gathers less
  evidence against the room than against GJR-FHS. The AI is a member of the room, so the volatility
  inspector's result is reported next to it.
- **H4** The room's limits are more accurate than those of GJR-FHS (Fissler-Ziegel loss).

On India, 2022 to 2026:

- **H5** The AI inspector proves HS wrong on at least 4 of 8 portfolios, although HS passes Kupiec's test on 7.

**How H1 to H4 are decided.** Markets fall together, so 36 markets in one year are not 36 observations. Whole
calendar years are drawn again 10,000 times with all markets in them. One-sided 5%, with Holm's correction for
four questions. The code is `verdicts` in `src/tailrisk/race.py`.

## Reported whatever comes out

All inspectors against all models, including where the AI adds nothing. How close the inspectors get to the
theoretical speed limit, in two artificial worlds where the truth is known (`src/tailrisk/lab.py`, 1,000 markets
for the right model and 300 for each wrong one, ten years each). There the right model may be accused in at most
5% of markets. If it is accused more often, the code is wrong.

## Changes after the test years were scored

**One data error, found after the first run and fixed.** In October 2021 Venezuela cut six zeros off its currency. My
data showed that as a one-day gain of 99 million percent, and every model's limits for that currency were nonsense for
three years afterwards. Overnight price changes by more than a factor of ten are now treated as a change of units and
left out. Only Venezuela has any (four days). The study was then run a second time, with nothing else changed:

| | First run | After the fix |
|---|---|---|
| H1, extra evidence per market-year (nats) | 1.057, p < 0.001 | 1.074, p < 0.001 |
| H2 | 0.316, p < 0.001 | 0.322, p < 0.001 |
| H3 | 0.381, p < 0.001 | 0.381, p < 0.001 |
| H4, lower Fissler-Ziegel loss | 0.015, p = 0.025 | 0.022, p < 0.001 |
| H5, portfolios on which HS is proved wrong | 8 of 8 | 8 of 8 |

All five hypotheses hold in both runs. The tables in the paper and on the page come from the second one.

**Two checks added after the test.** Both questions came up while I was writing the paper, so neither was planned. Same
days, same networks, same rules (`afterwards` in `src/tailrisk/race.py`).

| | Proofs by the AI | Proofs by the volatility inspector | Average 99% limit | Fissler-Ziegel loss |
|---|---|---|---|---|
| GJR-FHS | 143 | 38 | 2.26% | −4.014 |
| GJR-FHS raised to the room's average | 120 | 25 | 2.30% | −4.016 |
| The room without the AI | 131 | 49 | 2.25% | −4.015 |
| The room | 26 | 15 | 2.30% | −4.037 |

Caution explains a part of the room's advantage, and the network nearly all of the rest.
