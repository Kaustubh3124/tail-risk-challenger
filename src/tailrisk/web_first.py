"""Builds docs/first/index.html, the page of the first study: one file, with its data, code and font inside.

The page works in percent of the portfolio, shown as INR crore on a book of INR 100 crore.
"""
from __future__ import annotations

import base64
import json

import numpy as np
import pandas as pd

from . import backtest as bt, evaluate
from .pipeline import CANDIDATE, CHAMPION, root

MODELS = ["HS", "EWMA", "GARCH-t", CHAMPION, CANDIDATE]
YEAR = 250
FLAT = 3.0                      # a player who never moves the limit


def points(loss, limit):
    """Score of the game: 1% of the limit plus the part of the loss beyond it. This is the 99% quantile
    loss, minus a term that is the same for everyone."""
    return 0.01 * limit + np.maximum(loss - limit, 0)


def b64(x, kind="<f4"):
    return base64.b64encode(np.asarray(x, dtype=kind).tobytes()).decode()


def pack(ev):
    """Everything the page draws, as base64 arrays."""
    f = ev["scored"]
    dates = pd.DatetimeIndex(sorted(f.next_date.unique()))
    lead = evaluate.leads(ev["holdout"]["rows"])
    books = {}
    for b, g in f[f.model.isin(MODELS)].groupby("book"):
        var = g.pivot(index="next_date", columns="model", values="var99").reindex(dates) * 100
        loss = g[g.model == CHAMPION].set_index("next_date").loss.reindex(dates) * 100
        books[b] = {"loss": b64(loss)} | {m: b64(var[m]) for m in MODELS}
    return {"dates": [f"{d:%Y-%m-%d}" for d in dates], "first": int(dates.searchsorted(lead["fair"].index[0])),
            "books": books, "lead": {k: b64(v, "<f8") for k, v in lead.items()}}


def one_year(hold):
    """Share of all one-year stretches, over all books, in which each player beats the champion, and the
    number of books on which the champion beats the flat limit over the whole hold-out."""
    wins, full = {CANDIDATE: [], "flat": []}, 0
    for _, g in hold.groupby("book"):
        v = g.pivot(index="next_date", columns="model", values="var99") * 100
        loss = g[g.model == CHAMPION].set_index("next_date").loss * 100
        base = points(loss, v[CHAMPION])
        full += int(base.sum() < points(loss, FLAT).sum())
        for k, limit in ((CANDIDATE, v[CANDIDATE]), ("flat", FLAT)):
            gap = (points(loss, limit) - base).rolling(YEAR).sum().dropna()
            wins[k].append(gap < 0)
    return {k: float(pd.concat(w).mean()) for k, w in wins.items()} | {"full": full}


def tests(kupiec, es):
    """How a model did on the coverage test and the loss-size test, in words."""
    if kupiec == es == 8:
        return "It passes both tests on all 8 portfolios."
    if kupiec == es == 0:
        return "It fails both tests on all 8 portfolios."
    return f"It fails the coverage test on {8 - kupiec} of 8 portfolios and the loss-size test on {8 - es}."


def facts(ev, rob):
    """Every number written in the page's text."""
    hold, s = ev["holdout"]["rows"], ev["holdout"]["summary"]
    lead, year = evaluate.leads(hold)["fair"], one_year(hold)
    own = ev["holdout"]["books"].query("model == @CANDIDATE")
    n = len(lead)
    return {
        "days": f"{n:,}", "dots": f"{n * hold.book.nunique():,}", "expected": f"{n * hold.book.nunique() * 0.01:.0f}",
        "t": f"{bt.diebold_mariano(lead, 0)[1]:.2f}", "k": str(evaluate.days_to_break(lead)[0]), "share": f"{rob['share_2022_23']:.0%}",
        "kupiec": str(s.kupiec_pass[CANDIDATE]), "es": str(s.es_pass[CANDIDATE]), "worst250": f"{own.worst250.max():.0f}",
        "cap_ml": f"{s.capital[CANDIDATE] * 100:.1f}", "cap_std": f"{s.capital[CHAMPION] * 100:.1f}",
        "year_ml": f"{year[CANDIDATE]:.0%}", "year_flat": f"{year['flat']:.0%}",
        "flat_books": str(year["full"]),
    } | {f"tests_{k}": tests(s.kupiec_pass[m], s.es_pass[m]) for k, m in zip(("hs", "ewma", "garch", "std", "ml"), MODELS)}


def table(ev):
    """The dots chart as a table, for screen readers and anyone who wants the numbers."""
    x, s = ev["holdout"]["rows"], ev["holdout"]["summary"]
    names = {"HS": "Historical simulation", "EWMA": "RiskMetrics", "GARCH-t": "GARCH-t",
             CHAMPION: "Standard model", CANDIDATE: "ML model"}
    return "".join(
        f"<tr><th scope=row>{names[m]}</th><td>{int(x[x.model == m].b99.sum())}</td><td>{s.rate99[m]:.2%}</td>"
        f"<td>{s.kupiec_pass[m]} of 8</td><td>{s.es_pass[m]} of 8</td><td>{s.capital[m]:.1%}</td></tr>" for m in MODELS)


def build(ev, rob):
    web = root() / "web" / "first"
    read = lambda name: (web / name).read_text(encoding="utf-8")
    fill = {"css": read("style.css"), "score": read("score.js"), "page": read("page.js"), "table": table(ev),
            "data": json.dumps(pack(ev), separators=(",", ":"))} | facts(ev, rob)
    html = read("index.html")
    for k, v in fill.items():
        html = html.replace("{{" + k + "}}", v)
    return html.replace("{{font}}", base64.b64encode((root() / "web" / "archivo.woff2").read_bytes()).decode())
