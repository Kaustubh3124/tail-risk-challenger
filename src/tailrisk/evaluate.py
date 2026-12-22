"""Score the forecasts and apply the approval rule from docs/protocol.md."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import backtest as bt
from .pipeline import CANDIDATE, CHAMPION

CRITICAL = 1.645                # one-sided 5%
ORDER = ["HS", "EWMA", "GARCH-t", "GJR-FHS", "GBM", "NN", "GJR-FHS+CP", "GBM+CP", "NN+CP"]


def add_scores(fc, cfg):
    """Per-row losses and breaches; rolling breach counts and capital run over the whole history."""
    f = fc.copy()
    f["fz"] = bt.fz_loss(f["next_ret"], f["var975"], f["es975"], 0.025)
    f["pin99"] = bt.pinball(f["next_ret"], f["var99"], 0.01)
    f["b99"], f["b975"] = f["loss"] > f["var99"], f["loss"] > f["var975"]
    parts = []
    for _, g in f.groupby(["model", "book"], sort=False):
        g = g.sort_values("date").copy()
        g["n250"] = bt.rolling_breaches(g["b99"]).to_numpy()
        g["n250_975"] = bt.rolling_breaches(g["b975"]).to_numpy()
        g["capital"] = bt.capital(g["var99"], g["b99"], cfg["capital"])
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def by_book(f):
    rows = []
    for (m, b), g in f.groupby(["model", "book"]):
        z, pz = bt.acerbi_szekely(g["next_ret"], g["var975"], g["es975"], 0.025)
        rows.append({"model": m, "book": b, "days": len(g), "breaches99": int(g.b99.sum()), "rate99": g.b99.mean(),
                     "rate975": g.b975.mean(), "kupiec99": bt.kupiec(g.b99, 0.01), "kupiec975": bt.kupiec(g.b975, 0.025),
                     "cc99": bt.christoffersen(g.b99, 0.01), "es_z": z, "es_p": pz, "worst250": int(g.n250.max()),
                     "zone": bt.zone(g.n250.max()), "frtb_fail": bool((g.n250 > 12).any() or (g.n250_975 > 30).any()),
                     "fz": g.fz.mean(), "avg_var99": g.var99.mean(), "capital": g.capital.mean()})
    return pd.DataFrame(rows)


def summary(f, books):
    g = books.groupby("model")
    s = pd.DataFrame({
        "fz": g.fz.mean(), "rate99": f.groupby("model").b99.mean(), "rate975": f.groupby("model").b975.mean(),
        "kupiec_pass": g.kupiec99.apply(lambda p: int((p > 0.05).sum())),
        "cc_pass": g.cc99.apply(lambda p: int((p > 0.05).sum())),
        "es_pass": g.es_p.apply(lambda p: int((p > 0.05).sum())),
        "red_books": g.zone.apply(lambda z: int((z == "red").sum())),
        "frtb_fail": g.frtb_fail.sum(), "avg_var99": g.avg_var99.mean(), "capital": g.capital.mean()})
    return s.reindex([m for m in ORDER if m in s.index])


def daily(f, col="fz"):
    """Cross-book average per day. Books move together, so days are the independent unit."""
    return f.pivot_table(index="next_date", columns="model", values=col, aggfunc="mean")


def leads(hold):
    """Daily lead of the challenger over the champion, with the same correction (fair) and without (real):
    champion's FZ loss minus the challenger's, mean of all books."""
    d = daily(hold)
    return {"fair": d[CHAMPION + "+CP"] - d[CANDIDATE], "real": d[CHAMPION] - d[CANDIDATE]}


def days_to_break(lead):
    """How many of the challenger's best days must go before its lead is not significant, and t without them."""
    order = lead.sort_values(ascending=False).index
    for k in range(len(lead)):
        t = bt.diebold_mariano(lead.drop(order[:k]), 0)[1]
        if t < CRITICAL:
            return k, t
    raise ValueError("never")


def compare(f, a, b, col="fz"):
    d = daily(f, col)
    diff, t = bt.diebold_mariano(d[a], d[b])
    per = [bt.diebold_mariano(g[g.model == a].sort_values("date")[col], g[g.model == b].sort_values("date")[col])
           for _, g in f.groupby("book")]
    return {"a": a, "b": b, "diff": diff, "t": t, "p_one_sided": float(stats.norm.cdf(t)),
            "books_better": int(sum(x[0] < 0 for x in per)), "books_sig_better": int(sum(x[1] < -CRITICAL for x in per)),
            "books_sig_worse": int(sum(x[1] > CRITICAL for x in per))}


def bootstrap_rate(f, model, col="b99", block=20, n=4000, seed=0):
    """95% interval for the pooled breach rate, resampling blocks of days across all books at once."""
    d = daily(f[f.model == model].assign(**{col: lambda x: x[col].astype(float)}), col)[model].to_numpy()
    rng, T = np.random.default_rng(seed), len(d)
    k = int(np.ceil(T / block))
    ix = (rng.integers(0, T, (n, k))[:, :, None] + np.arange(block)) % T
    return [float(q) for q in np.quantile(d[ix.reshape(n, -1)[:, :T]].mean(1), [0.025, 0.975])]


def kupiec_power(days, true_rates=(0.0125, 0.015, 0.02, 0.025, 0.03)):
    """Chance that Kupiec's test at 5% rejects a 99% VaR whose real breach rate is higher."""
    x = np.arange(days + 1)
    reject = np.array([bt.kupiec(np.r_[np.ones(k), np.zeros(days - k)], 0.01) < 0.05 if k < 150 else True for k in x])
    return {r: float(stats.binom.pmf(x, days, r)[reject].sum()) for r in true_rates}


def decision(books, h1):
    c = books[books.model == CANDIDATE]
    n = len(c)
    checks = {
        "Lower loss than the champion (H1, p < 0.05)": bool(h1["t"] < 0 and h1["p_one_sided"] < 0.05),
        f"Kupiec 99% passed by at least 7 of {n} books": bool((c.kupiec99 > 0.05).sum() >= 7),
        "No book ever in the Basel red zone": bool((c.zone != "red").all()),
        f"Acerbi-Szekely ES passed by at least 7 of {n} books": bool((c.es_p > 0.05).sum() >= 7),
    }
    return checks, all(checks.values())


def evaluate(fc, cfg):
    f = add_scores(fc, cfg)
    hold = pd.Timestamp(cfg["periods"]["holdout_start"])
    cut = {"design": f[f.next_date < hold], "holdout": f[f.next_date >= hold]}
    # breach counts at the start of the hold-out must not reach back into the design period
    h = []
    for _, g in cut["holdout"].groupby(["model", "book"], sort=False):
        g = g.sort_values("date").copy()
        g["n250"], g["n250_975"] = bt.rolling_breaches(g.b99).to_numpy(), bt.rolling_breaches(g.b975).to_numpy()
        h.append(g)
    cut["holdout"] = pd.concat(h, ignore_index=True)
    out = {"scored": f}
    for k, x in cut.items():
        b = by_book(x)
        out[k] = {"rows": x, "books": b, "summary": summary(x, b)}
    x = cut["holdout"]
    out["tests"] = [compare(x, "GBM+CP", "GJR-FHS+CP"), compare(x, "GBM", "GJR-FHS"), compare(x, "NN", "GJR-FHS"),
                    compare(x, "GBM+CP", CHAMPION), compare(x, "GJR-FHS+CP", CHAMPION), compare(x, CHAMPION, "HS")]
    out["ci99"] = {m: bootstrap_rate(x, m) for m in ORDER}
    out["power"] = kupiec_power(x[x.model == CHAMPION].next_date.nunique())
    out["checks"], out["approved"] = decision(out["holdout"]["books"], out["tests"][0])
    return out
