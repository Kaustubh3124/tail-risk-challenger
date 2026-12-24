"""The second study: how fast do different inspectors catch a wrong risk model?

`tailrisk race` attacks every model on every market with every inspector and saves summaries to results/second/.
The design of the study was fixed in docs/protocol_2.md before this was run on the test years.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import backtest as bt, bets, books, exchange, inspector as ai, markets
from .pipeline import CANDIDATE, root

INSPECTORS = ["AI", "volatility", "published", "counter", "red zone"]
MEMBERS = ["HS", "EWMA", "GARCH-t", "GJR-FHS", "AI"]
KEYS = ["date", "book"]


def beliefs(f, train, ask=None, refits=ai.REFITS, jobs=4):
    """Add to the forecasts what the two believing inspectors think of each day.

    sigma, refit: the network. gjr, vol_tail: a specialist without machine learning, who takes the volatility of a
    GJR-GARCH model and the tail that all markets together had up to the same refit date."""
    b, tail = ai.walk_forward(train, ask, refits, jobs)
    own = b.join(ai.limits(b, tail)).merge(f.loc[f["model"] == "HS", [*KEYS, "next_date", "loss", "gjr"]], on=KEYS)
    f = pd.concat([f.merge(b, on=KEYS), own.assign(model="AI")], ignore_index=True)
    return f[f.groupby(KEYS)["model"].transform("size") == f["model"].nunique()], tail


def pooled_tail(past, tail):
    """Tail multiples of the specialist: losses over GJR volatility, all markets, before each refit date."""
    out = tail.copy()
    for day in tail.index:
        z = past.loc[past["next_date"] < day, "loss"] / past.loc[past["next_date"] < day, "gjr"]
        if len(z) >= 800:                                    # before that, borrow the network's multiples
            out.loc[day] = np.quantile(z, 1 - bets.LEVELS)
    return out


def bet(f, tail, vol_tail):
    """Daily growth of each believer's money against each model."""
    lim = [f[c].to_numpy() for c in ("var99", "var975", "es975")]
    pay = bets.payoff(f["loss"].to_numpy(), *lim)
    q = tail.loc[f["refit"]].to_numpy() * f["sigma"].to_numpy()[:, None]
    v = vol_tail.loc[f["refit"]].to_numpy() * f["gjr"].to_numpy()[:, None]
    f = f.assign(depth=pay[:, 3], hit=pay[:, 1] > 0)
    b, f["ai_expected"], _ = bets.best(q, *lim)
    f["ai"] = bets.growth(b, pay)
    f["ai_when"] = bets.growth(bets.best(q, *lim, allowed=(1, 1, 0, 0))[0], pay)
    f["vol"] = bets.growth(bets.best(v, *lim)[0], pay)
    return f


def attack(d, past):
    """All inspectors against one model on one market. past: the market's losses before the first day of d."""
    d = d.sort_values("next_date")
    e, day, year = d["depth"].to_numpy(), d["next_date"].to_numpy(), d["next_date"].dt.year.to_numpy()
    new = bets.repriced(np.r_[past, d["loss"].to_numpy()[:-1]], d["var975"].to_numpy(), d["es975"].to_numpy(), e)
    played = {"AI": bets.play(bets.careful, d["ai"].to_numpy(), e, new), "AI alone": bets.play(bets.believer, d["ai"].to_numpy()),
              "volatility": bets.play(bets.careful, d["vol"].to_numpy(), e, new), "published": bets.play(bets.published, e, new),
              "counter": bets.play(bets.record_only, d["hit"].to_numpy() / .01), "red zone": (None, bets.red_zone(d["hit"].to_numpy()))}
    if d["model"].iloc[0] == "AI":                           # the AI cannot bet against itself
        played = {k: v for k, v in played.items() if not k.startswith("AI")}
    runs, years = [], []
    for who, (money, proof) in played.items():
        end = np.flatnonzero(proof)
        start = np.r_[0, end + 1]
        stop = np.r_[end, len(d) - 1]
        runs += [(who, day[a], day[b], b - a + 1, i < len(end)) for i, (a, b) in enumerate(zip(start, stop)) if a <= b]
        gain = np.zeros(len(d)) if money is None else money - np.where(np.r_[True, proof[:-1]], 0, np.r_[0, money[:-1]])
        years.append(pd.DataFrame({"year": year, "gain": gain, "proofs": proof}).groupby("year").agg(
            days=("gain", "size"), gain=("gain", "sum"), proofs=("proofs", "sum")).assign(inspector=who))
    where = {"model": d["model"].iloc[0], "book": d["book"].iloc[0]}
    return (pd.DataFrame(runs, columns=["inspector", "start", "end", "days", "proof"]).assign(**where),
            pd.concat(years).reset_index().assign(**where))


def attack_all(f, losses, jobs=4):
    """losses: every market's full history of losses, indexed by day."""
    todo = [(g, losses[b][losses[b].index < g["next_date"].min()].to_numpy()[-500:]) for (_, b), g in f.groupby(["model", "book"])]
    out = Parallel(n_jobs=jobs)(delayed(attack)(*t) for t in todo)
    return pd.concat([r for r, _ in out], ignore_index=True), pd.concat([y for _, y in out], ignore_index=True)


def kinds(f):
    """Where the evidence comes from: only how often the limit broke (the best fixed stake in hindsight), knowing
    when to bet on a break, and knowing when and how deep. Nats per market and year of 250 days."""
    out = []
    for (m, b), g in f[f["model"] != "AI"].groupby(["model", "book"]):
        rate = g["hit"].mean()
        often = len(g) * bets.kl(rate) if rate > .01 else 0.
        out.append((m, b, len(g), rate, often, np.log(g["ai_when"]).sum(), np.log(np.maximum(g["ai"], 1e-300)).sum(), g["ai_expected"].sum()))
    return pd.DataFrame(out, columns=["model", "book", "days", "rate", "often", "when", "all", "expected"])


def scores(f):
    """Accuracy of each model's limits by market and year."""
    r = -f["loss"]
    x = f[["model", "book"]].assign(year=f["next_date"].dt.year, days=1, fz=bt.fz_loss(r, f["var975"], f["es975"], .025),
                                    pin=bt.pinball(r, f["var99"], .01), b99=f["loss"] > f["var99"], b975=f["loss"] > f["var975"],
                                    var99=f["var99"])
    return x.groupby(["model", "book", "year"], as_index=False).sum()


def study(f, train, losses, ask=None, start=None, refits=ai.REFITS, vol_past=None, jobs=4):
    """Everything for one set of markets. Returns a dictionary of tables."""
    f, tail = beliefs(f, train, ask, refits, jobs)
    f = f[f["next_date"] >= pd.Timestamp(start)] if start else f
    room = exchange.trade(f, MEMBERS)
    f = pd.concat([f, room[["next_date", "book", "var975", "var99", "es975"]].merge(
        f[f["model"] == "HS"].drop(columns=["model", "var99", "var975", "es975"]), on=["next_date", "book"]).assign(model="Exchange")])
    past = vol_past if vol_past is not None else f[f["model"] == "HS"]
    f = bet(f, tail, pooled_tail(past, tail))
    runs, years = attack_all(f, losses, jobs)
    mean = f[f["model"].isin(MEMBERS)].groupby(["next_date", "book"], as_index=False)[["var99", "var975", "es975", "loss"]].mean()
    return {"days": f, "tail": tail, "room": room, "runs": runs, "years": years, "kinds": kinds(f),
            "scores": scores(pd.concat([f, mean.assign(model="Average")]))}


def redraw(diff, days, draws=10000, seed=0):
    """Mean of diff per day, with whole calendar years drawn again and again. Markets fall together, so a year of 35
    markets counts as one observation, not 35. Returns the estimate, a 90% interval and a one-sided p-value for > 0."""
    pick = np.random.default_rng(seed).integers(0, len(diff), (draws, len(diff)))
    s = diff[pick].sum(1) / days[pick].sum(1)
    return diff.sum() / days.sum(), *np.quantile(s, [.05, .95]), (1 + (s <= 0).sum()) / (1 + draws)


def _by_year(t, value, **where):
    for k, v in where.items():
        t = t[t[k].isin(v if isinstance(v, list) else [v])]
    return t.groupby("year")[[value, "days"]].sum()


def verdicts(o, conventional=markets.CLASSICAL):
    """The four hypotheses of docs/protocol_2.md that are tested on the untouched markets."""
    y, s, rows = o["years"], o["scores"], []

    def add(name, a, b, col, scale):
        rows.append((name, *redraw((a[col] - b[col]).to_numpy() * scale, a["days"].to_numpy())))
    who = lambda i, m: _by_year(y, "gain", inspector=i, model=m)
    add("H1 AI inspector gathers more evidence than the published rule", who("AI", conventional), who("published", conventional), "gain", 250)
    add("H2 the network beats a volatility specialist without ML", who("AI", conventional), who("volatility", conventional), "gain", 250)
    add("H3 the room leaks less than the best conventional model", who("AI", "GJR-FHS"), who("AI", "Exchange"), "gain", 250)
    fz = lambda m: _by_year(s, "fz", model=m)
    add("H4 the room is more accurate than the best conventional model", fz("GJR-FHS"), fz("Exchange"), "fz", 1)
    t = pd.DataFrame(rows, columns=["hypothesis", "estimate", "low", "high", "p"])
    order = t["p"].argsort().to_numpy()                      # Holm's correction for asking four questions
    t.loc[order, "p_holm"] = np.minimum(np.maximum.accumulate(t["p"].to_numpy()[order] * (len(t) - np.arange(len(t)))), 1)
    return t.assign(supported=t["p_holm"] < .05)


def summary(o):
    """Proofs per market-year and the time to the first one, by inspector and model."""
    r = o["runs"]
    n = o["years"].groupby(["inspector", "model"])["days"].sum() / 250
    one = r.sort_values("start").groupby(["inspector", "model", "book"]).first()
    one["years"] = np.where(one["proof"], one["days"] / 250, np.inf)
    g = one.groupby(["inspector", "model"])
    return pd.DataFrame({"market_years": n, "proofs": r.groupby(["inspector", "model"])["proof"].sum(), "markets": g.size(),
                         "caught": g["proof"].sum(), "median_first": g["years"].median(),
                         "evidence": o["years"].groupby(["inspector", "model"])["gain"].sum() / n}).reset_index()


def india(cfg):
    """The eight portfolios of the first study: forecasts, features and losses."""
    f = pd.read_parquet(root() / "results" / "forecasts.parquet").rename(columns={"scale": "gjr"})
    f = f[f["model"].isin([*markets.CLASSICAL, CANDIDATE])]
    desks = books.build(cfg, root())["desks"]
    ret = {b: desks[b].dropna() for b in desks}
    return (f[[*KEYS, "next_date", "model", "var99", "var975", "es975", "loss", "gjr"]],
            ai.panel(ret, {b: pd.Series(True, index=r.index) for b, r in ret.items()}), {b: -r for b, r in ret.items()})


def save(o, name):
    out = root() / "results" / "second"
    for k in ("runs", "years", "scores", "kinds"):
        o[k].to_parquet(out / f"{name}_{k}.parquet", index=False)
    summary(o).to_csv(out / f"{name}_summary.csv", index=False)
    share = o["room"].drop(columns=["var975", "es975", "loss"]).assign(month=o["room"]["next_date"].dt.to_period("M").astype(str))
    share.groupby(["book", "month"], as_index=False).last().to_parquet(out / f"{name}_room.parquet", index=False)
    o["days"].to_parquet(markets.folder() / f"{name}_days.parquet", index=False)
    o["room"].to_parquet(markets.folder() / f"{name}_room.parquet", index=False)


def main(cfg):
    ret = markets.returns()
    train = ai.panel(ret, {k: markets.eligible(r) for k, r in ret.items()})
    f = pd.read_parquet(markets.folder() / "forecasts.parquet")
    past = f[f["model"] == "HS"]
    world = study(f, train, {k: -r for k, r in ret.items()}, start="1990-01-01", vol_past=past,
                  refits=[d for d in ai.REFITS if d >= "1990"])
    save(world, "world")
    v = verdicts(world)
    v.to_csv(root() / "results" / "second" / "verdicts.csv", index=False)
    print(v.round(4).to_string())
    g, ask, losses = india(cfg)
    save(study(g, train, losses, ask=ask, start="2022-01-01", vol_past=past, refits=["2020-01-01", "2023-01-01", "2026-01-01"]), "india")
