"""The second study: how fast do different inspectors catch a wrong risk model?

`tailrisk race` attacks every model on every market with every inspector and saves summaries to results/second/.
The design of the study was fixed in docs/protocol_2.md before this was run on the test years.
"""
from __future__ import annotations

import json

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
    b, tail, nets = ai.walk_forward(train, ask, refits, jobs)
    own = b.join(ai.limits(b, tail)).merge(f.loc[f["model"] == "HS", [*KEYS, "next_date", "loss", "gjr"]], on=KEYS)
    f = pd.concat([f.merge(b, on=KEYS), own.assign(model="AI")], ignore_index=True)
    return f[f.groupby(KEYS)["model"].transform("size") == f["model"].nunique()], tail, nets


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
    e, hit, ai_grew, vol_grew = (d[c].to_numpy() for c in ("depth", "hit", "ai", "vol"))
    day, year = d["next_date"].to_numpy(), d["next_date"].dt.year.to_numpy()
    new = bets.repriced(np.r_[past, d["loss"].to_numpy()[:-1]], d["var975"].to_numpy(), d["es975"].to_numpy(), e)
    played = {"AI": bets.play(bets.careful, ai_grew, e, new), "AI alone": bets.play(bets.believer, ai_grew),
              "volatility": bets.play(bets.careful, vol_grew, e, new), "published": bets.play(bets.published, e, new),
              "counter": bets.play(bets.record_only, hit / .01), "red zone": (None, bets.red_zone(hit))}
    if d["model"].iloc[0] == "AI":                           # the AI cannot bet against itself
        played = {k: v for k, v in played.items() if not k.startswith("AI")}
    runs, years = [], []
    for who, (money, proof) in played.items():
        end = np.flatnonzero(proof)
        start = np.r_[0, end + 1]
        stop = np.r_[end, len(d) - 1]
        runs += [(who, day[a], day[b], b - a + 1, i < len(end)) for i, (a, b) in enumerate(zip(start, stop)) if a <= b]
        before = 0 if money is None else np.where(np.r_[True, proof[:-1]], 0, np.r_[0, money[:-1]])
        gain = np.zeros(len(d)) if money is None else money - before
        years.append(pd.DataFrame({"year": year, "gain": gain, "proofs": proof}).groupby("year").agg(
            days=("gain", "size"), gain=("gain", "sum"), proofs=("proofs", "sum")).assign(inspector=who))
    where = {"model": d["model"].iloc[0], "book": d["book"].iloc[0]}
    return (pd.DataFrame(runs, columns=["inspector", "start", "end", "days", "proof"]).assign(**where),
            pd.concat(years).reset_index().assign(**where))


def attack_all(f, losses, jobs=4):
    """losses: every market's full history of losses, indexed by day."""
    before = lambda b, day: losses[b][losses[b].index < day].to_numpy()[-500:]
    todo = [(g, before(b, g["next_date"].min())) for (_, b), g in f.groupby(["model", "book"])]
    out = Parallel(n_jobs=jobs)(delayed(attack)(*t) for t in todo)
    return tuple(pd.concat(t, ignore_index=True) for t in zip(*out))


def kinds(f):
    """Where the evidence comes from: only how often the limit broke (the best fixed stake in hindsight), knowing
    when to bet on a break, and knowing when and how deep. Nats per market and year of 250 days."""
    out = []
    for (m, b), g in f[f["model"] != "AI"].groupby(["model", "book"]):
        rate, all_in = g["hit"].mean(), np.maximum(g["ai"], 1e-300)
        often = len(g) * bets.kl(rate) if rate > .01 else 0.
        when, both = np.log(g["ai_when"]).sum(), np.log(all_in).sum()
        out.append((m, b, len(g), rate, often, when, both, g["ai_expected"].sum()))
    return pd.DataFrame(out, columns=["model", "book", "days", "rate", "often", "when", "all", "expected"])


def scores(f):
    """Accuracy of each model's limits by market and year."""
    r = -f["loss"]
    x = f[["model", "book", "var99"]].assign(
        year=f["next_date"].dt.year, days=1, b99=f["loss"] > f["var99"], b975=f["loss"] > f["var975"],
        fz=bt.fz_loss(r, f["var975"], f["es975"], .025), pin=bt.pinball(r, f["var99"], .01))
    return x.groupby(["model", "book", "year"], as_index=False).sum()


def study(f, train, losses, ask=None, start=None, refits=ai.REFITS, vol_past=None, jobs=4):
    """Everything for one set of markets. Returns a dictionary of tables."""
    f, tail, nets = beliefs(f, train, ask, refits, jobs)
    f = f[f["next_date"] >= pd.Timestamp(start)] if start else f
    room = exchange.trade(f, MEMBERS)
    limits = ["var975", "var99", "es975"]
    rest = f[f["model"] == "HS"].drop(columns=["model", *limits])
    own = room[["next_date", "book", *limits]].merge(rest, on=["next_date", "book"])
    f = pd.concat([f, own.assign(model="Exchange")])
    past = vol_past if vol_past is not None else f[f["model"] == "HS"]
    vol_tail = pooled_tail(past, tail)
    f = bet(f, tail, vol_tail)
    runs, years = attack_all(f, losses, jobs)
    mean = f[f["model"].isin(MEMBERS)].groupby(["next_date", "book"], as_index=False)[[*limits, "loss"]].mean()
    return {"days": f, "nets": nets, "room": room, "runs": runs, "years": years, "kinds": kinds(f),
            "scores": scores(pd.concat([f, mean.assign(model="Average")])), "tail": tail, "vol_tail": vol_tail}


def afterwards(o, losses, jobs=4):
    """Two checks added after the test (see the end of docs/protocol_2.md). Is the room hard to prove wrong only because
    its limits are a little higher than those of GJR-FHS? And how good is a room without the AI?"""
    f, limits = o["days"], ["var975", "var99", "es975"]
    best, room, rest = (f[f["model"] == m] for m in ("GJR-FHS", "Exchange", "HS"))
    raised = best[limits] * room["var99"].mean() / best["var99"].mean()
    four = exchange.trade(f, MEMBERS[:4])[["next_date", "book", *limits]]
    four = four.merge(rest.drop(columns=["model", *limits]), on=["next_date", "book"])
    g = pd.concat([best.assign(model="GJR-FHS raised", **raised), four.assign(model="Room without AI")])
    g = bet(g, o["tail"], o["vol_tail"])
    runs = pd.concat([o["runs"], attack_all(g, losses, jobs)[0]])
    rows = ["GJR-FHS", "GJR-FHS raised", "Room without AI", "Exchange"]
    proofs = runs.groupby(["model", "inspector"])["proof"].sum().unstack().loc[rows, INSPECTORS].astype(int)
    s = pd.concat([o["scores"], scores(g)]).groupby("model")[["days", "var99", "b99", "fz"]].sum()
    return proofs.join(s[["var99", "b99", "fz"]].div(s["days"], axis=0))


def redraw(diff, days, draws=10000, seed=0):
    """Mean of diff per day, with whole calendar years drawn again and again. Markets fall together, so a year of 35
    markets counts as one observation, not 35. Returns the estimate, a 90% interval and a one-sided p for > 0."""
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
    who = lambda i, m=conventional: _by_year(y, "gain", inspector=i, model=m)
    add("H1 AI inspector gathers more evidence than the published rule", who("AI"), who("published"), "gain", 250)
    add("H2 the network beats a volatility specialist without ML", who("AI"), who("volatility"), "gain", 250)
    best, room = who("AI", "GJR-FHS"), who("AI", "Exchange")
    add("H3 the room leaks less than the best conventional model", best, room, "gain", 250)
    fz = lambda m: _by_year(s, "fz", model=m)
    add("H4 the room is more accurate than the best conventional model", fz("GJR-FHS"), fz("Exchange"), "fz", 1)
    t = pd.DataFrame(rows, columns=["hypothesis", "estimate", "low", "high", "p"])
    order = t["p"].argsort().to_numpy()                      # Holm's correction for asking four questions
    t.loc[order, "p_holm"] = np.minimum(np.maximum.accumulate(t["p"].to_numpy()[order] * np.arange(len(t), 0, -1)), 1)
    return t.assign(supported=t["p_holm"] < .05)


def summary(o):
    """Proofs per market-year and the time to the first one, by inspector and model."""
    r = o["runs"]
    n = o["years"].groupby(["inspector", "model"])["days"].sum() / 250
    one = r.sort_values("start").groupby(["inspector", "model", "book"]).first()
    one["years"] = np.where(one["proof"], one["days"] / 250, np.inf)
    g = one.groupby(["inspector", "model"])
    return pd.DataFrame({"market_years": n, "proofs": r.groupby(["inspector", "model"])["proof"].sum(),
                         "markets": g.size(), "caught": g["proof"].sum(), "median_first": g["years"].median(),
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
    share = o["room"].drop(columns=["var975", "es975", "loss"])
    share["month"] = share["next_date"].dt.to_period("M").astype(str)
    share.groupby(["book", "month"], as_index=False).last().to_parquet(out / f"{name}_room.parquet", index=False)
    o["days"].to_parquet(markets.folder() / f"{name}_days.parquet", index=False)
    o["room"].to_parquet(markets.folder() / f"{name}_room.parquet", index=False)


# Stretches of history shown on the page. They were picked because something happens in them, not at random.
STORIES = [("S&P 500", "2007-03-01"), ("S&P 500", "2008-06-02"), ("Hang Seng", "1997-05-01"),
           ("Brent oil", "2014-08-01"), ("United Kingdom currency", "2016-01-04"),
           ("Switzerland currency", "2011-06-01"), ("Nifty 50", "2020-01-01"), ("Nifty 50", "2023-10-03")]


def story(d, losses, start, days=260, before=60):
    """Historical simulation on one market from a given day on: limits, losses and the inspectors' money (logs)."""
    d = d[d["model"] == "HS"].sort_values("next_date").reset_index(drop=True)
    k = int(d["next_date"].searchsorted(pd.Timestamp(start)))
    g, past = d.iloc[k:k + days], losses[losses.index < d["next_date"].iloc[k]].to_numpy()[-500:]
    e = g["depth"].to_numpy()
    new = bets.repriced(np.r_[past, g["loss"].to_numpy()[:-1]], g["var975"].to_numpy(), g["es975"].to_numpy(), e)
    x = d.iloc[max(0, k - before):k + days][["next_date", "loss", "var99", "var975", "es975"]].copy()
    x.loc[g.index, "ai"] = bets.careful(g["ai"].to_numpy(), e, new)
    x.loc[g.index, "published"] = bets.published(e, new)
    return x


def design(f, train, losses):
    """The same study on the years that were used to build it, 1975 to 1989. It shows how much of an effect was luck."""
    before = lambda t: t[t["next_date"] < "1990"]
    return study(before(f), before(train), losses, start="1975-01-01", vol_past=before(f[f["model"] == "HS"]),
                 refits=[d for d in ai.REFITS if d < "1990"])


def main(cfg):
    ret = markets.returns()
    train = ai.panel(ret, {k: markets.eligible(r) for k, r in ret.items()})
    f = pd.read_parquet(markets.folder() / "forecasts.parquet")
    past, moves = f[f["model"] == "HS"], {k: -r for k, r in ret.items()}
    built = design(f, train, moves)
    summary(built).to_csv(root() / "results" / "second" / "design_summary.csv", index=False)
    verdicts(built).to_csv(root() / "results" / "second" / "design_verdicts.csv", index=False)
    world = study(f, train, moves, start="1990-01-01", vol_past=past, refits=[d for d in ai.REFITS if d >= "1990"])
    save(world, "world")
    v = verdicts(world)
    v.to_csv(root() / "results" / "second" / "verdicts.csv", index=False)
    print(v.round(4).to_string())
    afterwards(world, moves).to_csv(root() / "results" / "second" / "afterwards.csv")
    g, ask, own = india(cfg)
    refits = ["2020-01-01", "2023-01-01", "2026-01-01"]
    home = study(g, train, own, ask=ask, start="2022-01-01", vol_past=past, refits=refits)
    save(home, "india")

    out = root() / "results" / "second"
    (out / "networks.json").write_text(json.dumps({f"{d:%Y-%m-%d}": n for d, n in home["nets"].items()}))
    early = study(g, train, own, ask=ask, start="2020-01-01", vol_past=past, refits=refits)["days"]
    every = pd.concat([world["days"], early])
    losses = moves | own
    told = [story(every[every["book"] == b], losses[b], s).assign(book=b, start=s) for b, s in STORIES]
    pd.concat(told).to_parquet(out / "stories.parquet", index=False)
    d = world["days"]
    d = d[(d["book"] == "S&P 500") & (d["next_date"] >= "2007-03-01") & d["model"].isin(MEMBERS)]
    d = d[["next_date", "model", "var975", "var99", "es975", "loss"]].sort_values(["next_date", "model"])
    d.head(250 * len(MEMBERS)).to_parquet(out / "room_days.parquet", index=False)
