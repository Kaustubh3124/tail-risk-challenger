"""Builds docs/index.html, the page of the second study: one file, with its data, code, networks and font inside.

Every number in the text comes from results/second. tests/test_page.py checks that the page's JavaScript finds the
same proofs, on the same days, as the Python code.
"""
from __future__ import annotations

import base64
import json

import numpy as np
import pandas as pd

from . import books, lab, race
from .pipeline import config, root

DAY0 = pd.Timestamp("1990-01-01")                    # dates travel as the number of days since then
MODELS = race.MEMBERS[:4] + ["Exchange"]             # the four conventional models, and the room
INSPECTORS = ["AI", "volatility", "published", "red zone"]
NAMES = {"HS": "Historical simulation", "EWMA": "RiskMetrics", "GARCH-t": "GARCH-t", "GJR-FHS": "GJR-FHS",
         "Exchange": "The room"}
STORIES = {                                          # button on the page, name of the market, what happened then
    ("S&P 500", "2007-03-01"): ("Before the crisis, 2007", "S&P 500",
                                "On 9 August 2007 BNP Paribas froze three funds, and the crisis was in the open."),
    ("S&P 500", "2008-06-02"): ("Lehman, 2008", "S&P 500", "Lehman Brothers failed on 15 September 2008."),
    ("Hang Seng", "1997-05-01"): ("Hong Kong, 1997", "Hang Seng",
                                  "The great Hong Kong crash came in October 1997."),
    ("Brent oil", "2014-08-01"): ("Oil slump, 2014", "Brent oil",
                                  "OPEC decided not to cut production on 27 November 2014."),
    ("United Kingdom currency", "2016-01-04"): ("Brexit, 2016", "British pound",
                                                "The result of the referendum came on the morning of 24 June 2016."),
    ("Switzerland currency", "2011-06-01"): ("Swiss franc, 2011", "Swiss franc",
                                             "On 6 September 2011 the Swiss central bank capped the franc, and it "
                                             "fell 8% in a day."),
    ("Nifty 50", "2020-01-01"): ("Covid, 2020", "Nifty 50", "India went into lockdown on 25 March 2020."),
    ("Nifty 50", "2023-10-03"): ("Election, 2024 (hard)", "Nifty 50", "The votes were counted on 4 June 2024."),
}


def second(name):
    p = root() / "results" / "second" / name
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def summary(sample="world"):
    return second(f"{sample}_summary.csv").set_index(["inspector", "model"])


def b64(x, kind="<f4"):
    return base64.b64encode(np.asarray(x, dtype=kind).tobytes()).decode()


def since(dates):
    return (pd.DatetimeIndex(dates) - DAY0).days


def day(text):
    return int(since([text])[0])


def stories():
    """The pieces of history that a visitor can bet through."""
    rows = {key: g for key, g in second("stories.parquet").groupby(["book", "start"])}
    out = []
    for key, (title, name, note) in STORIES.items():
        g = rows[key]
        k = int(g["ai"].notna().to_numpy().argmax())     # the days before k are only there to look at
        out.append({"title": title, "name": name, "note": note, "first": k, "days": b64(since(g["next_date"]), "<u2"),
                    "loss": b64(g["loss"]), "var99": b64(g["var99"]), "ai": b64(g["ai"].iloc[k:]),
                    "published": b64(g["published"].iloc[k:])})
    return out


def proofs():
    """Which market was proved wrong when, for every pair of model and inspector, and the years with data."""
    r, years = second("world_runs.parquet"), second("world_years.parquet")
    kind = lambda b: 0 if b.endswith("currency") else 2 if b in ("Gold", "Brent oil", "Natural gas") else 1
    order = sorted(r["book"].unique(), key=lambda b: (kind(b), b))
    seen = r.groupby("book").agg(a=("start", "min"), b=("end", "max"))
    spans = []
    for b in order:
        have = np.array(sorted(years.loc[(years["book"] == b) & (years["days"] > 0), "year"].unique()))
        parts = np.split(have, np.flatnonzero(np.diff(have) > 1) + 1)
        spans.append([[max(day(f"{p[0]}-01-01"), day(seen.a[b])), min(day(f"{p[-1]}-12-31"), day(seen.b[b]))]
                      for p in parts])
    runs, r = {}, r[r["proof"]].sort_values(["end", "book"])
    for i in INSPECTORS:
        for m in MODELS:
            g = r[(r["inspector"] == i) & (r["model"] == m)]
            runs[f"{i}|{m}"] = {"m": b64([order.index(b) for b in g["book"]], "u1"),
                                "a": b64(since(g["start"]), "<u2"), "b": b64(since(g["end"]), "<u2")}
    ends = np.bincount([kind(b) for b in order]).cumsum()
    return {"books": [b.replace(" currency", "").replace("United Kingdom", "Britain") for b in order],
            "groups": [[n, int(c)] for n, c in zip(("Currencies", "Shares", "Gold, oil and gas"), ends)],
            "spans": spans, "runs": runs}


def rates():
    s = summary()
    return {f"{i}|{m}": {"proofs": int(s.proofs[i, m]), "years": s.market_years[i, m] / s.proofs[i, m]}
            for i in INSPECTORS for m in MODELS}


def lab_results(world="storms"):
    """Evidence per year and median years to a proof in the simulated markets. None: more than ten years."""
    t = second("lab.csv").set_index(["Unnamed: 0", "Unnamed: 1"]).loc[world]
    years = lambda v: round(float(v), 3) if v < lab.YEARS else None
    who = ("ideal", "AI", "published", "counter", "red zone")
    return {s: {k: float(t.loc[s, k]) for k in ("limit", "ai", "often", "when")}
            | {"median": {w: years(t.loc[s, f"{w} median"]) for w in who}} for s in lab.SUSPECTS if s != "right"}


def room():
    """250 days of the S&P 500 from March 2007: what each member of the room said and what happened."""
    d = second("room_days.parquet")
    every = pd.MultiIndex.from_product([d["next_date"].unique(), race.MEMBERS])
    q = d.set_index(["next_date", "model"])[["var975", "var99", "es975"]].reindex(every)
    return {"q": b64(q.to_numpy().ravel()), "loss": b64(d.loc[d["model"] == "HS", "loss"])}


def networks():
    """The three networks that judge India, with seven significant digits."""
    def short(v):
        if isinstance(v, dict):
            return {k: short(x) for k, x in v.items()}
        return [short(x) for x in v] if isinstance(v, list) else float(f"{v:.7g}")
    return short(json.loads((root() / "results" / "second" / "networks.json").read_text()))


def india():
    """Returns of the eight portfolios, and how the models of the study did on them."""
    desks = books.build(config(), root())["desks"]
    runs = second("india_runs.parquet")
    n = runs[runs["inspector"] == "AI"].groupby(["book", "model"])["proof"].sum()
    s = second("india_scores.parquet").groupby(["book", "model"])[["var99", "days"]].sum()
    board = {b: {m: [int(n[b, m]), float(s.var99[b, m] / s.days[b, m])] for m in ("HS", "EWMA", "Exchange")}
             for b in desks}
    home = {"days": b64(since(desks.index), "<u2"), "first": int(desks.index.searchsorted(runs["start"].min())),
            "returns": {b: b64(desks[b].dropna()) for b in desks}}
    return home, board


def right_model():
    """What the page needs to simulate a market whose model is right: the storms of lab.py."""
    w = lab.Storms()
    v = w.limits(np.ones(1))[0]
    return {"om": w.om, "down": w.down, "keep": w.keep, "nu": w.shock.nu, "var99": v[0], "var975": v[1], "es975": v[2]}


def data():
    home, board = india()
    return {"stories": stories(), "proofs": proofs(), "rate": rates(), "lab": lab_results(), "room": room(),
            "nets": networks(), "books": home, "india": board, "right": right_model()}


def table():
    s, who = summary(), INSPECTORS[:3] + ["counter", "red zone"]
    row = lambda m: "".join(f"<td>{s.market_years[i, m] / s.proofs[i, m]:.1f}</td>" for i in who)
    return "".join(f"<tr><th scope=row>{NAMES[m]}</th>{row(m)}</tr>" for m in MODELS)


def claims():
    v = second("verdicts.csv")
    if not v["supported"].all():
        raise ValueError("a prediction failed: rewrite the text of this table")
    say = [("The AI finds more evidence than the best published rule.", "nats more per market-year", 2),
           ("The network beats a volatility expert without machine learning.", "nats more per market-year", 2),
           ("The room is harder to prove wrong than the best conventional model.", "nats less per market-year", 2),
           ("The room’s limits are also more accurate.", "lower error (Fissler-Ziegel score)", 3)]
    rows = [(a, f"Yes. {r.estimate:.{d}f} {b}", f"{r.low:.{d}f} to {r.high:.{d}f}")
            for (a, b, d), r in zip(say, v.itertuples())]
    rows.append(("In India the AI proves historical simulation wrong on at least 4 of 8 portfolios.",
                 f"Yes. On {int(summary('india').caught['AI', 'HS'])} of 8", "–"))
    return "".join(f"<tr><th scope=row>{a}</th><td>{b}</td><td>{c}</td></tr>" for a, b, c in rows)


def facts():
    """Every number written in the page's text."""
    s, scores, simple = summary(), second("india_scores.parquet"), lab_results()["low"]
    k = second("world_kinds.parquet").groupby("model")[["days", "all", "expected"]].sum().loc["GJR-FHS"]
    t = second("lab.csv").set_index(["Unnamed: 0", "Unnamed: 1"]).loc["storms"]
    ratio = second("design_verdicts.csv").estimate / second("verdicts.csv").estimate
    without = second("afterwards.csv").set_index("model").loc["Room without AI"]
    lucky = s.markets["AI", "HS"] * .05 / .95            # proofs of a right model that restarts after each one
    days = scores[scores["model"] == "HS"].groupby("book")["days"].sum().iloc[0]
    return {"market_years": f"{s.market_years['AI', 'HS']:,.0f}", "right_proofs": f"{np.ceil(lucky):.0f}",
            "room_proofs": f"{s.proofs['AI', 'Exchange']:.0f}", "gjr_proofs": f"{s.proofs['AI', 'GJR-FHS']:.0f}",
            "hs_proofs": f"{s.proofs['AI', 'HS']:.0f}", "four_proofs": f"{without['AI']:.0f}", "days": f"{days:,}",
            "false_ai": f"{t['AI caught']['right']:.1%}", "false_kupiec": f"{t['kupiec caught']['right']:.1%}",
            "lab_markets": f"{t.markets['hs']:.0f}", "low_ai": f"{simple['ai']:.1f}",
            "low_count": f"{simple['often']:.1f}", "expected": f"{250 * k.expected / k.days:.1f}",
            "got": f"{250 * k['all'] / k.days:.1f}", "shrink": f"{ratio.min():.1f} to {ratio.max():.1f}"}


def build():
    web = root() / "web"
    read = lambda name: (web / name).read_text(encoding="utf-8")
    fill = {"css": read("style.css"), "inspector": read("inspector.js") + read("models.js"), "page": read("page.js"),
            "table": table(), "claims": claims(), "data": json.dumps(data(), separators=(",", ":"))} | facts()
    html = read("index.html")
    for k, v in fill.items():
        html = html.replace("{{" + k + "}}", v)
    return html.replace("{{font}}", base64.b64encode((web / "archivo.woff2").read_bytes()).decode())
