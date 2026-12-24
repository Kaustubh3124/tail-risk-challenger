"""Numbers, tables and figures of docs/paper/paper.tex. All come from results/second, none is typed by hand."""
from __future__ import annotations

import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from . import bets, lab, race, web  # noqa: E402
from .pipeline import root  # noqa: E402

YEAR, ALPHA = 250, .05
NAMES = {"HS": "Historical simulation", "EWMA": "RiskMetrics", "GARCH-t": "GARCH-t", "GJR-FHS": "GJR-FHS",
         "AI": "The AI's own limits", "Exchange": "The room"}
SUSPECTS = {"right": "right model", "hs": "historical simulation", "ewma": "RiskMetrics",
            "low": "limits 15\\% too low", "thin": "tail too thin"}
CLAIMS = ["The AI inspector finds more evidence than the published rule", "\\dots{} than the volatility inspector",
          "It finds less evidence against the room than against GJR-FHS",
          "The room's Fissler--Ziegel loss is lower than that of GJR-FHS"]
INK, SOFT, RULE, LOSS, HIT, ML = "#06222e", "#5b7a88", "#cfe0e7", "#3d88a9", "#ff2e7e", "#2f6bff"
STYLE = {"font.family": "serif", "font.serif": ["cmr10"], "axes.formatter.use_mathtext": True, "font.size": 10,
         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SOFT, "axes.labelcolor": INK,
         "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.titlesize": 10,
         "axes.titlelocation": "left"}


def years_needed(q):
    """Least average time to a proof, for any test that only sees breaks, when they come at random on a share q of
    days instead of 1%."""
    return bets.PROOF / bets.kl(q) / YEAR


def best_chance(q, days=YEAR, alpha=ALPHA):
    """Highest chance of catching such a limit within a fixed number of days: the test of Neyman and Pearson, which
    accuses above some number of breaks, and tosses a coin exactly there to reach the level."""
    c = stats.binom.isf(alpha, days, .01)
    toss = (alpha - stats.binom.sf(c, days, .01)) / stats.binom.pmf(c, days, .01)
    return stats.binom.sf(c, days, q) + toss * stats.binom.pmf(c, days, q)


def red_zone(q, days=YEAR):
    return stats.binom.sf(9, days, q)


def laboratory():
    return web.second("lab.csv").set_index(["Unnamed: 0", "Unnamed: 1"])


def per_day(sample="world"):
    """Break rate, 99% limit and Fissler-Ziegel loss of every model, averaged over all days of all markets."""
    g = web.second(f"{sample}_scores.parquet").groupby("model")[["days", "b99", "var99", "fz"]].sum()
    return g[["b99", "var99", "fz"]].div(g["days"], axis=0)


def pct(v, d=0):
    return f"{100 * v:.{d}f}\\%"


def limit_numbers():
    return {"CountTwo": f"{years_needed(.02):.1f}", "CountOneHalf": f"{years_needed(.015):.0f}",
            "BestTwo": pct(best_chance(.02)), "RedTwo": pct(red_zone(.02)), "RedRight": pct(red_zone(.01), 2),
            "RedMiss": f"{100 * (1 - red_zone(.02)):.0f}"}


def lab_numbers():
    t = laboratory()
    both = lambda f: " and ".join(f(t.loc[world]) for world in lab.WORLDS)
    storm = lambda column, suspect: f"{t[column]['storms', suspect]:.1f}"
    return {"LabFalse": both(lambda x: pct(x["AI caught"]["right"], 1)),
            "LabKupiecFalse": both(lambda x: pct(x["kupiec caught"]["right"], 1)),
            "LabHs": both(lambda x: pct(x.ai["hs"] / x.limit["hs"])),
            "LabEwma": both(lambda x: pct(x.ai["ewma"] / x.limit["ewma"])),
            "LabOften": storm("often", "hs"), "LabWhen": storm("when", "hs"), "LabLimit": storm("limit", "hs"),
            "LabFirstAi": storm("AI median", "hs"), "LabFirstIdeal": storm("ideal median", "hs"),
            "LabFirstRed": storm("red zone median", "hs"), "LabLowAi": storm("AI median", "low"),
            "LabLowKupiec": storm("kupiec median", "low")}


def world_numbers():
    s, runs = web.summary(), web.second("world_runs.parquet")
    kinds = web.second("world_kinds.parquet").groupby("model")[["days", "often", "when", "all", "expected"]].sum()
    kinds = kinds.div(kinds["days"], axis=0) * YEAR                  # nats a year
    ratio = web.second("design_verdicts.csv").estimate / web.second("verdicts.csv").estimate
    every = lambda who, m, d=1: f"{s.market_years[who, m] / s.proofs[who, m]:.{d}f}"
    first = lambda who: f"{s.median_first[who, 'HS']:.1f}"
    crash = runs[(runs["inspector"] == "AI") & (runs["model"] == "HS") & runs["proof"]
                 & runs["end"].between("2008-09-01", "2008-12-31")]
    return {"Markets": s.markets["AI", "HS"], "MarketYears": f"{s.market_years['AI', 'HS']:,.0f}",
            "Calendar": web.second("world_scores.parquet")["year"].nunique(),
            "RightProofs": f"{s.markets['AI', 'HS'] * ALPHA / (1 - ALPHA):.1f}", "Shrink": f"{ratio.min():.1f} to "
            f"{ratio.max():.1f}", "HsAi": every("AI", "HS"), "HsRed": every("red zone", "HS"),
            "GjrAi": every("AI", "GJR-FHS"), "RoomAi": every("AI", "Exchange", 0), "FirstAi": first("AI"),
            "FirstPublished": first("published"), "FirstRed": first("red zone"), "Crash": len(crash),
            "CrashMarkets": crash["book"].nunique(), "Often": f"{kinds['often']['HS']:.1f}",
            "When": f"{kinds['when']['HS']:.1f}", "Deep": f"{kinds['all']['HS']:.1f}",
            "GjrGot": f"{kinds['all']['GJR-FHS']:.1f}", "GjrExpected": f"{kinds['expected']['GJR-FHS']:.1f}",
            "HsAiProofs": int(s.proofs["AI", "HS"]), "HsVolProofs": int(s.proofs["volatility", "HS"]),
            "GarchAiProofs": int(s.proofs["AI", "GARCH-t"]), "GarchVolProofs": int(s.proofs["volatility", "GARCH-t"])}


def room_numbers():
    day, s, after = per_day(), web.summary(), web.second("afterwards.csv").set_index("model")
    raised, four = after.loc["GJR-FHS raised"], after.loc["Room without AI"]
    share = web.second("world_room.parquet").groupby("book")[[f"share_{m}" for m in race.MEMBERS]].mean()
    return {"RoomRate": pct(day.b99["Exchange"], 2), "RoomLimit": pct(day.var99["Exchange"], 2),
            "HsLimit": pct(day.var99["HS"], 2), "GjrLimit": pct(day.var99["GJR-FHS"], 2),
            "RaisedProofs": int(raised["AI"]), "RaisedVolProofs": int(raised["volatility"]),
            "FourProofs": int(four["AI"]), "FourVolProofs": int(four["volatility"]),
            "RaisedLoss": f"${raised.fz:.3f}$", "FourLoss": f"${four.fz:.3f}$",
            "RoomLoss": f"${day.fz['Exchange']:.3f}$", "AiLoss": f"${day.fz['AI']:.3f}$",
            "GjrLoss": f"${day.fz['GJR-FHS']:.3f}$",
            "RoomProofs": int(s.proofs["AI", "Exchange"]), "GjrProofs": int(s.proofs["AI", "GJR-FHS"]),
            "RoomVolProofs": int(s.proofs["volatility", "Exchange"]), "OwnVolProofs": int(s.proofs["volatility", "AI"]),
            "GjrVolProofs": int(s.proofs["volatility", "GJR-FHS"]), "AiShare": pct(share["share_AI"].mean()),
            "NotRichest": int((share.idxmax(axis=1) != "share_AI").sum()),
            "YenEwma": pct(share["share_EWMA"]["Japan currency"]), "YenAi": pct(share["share_AI"]["Japan currency"])}


def india_numbers():
    s, day = web.summary("india"), per_day("india")
    return {"IndiaYears": f"{s.market_years['AI', 'HS']:.0f}", "IndiaMedian": f"{s.median_first['AI', 'HS']:.1f}",
            "IndiaCaught": int(s.caught["AI", "HS"]), "IndiaHs": int(s.proofs["AI", "HS"]),
            "IndiaRed": int(s.proofs["red zone", "HS"]), "IndiaGbm": int(s.proofs["AI", "GBM+CP"]),
            "IndiaRoom": int(s.proofs["AI", "Exchange"]), "IndiaRoomLimit": pct(day.var99["Exchange"], 2),
            "IndiaHsLimit": pct(day.var99["HS"], 2)}


def tables():
    """The rows of the paper's three tables."""
    t, s, day, v = laboratory(), web.summary(), per_day(), web.second("verdicts.csv")
    simulated = []
    for world in lab.WORLDS:
        for k, name in SUSPECTS.items():
            r = t.loc[(world, k)]
            cells = [world if k == "right" else "", name, pct(r["break rate"], 1),
                     *(f"${r[c]:.2f}$" for c in ("often", "when", "limit", "ai")),
                     *(pct(r[f"{who} caught"]) for who in ("AI", "published", "red zone", "kupiec"))]
            simulated.append(" & ".join(cells) + "\\\\")
        simulated.append("\\midrule" if world == "storms" else "")
    count = lambda who, m: str(int(s.proofs[who, m])) if (who, m) in s.index else "--"
    real = [" & ".join([name, *(count(who, m) for who in race.INSPECTORS), pct(day.b99[m], 2), pct(day.var99[m], 2),
                        f"${day.fz[m]:.3f}$"]) + "\\\\" for m, name in NAMES.items()]
    p = lambda x: "$<0.001$" if x < .001 else f"{x:.3f}"
    tests = [f"H{i + 1} & {name} & {r.estimate:.{d}f} & {r.low:.{d}f} to {r.high:.{d}f} & {p(r.p_holm)}\\\\"
             for i, (name, r, d) in enumerate(zip(CLAIMS, v.itertuples(), (2, 2, 2, 3)))]
    return {"LabRows": "\n".join(simulated), "WorldRows": "\n".join(real), "TestRows": "\n".join(tests)}


def commands():
    """numbers.tex: one LaTeX command for every number in the text."""
    every = limit_numbers() | lab_numbers() | world_numbers() | room_numbers() | india_numbers() | tables()
    return "% Written by `tailrisk paper` from results/second. Do not edit.\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in every.items())


def speed_limit(ax, bx):
    q = np.linspace(.0101, .05, 400)
    ax.fill_between(q, 0, years_needed(q), color=INK, lw=0)
    ax.axhline(1, color=HIT, lw=1.3, ls=(0, (4, 3)))
    ax.text(.0495, 1.3, "Basel's window: one year", ha="right")
    ax.text(.0129, 6, "no test is this fast", color="white", rotation=90, ha="center", va="center")
    ax.set(ylim=(0, 12), title="Years to a proof, on average")
    bx.plot(q, best_chance(q), color=INK, lw=2)
    bx.plot(q, red_zone(q), color=HIT, lw=2)
    bx.text(.0112, .8, "best possible test\nat the 5% level")
    bx.text(.0494, .24, "Basel's red zone", ha="right")
    bx.set(ylim=(0, 1.02), title="Chance of being caught within one year")
    bx.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    for a in (ax, bx):
        a.set(xlim=(.01, .05), xticks=[.01, .02, .03, .04, .05], xlabel="true chance that the 99% limit breaks")
        a.xaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")


def survival(runs):
    """Kaplan-Meier: share of models without a proof so long after the inspector started, or started again."""
    t = np.sort(runs["days"].unique())
    left = np.array([(runs["days"] >= d).sum() for d in t])
    hit = np.array([((runs["days"] == d) & runs["proof"]).sum() for d in t])
    return np.r_[0, t / YEAR], np.r_[1, np.cumprod(1 - hit / left)]


def waiting(ax, bx):
    r = web.second("world_runs.parquet")
    lines = [(ax, "AI", "Exchange", INK, 2, (6.2, .88), "the room"),
             (ax, "AI", "GJR-FHS", LOSS, 2, (6.4, .5), "GJR-FHS"),
             (ax, "AI", "HS", HIT, 2, (4.4, .12), "historical simulation"),
             (bx, "red zone", "HS", INK, 2, (6, .74), "red zone"),
             (bx, "published", "HS", LOSS, 2, (2.3, .34), "published rule"),
             (bx, "volatility", "HS", SOFT, 1.2, (5, .1), "without AI"), (bx, "AI", "HS", ML, 2, (.25, .07), "AI")]
    for a, who, m, color, lw, at, name in lines:
        a.step(*survival(r[(r["inspector"] == who) & (r["model"] == m)]), where="post", color=color, lw=lw)
        a.text(*at, name)
    ax.set_title("The AI inspector against three models")
    bx.set_title("Four inspectors against historical simulation")
    for a in (ax, bx):
        a.set(xlim=(0, 15), ylim=(0, 1.02), xticks=[0, 5, 10, 15], xlabel="years since the inspector started")
        a.yaxis.set_major_formatter(lambda v, _: f"{100 * v:.0f}%")
    ax.set_ylabel("not yet proved wrong")


def barcodes(ax, bx):
    p, when = web.proofs(), lambda d: web.DAY0 + pd.to_timedelta(d, "D")
    read = lambda text, kind: np.frombuffer(web.base64.b64decode(text), kind)
    for a, m in ((ax, "HS"), (bx, "Exchange")):
        for k, spans in enumerate(p["spans"]):
            for x, y in spans:
                a.plot([when(x), when(y)], [k, k], color=RULE, lw=.8, zorder=1)
        k, end = read(p["runs"][f"AI|{m}"]["m"], "u1").astype(float), read(p["runs"][f"AI|{m}"]["b"], "<u2")
        a.vlines(when(end), k - .4, k + .4, color=HIT, lw=1.1, zorder=2)
        for day, name in (("2008-10-15", "2008"), ("2020-03-15", "Covid")):
            a.text(pd.Timestamp(day), -1.1, name, ha="center", color=SOFT, fontsize=9)
        a.set(ylim=(len(p["books"]) - .3, -.7), yticks=[])
        a.set_title(f"{NAMES[m]}: {len(k)} proofs", pad=14)
        a.xaxis.set_major_locator(mdates.YearLocator(10))
        a.spines["left"].set_visible(False)


def figures(out):
    with plt.rc_context(STYLE):
        for name, draw, size in (("limit", speed_limit, (7, 2.6)), ("waiting", waiting, (7, 2.7)),
                                 ("barcodes", barcodes, (7, 3.3))):
            fig, ax = plt.subplots(1, 2, figsize=size)
            draw(*ax)
            fig.tight_layout(w_pad=2)
            fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=.03, metadata={"CreationDate": None})
            if name == "barcodes":                           # the README shows this one too
                fig.savefig(root() / "docs" / "img" / "proofs.png", bbox_inches="tight", pad_inches=.15, dpi=200)
            plt.close(fig)


def build():
    """Write numbers.tex and the figures, then run LaTeX if it is installed."""
    out = root() / "docs" / "paper"
    (out / "numbers.tex").write_text(commands())
    figures(out)
    if not shutil.which("pdflatex"):
        print("pdflatex is not installed: numbers and figures are written, paper.pdf is not")
        return
    for _ in range(2):                                       # the second run fills in the references
        run = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "paper.tex"], cwd=out,
                             capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(run.stdout[-2500:])
    print(*[line for line in run.stdout.splitlines() if "Warning" in line or "Overfull" in line], sep="\n")
    for junk in ("aux", "log", "out"):
        (out / f"paper.{junk}").unlink(missing_ok=True)
