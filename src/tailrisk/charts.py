"""Figures for the README, the validation report and the dashboard."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import evaluate  # noqa: E402

INK, CHAMP, CAND, HIT, SOFT = "#2b2f36", "#5b6b7f", "#0f7b6c", "#c2452d", "#d9dde3"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9aa3ae",
                     "axes.grid": True, "grid.color": "#eceff2", "axes.axisbelow": True, "legend.frameon": False,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold"})
LABEL = {"mkt_ret_5d": "Market return, last 5 days", "mkt_vol_trend": "Market volatility vs its 6-month level",
         "last_z": "Book's own move today", "avg_corr": "Average stock correlation", "mkt_vol": "Market volatility level",
         "dispersion": "Spread of stock returns", "breadth": "Share of stocks in an uptrend",
         "vol_5_21": "Book volatility, 5 vs 21 days", "gjr_ewma": "Champion vs EWMA volatility",
         "worst_z_20d": "Worst day in last 20"}


def _done(fig, path):
    fig.tight_layout()
    if path is None:
        return fig
    fig.savefig(path, dpi=170)
    plt.close(fig)


def cumulative_edge(hold, path=None):
    """Running total of the loss difference. A steady slope is skill; a few steps are luck."""
    d = evaluate.daily(hold)
    fig, ax = plt.subplots(figsize=(8.6, 3.7))
    for a, b, c, lab in [("GBM+CP", "GJR-FHS+CP", CAND, "against the corrected champion (the test I set)"),
                         ("GBM+CP", "GJR-FHS", CHAMP, "against the plain champion (what a bank would run)")]:
        s = (d[b] - d[a]).cumsum()
        ax.plot(s.index, s, color=c, lw=1.8, label=lab)
    ax.axvspan(pd.Timestamp("2024-01-01"), d.index[-1], color="#f5f6f8", zorder=0)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * 1.28)
    ax.text(pd.Timestamp("2024-02-01"), 5, "2024 onwards: no further gain", color=INK, fontsize=9)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_ylabel("Cumulative advantage of GBM+CP\n(FZ loss, up is better)")
    ax.legend(loc="upper left", fontsize=9)
    return _done(fig, path)


def var_path(rows, book, start, end, path=None, models=(("GJR-FHS", CHAMP), ("GBM+CP", CAND)), title=None):
    x = rows[(rows.book == book) & (rows.next_date >= start) & (rows.next_date <= end)]
    fig, ax = plt.subplots(figsize=(8.6, 3.5))
    r = x[x.model == models[0][0]].set_index("next_date").next_ret * 100
    ax.bar(r.index, r, color=SOFT, width=1.0)
    for m, c in models:
        g = x[x.model == m].set_index("next_date")
        ax.plot(g.index, -g.var99 * 100, color=c, lw=1.5, label=f"{m}: {int(g.b99.sum())} breaches in {len(g)} days")
        hit = g[g.b99]
        ax.scatter(hit.index, hit.next_ret * 100, s=26 if c == CHAMP else 58, facecolors=HIT if c == CHAMP else "none",
                   edgecolors=HIT, zorder=4, linewidths=1.2)
    ax.set_ylabel("Daily return and 99% VaR (%)")
    ax.set_title(title or book)
    ax.legend(loc="lower right", fontsize=9)
    return _done(fig, path)


def breach_rates(ci, summary, path=None):
    m = list(summary.index)[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    for i, k in enumerate(m):
        lo, hi = ci[k]
        ok = lo <= 0.01 <= hi
        ax.plot([lo * 100, hi * 100], [i, i], color=CAND if ok else HIT, lw=2.2)
        ax.plot(summary.rate99[k] * 100, i, "o", color=CAND if ok else HIT)
    ax.axvline(1, color=INK, lw=1, ls="--")
    ax.set_yticks(range(len(m)), m)
    ax.set_xlabel("Days worse than the 99% VaR, % (target 1%). Bars: 95% interval, block bootstrap")
    ax.grid(axis="y", visible=False)
    return _done(fig, path)


def drivers(shap, path=None, top=8):
    s = shap.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    ax.barh([LABEL.get(i, i) for i in s.index], s.mean_abs_shap, color=[HIT if d > 0 else CHAMP for d in s.direction], height=0.62)
    ax.set_xlabel("Mean |SHAP| on the VaR multiplier. Red: higher value raises VaR. Grey: lowers it")
    ax.grid(axis="y", visible=False)
    return _done(fig, path)


def all_figures(ev, shap, folder):
    folder.mkdir(parents=True, exist_ok=True)
    cumulative_edge(ev["holdout"]["rows"], folder / "edge.png")
    breach_rates(ev["ci99"], ev["holdout"]["summary"], folder / "breaches.png")
    drivers(shap, folder / "drivers.png")
    f = ev["scored"]
    var_path(f, "Large cap", "2020-01-01", "2020-12-31", folder / "covid.png", title="Large-cap book in 2020 (design period)")
    var_path(f, "Large cap", "2024-01-01", "2025-06-30", folder / "election.png", title="Large-cap book, Jan 2024 to Jun 2025 (hold-out)")
