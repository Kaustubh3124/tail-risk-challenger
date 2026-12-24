"""Two artificial markets where the truth is known, so inspectors can be timed against the speed limit.

    storms    volatility feeds on itself (GJR-GARCH with fat tails, parameters close to those of the Nifty)
    regimes   calm years and sudden crises, with nobody told which one it is today

The AI inspector in here was trained only on real markets before 1990. It has never seen a simulated day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from . import bets, inspector as ai

YEAR, YEARS, WARM = 250, 10, 800
FINE = np.array([.45, .4, .3, .2, .1, .05, .035, .025, .0175, .0125, .01, .0075, .005, .0035, .0025, .0015, .001,
                 5e-4, 2e-4, 1e-4, 1e-5])
SUSPECTS = {"right": "The right model", "hs": "Historical simulation", "ewma": "RiskMetrics",
            "low": "Right shape, limits 15% too low", "thin": "Right volatility, normal tail"}


class Student:
    """Losses with a Student t shape and a standard deviation of one."""

    def __init__(self, nu):
        self.nu, self.k = nu, np.sqrt((nu - 2) / nu)

    def sf(self, x):
        return stats.t.sf(np.asarray(x) / self.k, self.nu)

    def pdf(self, x):
        return stats.t.pdf(np.asarray(x) / self.k, self.nu) / self.k

    def isf(self, p):
        return stats.t.isf(p, self.nu) * self.k

    def beyond(self, x):
        """Mean of the loss counted only when it is larger than x."""
        z = np.asarray(x) / self.k
        return self.k * stats.t.pdf(z, self.nu) * (self.nu + z * z) / (self.nu - 1)

    def draw(self, rng, n):
        return self.k * rng.standard_t(self.nu, n)


class Storms:
    om, up, down, keep, shock = .0304, 0., .1654, .8839, Student(7.5)

    def simulate(self, rng, n, days):
        s2, loss, scale = np.full(n, 1.2), np.empty((days, n)), np.empty((days, n))
        for t in range(days):
            scale[t] = np.sqrt(s2)
            loss[t] = scale[t] * self.shock.draw(rng, n)
            s2 = self.om + (self.up + self.down * (loss[t] > 0)) * loss[t] ** 2 + self.keep * s2
        return loss, scale                                   # scale[t] is known the evening before

    def quantiles(self, state, p):
        return state[:, None] * self.shock.isf(np.atleast_1d(p))

    def limits(self, state):
        v = self.shock.isf(.025)
        return state[:, None] * np.array([self.shock.isf(.01), v, self.shock.beyond(v) / .025])

    def deviation(self, state):
        return state


class Regimes:
    calm, crisis, start, end, shock = .8, 2.4, 1 / 250, 1 / 40, Student(6)
    grid = np.linspace(-9, 9, 1201)                          # log odds of being in the crisis

    def __init__(self):
        w = 1 / (1 + np.exp(-self.grid))
        lo, hi = np.zeros((len(w), len(FINE) + 2)), np.full((len(w), len(FINE) + 2), 60.)
        want = np.r_[FINE, .01, .025]
        for _ in range(60):
            m = (lo + hi) / 2
            up = w[:, None] * self.shock.sf(m / self.crisis) + (1 - w[:, None]) * self.shock.sf(m / self.calm) > want
            lo, hi = np.where(up, m, lo), np.where(up, hi, m)
        v = lo[:, -1]
        far = lambda s: s * self.shock.beyond(v / s)
        es = (w * far(self.crisis) + (1 - w) * far(self.calm)) / .025
        self.fine, self.lim = lo[:, :-2], np.c_[lo[:, -2], v, es]

    def simulate(self, rng, n, days):
        bad, w = rng.random(n) < .14, np.full(n, .14)
        loss, state = np.empty((days, n)), np.empty((days, n))
        for t in range(days):
            state[t] = np.log(w / (1 - w))
            loss[t] = np.where(bad, self.crisis, self.calm) * self.shock.draw(rng, n)
            a, b = (self.shock.pdf(loss[t] / s) / s for s in (self.crisis, self.calm))
            now = w * a / (w * a + (1 - w) * b)              # what an ideal observer concludes in the evening
            w = now * (1 - self.end) + (1 - now) * self.start
            bad = np.where(bad, rng.random(n) > self.end, rng.random(n) < self.start)
        return loss, state

    def _read(self, table, state):
        return np.stack([np.interp(state, self.grid, c) for c in table.T], 1)

    def quantiles(self, state, p):
        return self._read(self.fine, state)

    def limits(self, state):
        return self._read(self.lim, state)

    def deviation(self, state):
        w = 1 / (1 + np.exp(-state))
        return np.sqrt(w * self.crisis ** 2 + (1 - w) * self.calm ** 2)


WORLDS = {"storms": Storms, "regimes": Regimes}


def suspects(world, loss, state):
    """Limits (99% VaR, 97.5% VaR, ES) that each suspect reports for every day after the warm-up."""
    s = state[WARM:]
    right = world.limits(s)
    w = np.lib.stride_tricks.sliding_window_view(loss[:-1], YEAR)[WARM - YEAR:]
    v = np.quantile(w, [.99, .975], axis=1)
    es = np.nanmean(np.where(w >= v[1][:, None], w, np.nan), 1)
    vol = np.sqrt(pd.Series(loss ** 2).ewm(alpha=.06).mean().to_numpy()[WARM - 1:-1])
    z = stats.norm.isf([.01, .025])
    normal = np.array([*z, stats.norm.pdf(z[1]) / .025])
    return {"right": right, "hs": np.c_[v[0], v[1], es], "ewma": vol[:, None] * normal, "low": .85 * right,
            "thin": world.deviation(s)[:, None] * normal}


def kupiec_daily(hit):
    """First day on which Kupiec's test, repeated every evening after the first year, rejects for too many breaks."""
    n, x = np.arange(1, len(hit) + 1), np.cumsum(hit)
    r = x / n
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = 2 * (np.where(x > 0, x * np.log(r / .01), 0) + (n - x) * np.log((1 - r) / .99))
    bad = (r > .01) & (lr > stats.chi2.isf(.05, 1)) & (n >= YEAR)
    return bad.argmax() + 1 if bad.any() else np.inf


def first(money):
    hit = np.flatnonzero(money >= bets.PROOF)
    return hit[0] + 1 if len(hit) else np.inf


def one_market(world, loss, state, scale, tail, names):
    l, rows = loss[WARM:], []
    truth, believed = world.quantiles(state[WARM:], FINE), scale[WARM - 1:-1, None] * tail
    for k, lim in suspects(world, loss, state).items():
        if k not in names:
            continue
        lim = lim.T
        pay = bets.payoff(l, *lim)
        b, speed, _ = bets.best(truth, *lim, levels=FINE, batch=len(l))
        a = bets.best(believed, *lim, batch=len(l))[0]
        p, x = bets.outcomes(truth, *lim, levels=FINE)
        q, e = p[:, -10:].sum(1), pay[:, 3]                  # true chance of a break; what the depth ticket paid
        new = bets.repriced(loss[:-1], lim[1], lim[2], e)
        hit = pay[:, 1] > 0
        red = np.flatnonzero(bets.red_zone(hit))
        rows.append({"suspect": k, "days": len(l), "breaks": hit.sum(), "q": q.sum(), "speed": speed.sum(),
                     "ai_speed": (p * np.log(np.einsum("nkj,nj->nk", x, a))).sum(),
                     "when": np.where(q > .01, bets.kl(q), 0).sum(),
                     "ideal": first(bets.believer(bets.growth(b, pay))),
                     "AI": first(bets.careful(bets.growth(a, pay), e, new)),
                     "published": first(bets.published(e, new)), "counter": first(bets.record_only(hit / .01)),
                     "red zone": red[0] + 1 if len(red) else np.inf, "kupiec": kupiec_daily(hit)})
    return rows


def _block(kind, seed, n, net, tail, names):
    world, rng = WORLDS[kind](), np.random.default_rng(seed)
    loss, state = world.simulate(rng, n, WARM + YEARS * YEAR)
    days, out = pd.RangeIndex(len(loss)), []
    for i in range(n):
        f = ai.features(pd.Series(-loss[:, i], index=days)).fillna(0)
        out += one_market(world, loss[:, i], state[:, i], net.sigma(f), tail, names)
    return pd.DataFrame(out).assign(world=kind)


def run(train, n=300, honest=1000, block=50, jobs=4):
    """n markets for each wrong model and `honest` for the right one, ten years each. train: rows before 1990."""
    net = ai.Network().fit(train.dropna())
    todo = [(k, 1000 * w + i, block, net, net.tail, list(SUSPECTS) if i < n // block else ["right"])
            for w, k in enumerate(WORLDS) for i in range(honest // block)]
    return pd.concat(Parallel(n_jobs=jobs)(delayed(_block)(*t) for t in todo), ignore_index=True)


def table(runs):
    """Evidence in nats per year, and how long each inspector needs."""
    rows = {}
    for (w, s), g in runs.groupby(["world", "suspect"], sort=False):
        years = g["days"].sum() / YEAR
        q = g["q"].sum() / g["days"].sum()
        r = {"markets": len(g), "break rate": g["breaks"].sum() / g["days"].sum(), "limit": g["speed"].sum() / years,
             "ai": g["ai_speed"].sum() / years, "often": float(bets.kl(q)) * YEAR if q > .01 else 0.,
             "when": g["when"].sum() / years}
        for k in ("ideal", "AI", "published", "counter", "red zone", "kupiec"):
            r |= {f"{k} caught": float(np.isfinite(g[k]).mean()), f"{k} median": float(np.median(g[k]) / YEAR)}
        rows[w, s] = r
    return pd.DataFrame(rows).T
