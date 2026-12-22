"""Conventional models. Each returns VaR/ES forecasts as positive fractions of book value.

A row dated t is the forecast made at the close of t for day t+1.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from joblib import Parallel, delayed
from scipy import stats

from .features import ewma_vol

COLS = ["var99", "var975", "es975"]


def tail(sample):
    """99% VaR, 97.5% VaR and 97.5% ES of an empirical return sample."""
    q99, q975 = np.quantile(sample, [0.01, 0.025])
    return -q99, -q975, -sample[sample <= q975].mean()


def historical(r, window):
    a, out = r.to_numpy(), np.full((len(r), 3), np.nan)
    for i in range(window - 1, len(a)):
        out[i] = tail(a[i - window + 1:i + 1])
    return pd.DataFrame(out, index=r.index, columns=COLS)


def ewma_normal(r, lam):
    s = ewma_vol(r, lam)
    z = stats.norm.ppf([0.01, 0.025])
    return pd.DataFrame({"var99": -z[0] * s, "var975": -z[1] * s, "es975": stats.norm.pdf(z[1]) / 0.025 * s})


def _filter(x, omega, alpha, gamma, beta, start):
    """Variance path; h[t+1] is the forecast made with data up to t."""
    h = np.empty(len(x) + 1)
    h[0] = start
    for t, e in enumerate(x):
        h[t + 1] = omega + (alpha + gamma * (e < 0)) * e * e + beta * h[t]
    return h


def _t_tail(nu):
    k = np.sqrt((nu - 2) / nu)
    q = stats.t.ppf([0.01, 0.025], nu)
    es = stats.t.pdf(q[1], nu) / 0.025 * (nu + q[1] ** 2) / (nu - 1)
    return -k * q[0], -k * q[1], k * es


def garch(r, window, refit, asym, start, min_obs=180):
    """asym=False: GARCH(1,1) with t errors, parametric tail.
    asym=True: GJR-GARCH with filtered historical simulation (the champion).
    Also returns `sigma`, the volatility forecast for the next day."""
    x = r.to_numpy() * 100
    first = max(min_obs, r.index.searchsorted(pd.Timestamp(start)) - 1)
    out = np.full((len(x), 4), np.nan)
    last_good = None
    for i in range(first, len(x), refit):
        fit_x = x[max(0, i - window + 1):i + 1]
        mu = fit_x.mean()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(fit_x - mu, mean="Zero", p=1, o=int(asym), q=1, dist="t", rescale=False).fit(disp="off")
        p = res.params
        g = p.get("gamma[1]", 0.0)
        ok = res.convergence_flag == 0 and p["alpha[1]"] + g / 2 + p["beta[1]"] < 0.9999 and p["nu"] > 2.05
        if ok or last_good is None:
            last_good = (p["omega"], p["alpha[1]"], g, p["beta[1]"], p["nu"])
        om, al, g, be, nu = last_good
        end = min(i + refit, len(x))
        s0 = max(0, i - window + 1)
        e = x[s0:end] - mu
        h = _filter(e, om, al, g, be, fit_x.var())
        n = i - s0 + 1
        mult = tail(e[:n] / np.sqrt(h[:n])) if asym else _t_tail(nu)
        sig = np.sqrt(h[i - s0 + 1:end - s0 + 1]) / 100
        out[i:end, :3] = np.outer(sig, mult) - mu / 100
        out[i:end, 3] = sig
    return pd.DataFrame(out, index=r.index, columns=[*COLS, "sigma"])


def champion_sigma(books, cfg, start, refit=None, min_obs=180, jobs=4):
    """GJR volatility forecasts for many portfolios: the scale the ML models start from."""
    b = cfg["benchmarks"]
    cols = Parallel(n_jobs=jobs)(delayed(garch)(books[c].dropna(), b["garch_window"], refit or b["garch_refit_days"],
                                                True, start, min_obs) for c in books)
    return pd.DataFrame({c: f["sigma"] for c, f in zip(books, cols)})


def _book(book, r, b, start):
    made = {
        "HS": historical(r, b["hs_window"]),
        "EWMA": ewma_normal(r, b["ewma_lambda"]),
        "GARCH-t": garch(r, b["garch_window"], b["garch_refit_days"], False, start),
        "GJR-FHS": garch(r, b["garch_window"], b["garch_refit_days"], True, start),
    }
    return pd.concat([f[COLS].assign(model=m, book=book).rename_axis("date").reset_index() for m, f in made.items()])


def run(desks, cfg, start, jobs=4):
    return pd.concat(Parallel(n_jobs=jobs)(
        delayed(_book)(b, desks[b].dropna(), cfg["benchmarks"], start) for b in desks), ignore_index=True)
