"""Statistical and regulatory backtests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def kupiec(breach, a):
    """Unconditional coverage: is the breach rate a? Returns p-value."""
    n, x = len(breach), int(np.sum(breach))
    p = x / n
    ll = lambda q: (x * np.log(q) if x else 0.0) + ((n - x) * np.log(1 - q) if n > x else 0.0)
    return float(stats.chi2.sf(-2 * (ll(a) - ll(p)), 1))


def christoffersen(breach, a):
    """Conditional coverage: right rate and no clustering (first-order Markov). p-value."""
    b = np.asarray(breach, int)
    n = np.zeros((2, 2))
    np.add.at(n, (b[:-1], b[1:]), 1)
    tot = n.sum(0)
    pi = tot[1] / tot.sum()
    lg = lambda k, q: k * np.log(q) if k > 0 else 0.0
    l1 = sum(lg(n[i, j], n[i, j] / n[i].sum()) for i in (0, 1) for j in (0, 1) if n[i].sum())
    lr_ind = -2 * (lg(tot[0], 1 - pi) + lg(tot[1], pi) - l1)
    lr_uc = stats.chi2.isf(max(kupiec(b, a), 1e-300), 1)
    return float(stats.chi2.sf(lr_uc + max(lr_ind, 0), 2))


def rolling_breaches(breach, window=250):
    return pd.Series(np.asarray(breach, int)).rolling(window).sum()


def zone(n99):
    return "green" if n99 <= 4 else "yellow" if n99 <= 9 else "red"


def basel_addon(n99):
    """Plus factor on the Basel 2.5 multiplier for breaches of 99% VaR in 250 days."""
    return [0.0, 0.0, 0.0, 0.0, 0.0, 0.40, 0.50, 0.65, 0.75, 0.85, 1.0][int(min(n99, 10))]


def acerbi_szekely(ret, var, es, a, sims=4000, seed=0):
    """Test 2 of Acerbi-Szekely (2014). Z = 0 if ES is right, negative if losses are understated.

    The p-value simulates each day's P&L under the model's own claims: a breach with probability a,
    of size VaR + exponential excess with mean ES - VaR, so both VaR and ES match the forecast.
    """
    ret, var, es = map(np.asarray, (ret, var, es))
    T = len(ret)
    z = float(np.sum(ret * (ret < -var) / es) / (T * a) + 1)
    rng = np.random.default_rng(seed)
    hit = rng.random((sims, T)) < a
    size = var + rng.exponential(1.0, (sims, T)) * (es - var)
    sim = 1 - (hit * size / es).sum(1) / (T * a)
    return z, float((sim <= z).mean())


def fz_loss(ret, var, es, a):
    v, e = -np.asarray(var), -np.asarray(es)
    r = np.asarray(ret)
    return np.where(r <= v, -(v - r) / (a * e), 0.0) + v / e + np.log(-e) - 1


def pinball(ret, var, a):
    u = np.asarray(ret) + np.asarray(var)
    return np.where(u < 0, (a - 1) * u, a * u)


def diebold_mariano(la, lb, lags=10):
    """Mean of la - lb and HAC t-stat. Negative: model a is better."""
    d = np.asarray(la) - np.asarray(lb)
    n, x = len(d), d - d.mean()
    s = x @ x / n + 2 * sum((1 - k / (lags + 1)) * (x[k:] @ x[:-k]) / n for k in range(1, lags + 1))
    return float(d.mean()), float(d.mean() / np.sqrt(s / n))


def capital(var99, breach, cfg):
    """Basel 2.5 VaR charge as a fraction of the book: max(yesterday's VaR, multiplier x 60-day
    average), scaled to 10 days, with the traffic-light add-on."""
    v = pd.Series(np.asarray(var99, float)) * np.sqrt(cfg["horizon_days"])
    n = rolling_breaches(breach).shift(1).fillna(0)
    m = cfg["base_multiplier"] + n.map(basel_addon)
    return np.maximum(v, m * v.rolling(cfg["average_days"], min_periods=1).mean()).to_numpy()
