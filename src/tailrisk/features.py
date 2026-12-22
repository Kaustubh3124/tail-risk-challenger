"""Features for the ML models. Row t uses returns up to and including day t and is paired with the
return of day t+1. All are ratios or shares, so one model can serve books of any volatility.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def ewma_vol(r, lam=0.94):
    """RiskMetrics volatility known at the close of day t (zero mean)."""
    return np.sqrt((r ** 2).ewm(alpha=1 - lam, adjust=True, min_periods=20).mean())


def market_features(stocks, liq, index):
    top = liq.rank(axis=1, ascending=False) <= 150
    r = stocks.where(top)
    disp = r.std(axis=1)
    # average pairwise correlation implied by index variance against average stock variance
    ew = r.mean(axis=1)
    rho = ew.rolling(21).var() / r.rolling(21, min_periods=15).var().mean(axis=1)
    breadth = (stocks.fillna(0).rolling(50).sum().where(top) > 0).sum(axis=1) / top.sum(axis=1).replace(0, np.nan)
    v = ewma_vol(index)
    return pd.DataFrame({
        "mkt_vol": np.log(v * np.sqrt(252)),
        "mkt_vol_trend": np.log(v / index.rolling(125).std()),
        "mkt_ret_5d": index.rolling(5).sum() / (v * np.sqrt(5)),
        "dispersion": np.log(disp.ewm(span=10).mean() / disp.rolling(125).median()),
        "avg_corr": rho,
        "breadth": breadth,
    })


def book_features(r, index, lam=0.94):
    s = ewma_vol(r, lam)
    down = (r.clip(upper=0) ** 2).rolling(63).mean() / (r ** 2).rolling(63).mean()
    z = r / s.shift(1)
    wealth = r.rolling(63).sum()
    cov = (r * index).ewm(span=125).mean()
    return pd.DataFrame({
        "vol_5_21": np.log(r.rolling(5).std() / r.rolling(21).std()),
        "vol_ewma_63": np.log(s / r.rolling(63).std()),
        "vol_ewma_250": np.log(s / r.rolling(250, min_periods=125).std()),
        "book_vol": np.log(s * np.sqrt(252)),
        "down_share": down,
        "last_z": z.clip(-6, 6),
        "ret_5d": r.rolling(5).sum() / (s * np.sqrt(5)),
        "ret_63d": wealth / (r.rolling(63).std() * np.sqrt(63)),
        "worst_z_20d": z.clip(-8, 8).rolling(20).min(),
        "kurt_125": np.log(r.rolling(125).kurt().clip(lower=-1) + 2),
        "beta_corr": cov / np.sqrt((r ** 2).ewm(span=125).mean() * (index ** 2).ewm(span=125).mean()),
    }), s


def panel(books, sigma, mkt, index, lam=0.94):
    """Long table: (date, book) -> features, scale (champion's volatility forecast), next-day return,
    target z = next-day return / scale."""
    out = []
    for b in books.columns:
        r = books[b].dropna()
        if len(r) < 150:
            continue
        f, s = book_features(r, index.reindex(r.index), lam)
        f = f.join(mkt)
        f["gjr_ewma"] = np.log(sigma[b].reindex(r.index) / s)
        f["scale"], f["next_ret"], f["book"] = sigma[b].reindex(r.index), r.shift(-1), b
        f["next_date"] = pd.Series(r.index, index=r.index).shift(-1)
        out.append(f)
    p = pd.concat(out).rename_axis("date").reset_index()
    p["z"] = p["next_ret"] / p["scale"]
    return p


NOT_FEATURES = ("date", "book", "scale", "next_ret", "next_date", "z")


def names(p):
    return [c for c in p.columns if c not in NOT_FEATURES]
