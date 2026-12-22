"""Books: the portfolios whose risk is measured, and the random portfolios the ML models learn from.

Everything is formed at a quarter's first trading day from data up to the previous close.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

INDICES = {"NIFTY50-INDEX": "Nifty 50", "NIFTYBANK-INDEX": "Bank Nifty"}


def load(cfg, root, end=None):
    p = pd.read_parquet(root / cfg["data"]["returns"])
    if end is not None:
        p = p[p["date"] <= pd.Timestamp(end)]
    ret = p.pivot(index="date", columns="ticker", values="ret").astype(float)
    val = p.pivot(index="date", columns="ticker", values="value").astype(float)
    idx = ret[list(INDICES)].rename(columns=INDICES)
    sectors = pd.read_csv(root / cfg["data"]["sectors"]).set_index("ticker")["sector"]
    stocks = ret.columns.difference(list(INDICES))
    return ret[stocks], val[stocks], idx, sectors


def formation_days(dates, months=3):
    """First trading day of every quarter (or every `months` months)."""
    d = pd.Series(dates, index=dates)
    key = (d.dt.year * 12 + d.dt.month - 1) // months
    return pd.DatetimeIndex(d.groupby(key.values).first())


def signals(ret, val, cfg):
    """Trailing liquidity and 12-1 momentum, lagged one day."""
    b = cfg["books"]
    liq = val.rolling(b["liquidity_window"], min_periods=100).median().where(ret.notna())
    logp = np.log1p(ret.fillna(0.0)).cumsum()
    mom = logp.shift(b["momentum_skip"]) - logp.shift(b["momentum_long"])
    mom = mom.where(ret.notna().rolling(b["momentum_long"]).sum() > 0.9 * b["momentum_long"])
    return liq.shift(1), mom.shift(1)


def _equal(names, columns, sign=1.0):
    w = pd.Series(0.0, index=columns)
    if len(names):
        w[names] = sign / len(names)
    return w


def desk_weights(liq, mom, sectors, day):
    rank = liq.loc[day].dropna().sort_values(ascending=False)
    cols, names = liq.columns, rank.index
    m = mom.loc[day].reindex(names[:150]).dropna().sort_values(ascending=False)
    sec = sectors.reindex(names)
    out = {
        "Large cap": _equal(names[:30], cols),
        "Mid cap": _equal(names[100:200], cols),
        "Financials": _equal(names[(sec == "Financials").values][:15], cols),
        "Technology": _equal(names[(sec == "Information Technology").values][:10], cols),
    }
    if len(m) >= 100:
        out["Momentum"] = _equal(m.index[:30], cols)
        out["Momentum long-short"] = out["Momentum"] + _equal(m.index[-30:], cols, -1.0)
    return out


def random_weights(liq, day, n, rng):
    """n portfolios of varied size and style: long only, long-short, concentrated or broad."""
    names = liq.loc[day].dropna().sort_values(ascending=False).index[:250]
    out = {}
    for k in range(n):
        size = int(rng.choice([5, 8, 12, 20, 30, 50]))
        pick = rng.choice(names, size=min(2 * size, len(names)), replace=False)
        raw = pd.Series(0.0, index=liq.columns)
        lw = rng.dirichlet(np.full(size, 3.0))
        raw[pick[:size]] = lw
        if k % 4 == 3:                                   # a quarter of them are long-short
            sw = rng.dirichlet(np.full(len(pick) - size, 3.0))
            raw[pick[size:]] = -sw * rng.choice([0.5, 1.0])
        out[f"rnd{k:03d}"] = raw
    return out


def book_returns(ret, weights_by_day):
    """Daily returns with weights held constant inside each quarter (rebalanced daily)."""
    days = sorted(weights_by_day)
    r = ret.fillna(0.0)
    parts = []
    for i, d in enumerate(days):
        stop = days[i + 1] if i + 1 < len(days) else None
        block = r.loc[d:] if stop is None else r.loc[d:stop].iloc[:-1]
        w = pd.DataFrame(weights_by_day[d]).reindex(r.columns).fillna(0.0)
        parts.append(pd.DataFrame(block.to_numpy() @ w.to_numpy(), index=block.index, columns=w.columns))
    return pd.concat(parts)


def build(cfg, root, end=None):
    ret, val, idx, sectors = load(cfg, root, end)
    liq, mom = signals(ret, val, cfg)
    days = [d for d in formation_days(ret.index) if liq.loc[d].notna().sum() >= 150]
    desks = book_returns(ret, {d: desk_weights(liq, mom, sectors, d) for d in days})
    desks = pd.concat([idx, desks], axis=1)
    t = cfg["training"]
    rnd = book_returns(ret, {d: random_weights(liq, d, t["n_portfolios"],
                                               np.random.default_rng([t["seed"], d.year, d.month])) for d in days})
    return {"stocks": ret, "value": val, "liq": liq, "index": idx["Nifty 50"], "desks": desks, "random": rnd}
