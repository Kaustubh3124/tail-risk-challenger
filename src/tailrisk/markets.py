"""The other markets of the second study: 22 currencies, 11 share indices, gold, Brent oil and natural gas.

`tailrisk markets` downloads the prices again; they are not kept in this repository. Currencies come from the
Federal Reserve (H.10) and oil and gas from the EIA, through github.com/datasets. Indices and gold come from the
R package qrmdata, which ends in 2015.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import benchmarks
from .pipeline import root

GITHUB = "https://raw.githubusercontent.com/"
FILES = {"fx.csv": "datasets/exchange-rates/main/data/daily.csv",
         "brent.csv": "datasets/oil-prices/main/data/brent-daily.csv",
         "gas.csv": "datasets/natural-gas/main/data/daily.csv"}
INDICES = {"SP500": "S&P 500", "DJ": "Dow Jones", "NASDAQ": "Nasdaq", "FTSE": "FTSE 100", "DAX": "DAX", "CAC": "CAC 40",
           "SMI": "SMI", "EURSTOXX": "Euro Stoxx 50", "NIKKEI": "Nikkei 225", "HSI": "Hang Seng", "SSEC": "Shanghai",
           "GOLD": "Gold"}
FILES |= {f"{k}.rda": f"cran/qrmdata/master/data/{k}.rda" for k in INDICES}
CLASSICAL = ["HS", "EWMA", "GARCH-t", "GJR-FHS"]


def folder():
    return root() / "data" / "markets"


def fetch():
    folder().mkdir(parents=True, exist_ok=True)
    seen = {}
    for name, path in FILES.items():
        raw = urllib.request.urlopen(GITHUB + path, timeout=60).read()
        (folder() / name).write_bytes(raw)
        seen[name] = {"url": GITHUB + path, "sha256": hashlib.sha256(raw).hexdigest()}
    return seen


def _rda(path):
    """Closing prices and dates of an R xts object."""
    import rdata
    x = rdata.parser.parse_file(path).object.value[0]
    a, days = x.attributes, None
    while a is not None and getattr(a, "value", None) is not None:
        tag = a.tag.referenced_object or a.tag
        if tag.value.value == b"index":
            days = np.asarray(a.value[0].value, float)
        a = a.value[1]
    return pd.Series(np.asarray(x.value, float)[:len(days)], index=pd.to_datetime(days, unit="s").normalize())


def prices():
    fx = pd.read_csv(folder() / "fx.csv", parse_dates=["Date"])
    fx.columns = ["date", "country", "per_dollar"]
    out = {f"{c} currency": 1 / g.dropna().set_index("date")["per_dollar"] for c, g in fx.groupby("country")}
    for f, name in (("brent", "Brent oil"), ("gas", "Natural gas")):
        out[name] = pd.read_csv(folder() / f"{f}.csv", parse_dates=["Date"]).dropna().set_index("Date")["Price"]
    out |= {name: _rda(folder() / f"{k}.rda").dropna() for k, name in INDICES.items()}
    return {k: v[~v.index.duplicated() & (v > 0)].sort_index() for k, v in out.items()}


def changes(p):
    """Daily returns. A price that changes by more than a factor of ten overnight has changed its units, not its
    value (Venezuela cut zeros off its currency in 2018 and 2021), so such days are left out."""
    r = p.pct_change().dropna()
    return r[(r > -.9) & (r < 9)]


def returns(end=None):
    out = {k: changes(p if end is None else p[p.index < pd.Timestamp(end)]) for k, p in prices().items()}
    return {k: r for k, r in out.items() if len(r)}


def eligible(r):
    """Days on which a market moves freely enough to be tested, judged on its past only: under 10% unchanged
    prices in the last 750 days and at least 220 prices in the last year. This drops pegged currencies."""
    still = (r == 0).rolling(750, min_periods=250).mean() < .10
    return still & (pd.Series(1, index=r.index).rolling("365D").sum() >= 220)


def _forecast(book, r, b, start):
    window, refit = b["garch_window"], b["garch_refit_days"]
    gjr = benchmarks.garch(r, window, refit, True, start, 500)
    made = {"HS": benchmarks.historical(r, b["hs_window"]), "EWMA": benchmarks.ewma_normal(r, b["ewma_lambda"]),
            "GARCH-t": benchmarks.garch(r, window, refit, False, start, 500), "GJR-FHS": gjr}
    tomorrow = pd.Series(r.index, index=r.index).shift(-1)
    day = pd.DataFrame({"next_date": tomorrow, "loss": -r.shift(-1), "gjr": gjr["sigma"]})[eligible(r)]
    f = pd.concat([m[benchmarks.COLS].join(day, how="inner").assign(model=k) for k, m in made.items()])
    return f.dropna().rename_axis("date").reset_index().assign(book=book)


def forecasts(ret, cfg, start="1974-01-01", jobs=4):
    """The four conventional models on every market, one row per market, model and day."""
    ret = {k: r for k, r in ret.items() if len(r) >= 760}
    return pd.concat(Parallel(n_jobs=jobs)(delayed(_forecast)(k, r, cfg["benchmarks"], pd.Timestamp(start))
                                           for k, r in ret.items()), ignore_index=True)


def main(cfg):
    out = root() / "results" / "second"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sources.json").write_text(json.dumps(fetch(), indent=1))
    forecasts(returns(), cfg).to_parquet(folder() / "forecasts.parquet", index=False)
