"""End to end: books -> forecasts -> one long table of forecasts next to what happened."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from . import benchmarks, books, challengers, conformal, features

CHAMPION, CANDIDATE = "GJR-FHS", "GBM+CP"
MODELS = ["HS", "EWMA", "GARCH-t", "GJR-FHS", "GBM", "NN"]
CORRECTED = ["GJR-FHS", "GBM", "NN"]


def root():
    return Path(__file__).resolve().parents[2]


def config(path=None):
    return yaml.safe_load(open(path or root() / "config.yaml"))


def inputs(cfg, end=None):
    B = books.build(cfg, root(), end)
    mkt = features.market_features(B["stocks"], B["liq"], B["index"])
    t, start = cfg["training"], cfg["periods"]["design_start"]
    sr = benchmarks.champion_sigma(B["random"], cfg, cfg["periods"]["train_start"], t["sigma_refit_days"], t["sigma_min_obs"])
    sd = benchmarks.champion_sigma(B["desks"], cfg, start)
    return B, features.panel(B["random"], sr, mkt, B["index"]), features.panel(B["desks"], sd, mkt, B["index"])


def attach(fc, desks, start):
    """Add the realised next-day return; keep (date, book) pairs every model covers."""
    y = desks[["date", "book", "next_date", "next_ret", "scale"]].dropna()
    fc = fc.merge(y, on=["date", "book"])
    fc = fc[fc["next_date"] >= pd.Timestamp(start)].dropna()
    n = fc.groupby(["date", "book"])["model"].transform("nunique")
    fc = fc[n == fc["model"].nunique()].copy()
    fc["loss"] = -fc["next_ret"]
    return fc.sort_values(["model", "book", "date"]).reset_index(drop=True)


def forecasts(cfg, end=None, seed=0, ml=None, jobs=4):
    """All models. `end` cuts the raw data, so nothing after it can be used."""
    start = cfg["periods"]["design_start"]
    B, train, desks = inputs(cfg, end)
    ml = ml or {"GBM": ("gbm", cfg["gbm"]), "NN": ("nn", cfg["nn"])}
    fc = pd.concat([benchmarks.run(B["desks"], cfg, start, jobs),
                    challengers.walk_forward(train, desks, cfg, start, ml, seed, jobs)], ignore_index=True)
    fc = attach(fc, desks, start)
    cp = conformal.apply(fc[fc["model"].isin(CORRECTED)], cfg["conformal"]["gamma"])
    return pd.concat([fc, cp], ignore_index=True)
