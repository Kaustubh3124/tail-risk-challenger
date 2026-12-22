"""Online conformal correction (quantile tracking: Gibbs-Candes 2021, Angelopoulos et al. 2023).

Each book has a multiplier c. After every day it moves by gamma * (breach - alpha): up after a
breach, slightly down otherwise. Since c stays bounded, the long-run breach rate is forced towards
alpha whatever the model underneath and however markets change. The guarantee is about the average
over time; it says nothing about any single day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def track(var, loss, alpha, gamma):
    """Multiplier applied to each forecast, using only outcomes already seen."""
    c, out = 0.0, np.empty(len(var))
    for i in range(len(var)):
        out[i] = np.exp(c)
        if np.isfinite(loss[i]) and np.isfinite(var[i]):
            c += gamma * ((loss[i] > var[i] * out[i]) - alpha)
    return out


def apply(fc, gamma, suffix="+CP"):
    """fc: long forecasts of one or more models, with next-day `loss`, sorted by date."""
    parts = []
    for (_, _), g in fc.sort_values("date").groupby(["model", "book"], sort=False):
        g = g.copy()
        c99 = track(g["var99"].to_numpy(), g["loss"].to_numpy(), 0.01, gamma)
        c975 = track(g["var975"].to_numpy(), g["loss"].to_numpy(), 0.025, gamma)
        g["var975"] *= c975
        g["es975"] *= c975
        g["var99"] = np.maximum(g["var99"] * c99, g["var975"])
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    return out.assign(model=out["model"] + suffix)
