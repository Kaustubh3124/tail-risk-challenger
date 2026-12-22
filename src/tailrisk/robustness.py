"""Checks run after the hold-out was scored. They attack the result; they change no model."""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import benchmarks, challengers, conformal, evaluate, features as F, pipeline as pl

warnings.filterwarnings("ignore", message=".*eval_set.*")


def seed_run(seed, cfg=None, jobs=1):
    """New random training portfolios and a new model seed. GBM only."""
    warnings.filterwarnings("ignore")
    cfg = cfg or pl.config()
    cfg["training"]["seed"] += 100 * seed
    start = cfg["periods"]["design_start"]
    _, train, desks = pl.inputs(cfg)
    fc = challengers.walk_forward(train, desks, cfg, start, {"GBM": ("gbm", cfg["gbm"])}, seed, jobs)
    return fc.assign(seed=seed)


def pooled_fhs(train, desks, cfg):
    """No ML: the champion's volatility times one tail multiplier estimated from all the random
    portfolios. If this does as well as the GBM, the gain is pooling and the features add nothing."""
    cols = F.names(train)
    tr = train.dropna(subset=cols + ["z"])
    te = desks.dropna(subset=cols)
    days = challengers.schedule(pd.DatetimeIndex(sorted(te["date"].unique())), cfg["periods"]["design_start"],
                                cfg["training"]["refit_months"])
    out = []
    for i, d in enumerate(days):
        mult = benchmarks.tail(tr.loc[tr["next_date"] < d, "z"].to_numpy())
        hi = days[i + 1] if i + 1 < len(days) else pd.Timestamp.max
        x = te[(te["date"] >= d) & (te["date"] < hi)]
        f = x[["date", "book"]].copy()
        f[["var99", "var975", "es975"]] = np.outer(x["scale"], mult)
        out.append(f)
    return pd.concat(out).assign(model="Pooled FHS")


def explain(train, desks, cfg):
    """SHAP values of the last 97.5% VaR model, in units of the VaR multiplier, on the hold-out."""
    cols = F.names(train)
    tr = train.dropna(subset=cols + ["z"])
    td = np.sort(tr["date"].unique())
    late = (tr["date"] > td[int(len(td) * 0.8)]).to_numpy()
    m = challengers.GBM(cfg["gbm"]).fit(tr[cols].astype("float32"), tr["z"].to_numpy("float32"), late)
    x = desks[desks["date"] >= cfg["periods"]["holdout_start"].isoformat()].dropna(subset=cols)[cols]
    booster: lgb.Booster = m.models[0.025].booster_
    s = -booster.predict(x.to_numpy("float32"), pred_contrib=True)[:, :-1]     # positive raises VaR
    imp = pd.Series(np.abs(s).mean(0), index=cols).sort_values(ascending=False)
    slope = {c: float(np.corrcoef(x[c].rank(), s[:, i])[0, 1]) if s[:, i].std() > 0 else 0.0 for i, c in enumerate(cols)}
    return pd.DataFrame({"mean_abs_shap": imp, "direction": pd.Series(slope)}).sort_values("mean_abs_shap", ascending=False), \
        {a: int(k.booster_.num_trees()) for a, k in m.models.items()}


def extra_table(fc_main, extra, cfg):
    """Score additional raw forecasts (with their corrected versions) next to the main ones."""
    y = fc_main[fc_main.model == pl.CHAMPION][["date", "book", "next_date", "next_ret", "scale", "loss"]]
    x = extra.merge(y, on=["date", "book"])
    x = pd.concat([x, conformal.apply(x, cfg["conformal"]["gamma"])], ignore_index=True)
    return evaluate.add_scores(pd.concat([fc_main, x], ignore_index=True), cfg)


def attack(fc, pooled, seeds, cfg):
    """All post-hoc checks on the hold-out in one dictionary."""
    hold = pd.Timestamp(cfg["periods"]["holdout_start"])
    extra = [pooled] + [s.drop(columns="seed").assign(model=f"GBM seed {int(s.seed.iloc[0])}") for s in seeds]
    main = fc[fc.model.isin(["GJR-FHS", "GJR-FHS+CP", "GBM", "GBM+CP"])]
    f = extra_table(main, pd.concat(extra, ignore_index=True), cfg)
    f = f[f.next_date >= hold]
    f = f[f.groupby(["date", "book"])["model"].transform("nunique") == f.model.nunique()]
    names = ["GBM"] + [f"GBM seed {int(s.seed.iloc[0])}" for s in seeds]
    pairs = {"pooling_vs_champion": ("Pooled FHS", "GJR-FHS"), "gbm_vs_pooling": ("GBM", "Pooled FHS"),
             "gbm_cp_vs_pooling_cp": ("GBM+CP", "Pooled FHS+CP")}
    out = {k: evaluate.compare(f, *v) for k, v in pairs.items()}
    out["seeds"] = [{"model": n, **{k: evaluate.compare(f, n + s, b)["t"] for k, s, b in
                     [("raw", "", "GJR-FHS"), ("cp_vs_cp", "+CP", "GJR-FHS+CP"), ("cp_vs_raw", "+CP", "GJR-FHS"),
                      ("raw_vs_pooling", "", "Pooled FHS")]},
                     "rate99_cp": float(f[f.model == n + "+CP"].b99.mean())} for n in names]
    d = evaluate.daily(f)
    gap = d["GBM+CP"] - d["GJR-FHS+CP"]
    out["by_year"] = {int(y): float(g.mean()) for y, g in gap.groupby(gap.index.year)}
    out["share_2022_23"] = float(gap[gap.index.year <= 2023].sum() / gap.sum())
    from .backtest import diebold_mariano as dm
    late = gap[gap.index.year >= 2024]
    out["t_2024_on"] = dm(late, 0 * late)[1]
    best = gap.sort_values().index[:5]
    out["t_without_best5"] = dm(gap.drop(best), 0 * gap.drop(best))[1]
    out["models"] = {m: {"fz": float(g.fz.mean()), "rate99": float(g.b99.mean()), "capital": float(g.capital.mean())}
                     for m, g in f.groupby("model")}
    return out
