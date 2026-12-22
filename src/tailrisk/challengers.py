"""ML challengers. Both start from the champion's volatility forecast and learn how the tail of
z = next-day return / that forecast depends on market conditions. Trained only on random portfolios.

Thousands of rows share a few hundred market days, so overfitting is the main danger. The last fifth
of the training *days* decides how long to train; the model is then refitted on everything.
"""
from __future__ import annotations

import os
from functools import partial

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import features as F

# ES(2.5%) is the mean quantile below 2.5%, approximated by five midpoints
ES_LEVELS = [0.0025, 0.0075, 0.0125, 0.0175, 0.0225]


# ---------------------------------------------------------------- gradient boosting
class GBM:
    def __init__(self, p, seed=0):
        self.p, self.seed, self.models = p, seed, {}

    def fit(self, X, z, late):
        X = np.asarray(X)
        for a in sorted({0.01, 0.025, *ES_LEVELS}):
            kw = dict(objective="quantile", alpha=a, subsample_freq=1, random_state=self.seed, n_jobs=1,
                      verbose=-1, deterministic=True, force_row_wise=True)
            probe = lgb.LGBMRegressor(**{**kw, **self.p}).fit(
                X[~late], z[~late], eval_set=[(X[late], z[late])], callbacks=[lgb.early_stopping(30, verbose=False)])
            n = max(probe.best_iteration_ or 1, 1)
            self.models[a] = lgb.LGBMRegressor(**{**kw, **self.p, "n_estimators": n}).fit(X, z)
        return self

    def predict(self, X):
        """Columns: VaR99, VaR97.5, ES97.5 multipliers (positive)."""
        lv = sorted(self.models)
        q = np.sort(np.column_stack([self.models[a].predict(X) for a in lv]), axis=1)   # no crossing
        at = {a: q[:, i] for i, a in enumerate(lv)}
        es = np.mean([at[a] for a in ES_LEVELS], axis=0)
        return -np.column_stack([at[0.01], at[0.025], np.minimum(es, at[0.025])])


# ---------------------------------------------------------------- neural network
def fz0(y, v, e, a):
    """Fissler-Ziegel loss (FZ0, Patton-Ziegel-Chen 2019). v and e are negative returns, e <= v < 0.
    Minimised in expectation by the true (VaR, ES) pair: ES alone has no such loss."""
    return jnp.where(y <= v, -(v - y) / (a * e), 0.0) + v / e + jnp.log(-e) - 1.0


def _init(key, d, h):
    k = jax.random.split(key, 2)
    return {"W1": jax.random.normal(k[0], (d, h)) / jnp.sqrt(d), "b1": jnp.zeros(h),
            "W2": jax.random.normal(k[1], (h, 4)) * 0.01, "b2": jnp.array([1.6, -0.6, 0.6, -0.6])}


def _forward(p, X):
    """VaR97.5 > 0, then ES97.5, VaR99 and ES99 as positive add-ons, so the order always holds."""
    o = jnp.tanh(X @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"]
    v975 = jax.nn.softplus(o[:, 0]) + 0.05
    e975 = v975 + jax.nn.softplus(o[:, 1])
    v99 = v975 + (e975 - v975) * 2 * jax.nn.sigmoid(o[:, 2])
    e99 = jnp.maximum(v99, e975) + jax.nn.softplus(o[:, 3])
    return v99, v975, e975, e99


def _loss(p, X, z, wd):
    v99, v975, e975, e99 = _forward(p, X)
    data = fz0(z, -v975, -e975, 0.025).mean() + fz0(z, -v99, -e99, 0.01).mean()
    return data + wd * sum((p[k] ** 2).sum() for k in ("W1", "W2"))


@partial(jax.jit, static_argnums=(5,))
def _train(p0, X, z, Xv, zv, epochs, lr, wd, stop):
    """Full-batch Adam for `stop` steps (at most `epochs`). Returns weights and the validation loss
    before every step."""
    def step(state, i):
        p, m, v = state
        g = jax.grad(_loss)(p, X, z, wd)
        norm = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree.leaves(g)))
        g = jax.tree.map(lambda x: x * jnp.minimum(1.0, 1.0 / (norm + 1e-9)), g)
        m = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
        v = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
        k = i + 1.0
        on = (i < stop) * lr
        q = jax.tree.map(lambda q, a, b: q - on * (a / (1 - 0.9 ** k)) / (jnp.sqrt(b / (1 - 0.999 ** k)) + 1e-8), p, m, v)
        return (q, m, v), _loss(p, Xv, zv, 0.0)
    zero = jax.tree.map(jnp.zeros_like, p0)
    (p, _, _), val = jax.lax.scan(step, (p0, zero, zero), jnp.arange(epochs, dtype=jnp.float32))
    return p, val


class Net:
    def __init__(self, p, seed=0):
        self.p, self.seed = p, seed

    def _x(self, X):
        return jnp.asarray(np.clip((np.asarray(X) - self.mu) / self.sd, -4, 4), dtype=jnp.float32)

    def fit(self, X, z, late):
        X = np.asarray(X)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        A, y = self._x(X), jnp.asarray(np.asarray(z), dtype=jnp.float32)
        q, ep = self.p, self.p["epochs"]
        self.nets, self.stops = [], []
        for s in range(q["seeds"]):
            p0 = _init(jax.random.PRNGKey(1000 * self.seed + s), A.shape[1], q["hidden"])
            _, val = _train(p0, A[~late], y[~late], A[late], y[late], ep, q["lr"], q["weight_decay"], ep)
            stop = int(np.argmin(np.asarray(val)))
            p, _ = _train(p0, A, y, A[:10], y[:10], ep, q["lr"], q["weight_decay"], stop)
            self.nets.append(p)
            self.stops.append(stop)
        return self

    def predict(self, X):
        A = self._x(X)
        return np.mean([np.column_stack(_forward(p, A)[:3]) for p in self.nets], axis=0)


# ---------------------------------------------------------------- walk-forward
def refit_days(dates, months):
    d = pd.Series(dates, index=dates)
    return list(d.groupby(((d.dt.year * 12 + d.dt.month - 1) // months).values).first())


def _one(kind, params, tr_x, tr_z, late, te_x, seed):
    m = {"gbm": GBM, "nn": Net}[kind](params, seed).fit(tr_x, tr_z, late)
    return m.predict(te_x)


def schedule(dates, start, months):
    """Refit dates. The forecast for the first test day is made at the previous close."""
    origin = dates[max(dates.searchsorted(pd.Timestamp(start)) - 1, 0)]
    dates = dates[dates >= origin]
    return sorted({origin, *refit_days(dates[1:], months)})


def walk_forward(train, desks, cfg, start, models, seed=0, jobs=4):
    """models: name -> ("gbm" | "nn", params). Refit at each quarter's first day d on rows whose
    outcome was known before d, then forecast from d to the next refit."""
    cols = F.names(train)
    train = train.dropna(subset=cols + ["z"])
    train = train[train["date"] >= pd.Timestamp(cfg["periods"]["train_start"])]
    desks = desks.dropna(subset=cols)
    days = schedule(pd.DatetimeIndex(sorted(desks["date"].unique())), start, cfg["training"]["refit_months"])
    tasks, slots = [], []
    for i, d in enumerate(days):
        tr = train[train["next_date"] < d]
        hi = days[i + 1] if i + 1 < len(days) else pd.Timestamp.max
        te = desks[(desks["date"] >= d) & (desks["date"] < hi)]
        x, z, xt = tr[cols].astype("float32"), tr["z"].to_numpy("float32"), te[cols].astype("float32")
        td = np.sort(tr["date"].unique())
        late = (tr["date"] > td[int(len(td) * 0.8)]).to_numpy()
        for name, (kind, params) in models.items():
            tasks.append(delayed(_one)(kind, params, x, z, late, xt, seed))
            slots.append((name, te))
    frames = []
    for (name, te), mult in zip(slots, Parallel(n_jobs=jobs)(tasks)):
        f = te[["date", "book"]].copy()
        f[["var99", "var975", "es975"]] = mult * te["scale"].to_numpy()[:, None]
        frames.append(f.assign(model=name))
    return pd.concat(frames, ignore_index=True)
