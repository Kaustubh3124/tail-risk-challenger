"""The AI inspector: one small network that has seen many markets.

It is not told what volatility is, and it never sees the bank's model. From a market's own past returns it says
how large tomorrow's loss could be. bets.py turns the gap between that and the bank's limits into stakes.

One market has two or three breaks of a 99% limit in a year, far too few to learn from. So the network learns from
all markets at once and arrives trained.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.scipy.special import gammaln
from joblib import Parallel, delayed

from .bets import LEVELS

HALF_LIVES = (1.5, 5, 15, 45, 130, 390)              # days
NET = dict(hidden=8, steps=3000, batch=4096, rate=3e-3, decay=1e-3, seeds=3)
REFITS = [f"{y}-01-01" for y in range(1975, 2027, 3)]


def features(r):
    """Row t: what the market's own returns up to the close of day t look like, with the scale taken out."""
    mean = lambda x, h: x.ewm(halflife=h, min_periods=20).mean()
    var = {h: mean(r ** 2, h) for h in HALF_LIVES}
    now = np.sqrt(var[15]).clip(lower=1e-9)
    f = {f"vol_{h}": .5 * np.log((var[h] / var[15]).clip(1e-4, 1e4)) for h in HALF_LIVES if h != 15}
    for h in (1.5, 5, 45):
        f[f"down_{h}"] = mean(r ** 2 * (r < 0), h) / var[h].clip(lower=1e-18) - .5
        f[f"trend_{h}"] = (mean(r, h) / now).clip(-4, 4)
    f["last"] = (r / now).clip(-6, 6)
    f["last_size"] = f["last"].abs()
    size = r.abs().ewm(halflife=130, min_periods=60).mean()
    f["tails"] = np.log((size / np.sqrt(var[130]).clip(lower=1e-9)).clip(.1, 1))
    return pd.DataFrame(f).assign(now=now)


INPUTS = list(features(pd.Series(np.zeros(30))).columns[:-1])


def panel(returns, eligible):
    """Features of every market, next to the loss of the next day in units of current volatility."""
    out = []
    for book, r in returns.items():
        f = features(r)
        f["loss_z"] = -r.shift(-1) / f["now"]
        f["next_date"], f["book"] = pd.Series(r.index, index=r.index).shift(-1), book
        out.append(f[eligible[book] & (f["now"] > 1e-6)])
    return pd.concat(out).rename_axis("date").reset_index()


def _start(key, d, h):
    a, b = jax.random.split(key)
    return {"skip": jnp.zeros((d, 2)), "in": jax.random.normal(a, (d, h)) / jnp.sqrt(d), "in0": jnp.zeros(h),
            "out": jax.random.normal(b, (h, 3)) * .01, "out0": jnp.array([-.1, -.1, 1.5])}


def _forward(p, x):
    """Log scale of losses, log scale of gains, and how heavy the tails are (degrees of freedom)."""
    o = jnp.tanh(x @ p["in"] + p["in0"]) @ p["out"] + p["out0"]
    s = x @ p["skip"] + o[:, :2]
    return s[:, 0], s[:, 1], 2.1 + jax.nn.softplus(o[:, 2])


def _loss(p, x, y, decay):
    """Minus the log likelihood of a Student t with one scale for losses and another for gains."""
    down, up, nu = _forward(p, x)
    k = jnp.sqrt((nu - 2) / nu)
    down, up = jnp.exp(down) * k, jnp.exp(up) * k
    z = y / jnp.where(y > 0, down, up)
    logt = gammaln((nu + 1) / 2) - gammaln(nu / 2) - .5 * jnp.log(nu * jnp.pi) - (nu + 1) / 2 * jnp.log1p(z * z / nu)
    return -(jnp.log(2.) - jnp.log(down + up) + logt).mean() + decay * ((p["in"] ** 2).sum() + (p["out"] ** 2).sum())


@partial(jax.jit, static_argnums=(3, 4))
def _train(p, x, y, steps, batch, rate, decay, key):
    """Adam with a cosine schedule."""
    def step(state, i):
        p, m, v = state
        pick = jax.random.randint(jax.random.fold_in(key, i), (batch,), 0, len(x))
        g = jax.grad(_loss)(p, x[pick], y[pick], decay)
        m = jax.tree.map(lambda a, b: .9 * a + .1 * b, m, g)
        v = jax.tree.map(lambda a, b: .999 * a + .001 * b * b, v, g)
        r = rate * .5 * (1 + jnp.cos(jnp.pi * i / steps))
        big, small = 1 - .9 ** (i + 1.), 1 - .999 ** (i + 1.)
        p = jax.tree.map(lambda q, a, b: q - r * (a / big) / (jnp.sqrt(b / small) + 1e-8), p, m, v)
        return (p, m, v), None
    zero = jax.tree.map(jnp.zeros_like, p)
    return jax.lax.scan(step, (p, zero, zero), jnp.arange(steps))[0][0]


class Network:
    def __init__(self, **changes):
        self.c = NET | changes

    def _scaled(self, f):
        return jnp.asarray(np.clip((f[INPUTS].to_numpy() - self.mean) / self.sd, -8, 8), jnp.float32)

    def fit(self, rows):
        c, x = self.c, rows[INPUTS].to_numpy()
        self.mean, self.sd = x.mean(0), x.std(0) + 1e-6
        x, y = self._scaled(rows), jnp.asarray(rows["loss_z"].clip(-15, 15).to_numpy(), jnp.float32)
        f32 = lambda t: jax.tree.map(lambda a: a.astype(jnp.float32), t)
        self.p = [_train(f32(_start(jax.random.PRNGKey(i), x.shape[1], c["hidden"])), x, y, c["steps"], c["batch"],
                         c["rate"], c["decay"], jax.random.PRNGKey(100 + i)) for i in range(c["seeds"])]
        # the tail itself is counted, not fitted: how often did losses pass each multiple of the scale?
        self.tail = np.quantile(rows["loss_z"].to_numpy() / self._scale(rows), 1 - LEVELS)
        return self

    def _scale(self, f):
        x = self._scaled(f)
        return np.exp(np.mean([np.asarray(_forward(p, x)[0]) for p in self.p], 0)).astype(float)

    def sigma(self, f):
        """Size of a typical bad day tomorrow, as a return."""
        return self._scale(f) * f["now"].to_numpy()

    def numbers(self):
        """Everything the page needs to have the same belief in JavaScript (web/inspector.js)."""
        losses = {"in": np.s_[:], "in0": np.s_[:], "out": np.s_[:, :1], "out0": np.s_[:1], "skip": np.s_[:, :1]}
        return {"mean": self.mean.tolist(), "sd": self.sd.tolist(), "tail": self.tail.tolist(),
                "p": [{k: np.asarray(p[k], float)[part].tolist() for k, part in losses.items()} for p in self.p]}


def _refit(train, ask, day, until, changes):
    net = Network(**changes).fit(train[train["next_date"] < day].dropna())
    new = ask[(ask["date"] >= day) & (ask["date"] < until)]
    return new[["date", "book"]].assign(sigma=net.sigma(new), refit=day), net.numbers()


def walk_forward(train, ask=None, refits=REFITS, jobs=4, **changes):
    """Beliefs for the days in `ask` (default: the training markets themselves), from networks that were trained
    only on days before their refit date.

    Returns the scale per market and day, the tail multiples per refit date, and the networks themselves."""
    ask = (train if ask is None else ask).dropna(subset=INPUTS)
    days = [pd.Timestamp(d) for d in refits] + [pd.Timestamp.max]
    done = Parallel(n_jobs=jobs)(delayed(_refit)(train, ask, a, b, changes) for a, b in zip(days[:-1], days[1:]))
    nets = {a: n for a, (_, n) in zip(days, done)}
    return pd.concat([d for d, _ in done]), pd.DataFrame({a: n["tail"] for a, n in nets.items()}, index=LEVELS).T, nets


def limits(belief, tail):
    """The network's own VaR and ES, so that it can be tested like any other model."""
    q = tail.loc[belief["refit"]].to_numpy() * belief["sigma"].to_numpy()[:, None]
    at = {v: i for i, v in enumerate(LEVELS)}
    beyond = [at[v] for v in (.0225, .0175, .0125, .0075, .0025)]
    return pd.DataFrame({"var99": q[:, at[.01]], "var975": q[:, at[.025]], "es975": q[:, beyond].mean(1)}, belief.index)
