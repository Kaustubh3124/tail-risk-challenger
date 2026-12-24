"""A room of risk models that bet against each other.

Every model starts with one rupee. Each day the room finds the loss that its members, weighted by their money,
think has exactly a 1% chance of being passed. That is the room's limit. Members then bet with each other on
whether it breaks: those who thought a break more likely gain when it comes and pay when it does not.

One property needs no assumption about markets at all. The money in the room is constant, so with N members nobody
can ever turn Rs 1 into more than Rs N by betting against the room's limit.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

L25, L20 = np.log(2.5), np.log(20)
NODES, WEIGHTS = np.polynomial.legendre.leggauss(8)


def _shape(q):
    v, u, e = q[..., 0], q[..., 1], q[..., 2]
    d = jnp.maximum(u - v, 1e-3 * v)
    return v, v + d, d, jnp.maximum((.025 * (e - v) - .015 * d / L25) / .01, .05 * d)


def curve(x, q):
    """Chance of a loss beyond x according to a model that reports q = (VaR 97.5%, VaR 99%, ES 97.5%).
    The curve passes through both VaRs, and its tail is exponential with the mean that the ES asks for."""
    v, u, d, b = _shape(q)
    body = .5 * jnp.exp(-L20 * jnp.maximum(x / v, 0) ** 1.4)
    between = .025 * jnp.exp(-L25 * jnp.clip((x - v) / d, 0, 1))
    return jnp.where(x < v, body, jnp.where(x < u, between, .01 * jnp.exp(-jnp.maximum(x - u, 0) / b)))


def beyond(x, q):
    """Area under the curve to the right of x."""
    v, u, d, b = _shape(q)
    far = .01 * b * jnp.exp(-jnp.maximum(x - u, 0) / b)
    between = (.025 * jnp.exp(-L25 * jnp.clip((x - v) / d, 0, 1)) - .01) * d / L25 + .01 * b
    h = jnp.maximum(v - x, 0) / 2
    body = h * sum(w * .5 * jnp.exp(-L20 * ((x + h * (1 + g)) / v) ** 1.4) for g, w in zip(NODES, WEIGHTS))
    return jnp.where(x < v, body + .015 * d / L25 + .01 * b, jnp.where(x < u, between, far))


def clear(w, q, p):
    """Loss that the room, weighted by money, believes is passed with chance p."""
    def halve(_, z):
        lo, hi = z
        m = (lo + hi) / 2
        up = (w * curve(m, q)).sum() > p
        return jnp.where(up, m, lo), jnp.where(up, hi, m)
    lo, hi = jax.lax.fori_loop(0, 50, halve, (0., q[:, 2].max() * 8))
    return (lo + hi) / 2


def _day(w, today):
    q, loss, there = today
    q = jnp.where(there, q, 1. + jnp.arange(3.))
    var975, var99 = clear(w, q, .025), clear(w, q, .01)
    es = var975 + (w * beyond(var975, q)).sum() / .025
    p = curve(var99, q)                                       # what each member thinks of the room's limit
    new = w * jnp.where(loss > var99, p, 1 - p)
    return jnp.where(there, new / new.sum(), w), (jnp.stack([var975, var99, es]), w)


@jax.jit
def _run(q, loss, there):
    def one(q, loss, there):
        return jax.lax.scan(_day, jnp.full(q.shape[1], 1 / q.shape[1]), (q, loss, there))[1]
    return jax.vmap(one, (1, 1, 1), 1)(q, loss, there)


def trade(f, members):
    """Run one room per market. f: long table of forecasts with the loss of the next day.

    Returns the room's limits and every member's share of the money before each day's bet."""
    f = f[f["model"].isin(members)]
    wide = f.pivot(index="next_date", columns=["book", "model"], values=["var975", "var99", "es975", "loss"])
    books = sorted(f["book"].unique())
    col = lambda c, b, m: wide[c, b, m].to_numpy() if (c, b, m) in wide else np.full(len(wide), np.nan)
    q = np.stack([[[col(c, b, m) for c in ("var975", "var99", "es975")] for m in members] for b in books])
    q = q.transpose(3, 0, 1, 2)                               # day, market, member, number
    loss = np.stack([col("loss", b, members[0]) for b in books], 1)
    there = np.isfinite(q).all((2, 3)) & np.isfinite(loss)
    lim, w = map(np.asarray, _run(np.nan_to_num(q, nan=1.), np.nan_to_num(loss), there))
    i, j = np.where(there)
    out = pd.DataFrame(lim[i, j], columns=["var975", "var99", "es975"])
    out["next_date"], out["book"], out["loss"] = wide.index[i], np.array(books)[j], loss[i, j]
    return pd.concat([out, pd.DataFrame(w[i, j], columns=[f"share_{m}" for m in members])], axis=1)
