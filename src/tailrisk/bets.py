"""Betting against a risk model.

A model that reports VaR and ES is also quoting prices. If it says there is a 1% chance that tomorrow's loss
passes the limit, it should be happy to sell, for one rupee, a ticket that pays 100 when that happens.
There are three tickets, all priced by the model itself:

    break      pays 1 / 1%    when the loss passes the 99% VaR
    near miss  pays 1 / 2.5%  when the loss passes the 97.5% VaR
    depth      pays (loss - VaR) / (2.5% x (ES - VaR)) beyond the 97.5% VaR, i.e. crash insurance

If the model is right every ticket is worth what it costs. Then no way of betting makes money on average, and
the chance of ever turning Rs 1 into Rs 20 is at most 1 in 20, however long you play (Ville's inequality).
So Rs 20 is proof, at the usual 5% level, that the model is wrong. The proofs are in docs/paper/paper.pdf.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

PROOF = np.log(20)                                   # log of the money that counts as proof
LEVELS = np.array([.20, .10, .05, .025, .0225, .0175, .0125, .01, .0075, .0025])   # chances a belief is stated at
_x, _w = np.polynomial.legendre.leggauss(3)
MID, MID_W = (_x + 1) / 2, _w / 2                    # nodes between the two VaR levels
_x, _w = np.polynomial.legendre.leggauss(10)
FAR, FAR_W = ((_x + 1) / 2) ** 2, _w * (_x + 1) / 2  # nodes beyond the 99% VaR, denser in the far tail


def payoff(loss, var99, var975, es975):
    """What one rupee in cash and in each of the three tickets becomes. One row per day."""
    return np.stack([np.ones(len(loss)), (loss > var99) / .01, (loss > var975) / .025,
                     np.maximum(loss - var975, 0) / (.025 * (es975 - var975))], 1)


def _knots(q, levels):
    """Loss and -log(chance) at the stated levels, starting from the median (no loss). The curve is a straight
    line between knots and goes straight on beyond the last one."""
    v = np.c_[np.zeros(len(q)), np.maximum.accumulate(np.maximum(q, 0), 1)]
    return v + 1e-9 * v[:, -1:] * np.arange(v.shape[1]), -np.log(np.r_[.5, levels])


def chance(q, x, levels=LEVELS):
    """Believed chance of a loss beyond x. q: the losses that are passed with the chances in `levels`."""
    v, d = _knots(q, levels)
    j = (v[:, 1:-1] <= np.asarray(x, float)[:, None]).sum(1)
    i = np.arange(len(v))
    return np.exp(-(d[j] + (x - v[i, j]) / (v[i, j + 1] - v[i, j]) * (d[j + 1] - d[j])))


def level(q, p, levels=LEVELS):
    """Loss that is passed with chance p (one row of chances per row of q)."""
    v, d = _knots(q, levels)
    want = -np.log(p)
    j = np.clip(np.searchsorted(d, want) - 1, 0, len(d) - 2)
    i = np.arange(len(v))[:, None]
    return v[i, j] + (want - d[j]) / (d[j + 1] - d[j]) * (v[i, j + 1] - v[i, j])


def outcomes(q, var99, var975, es975, levels=LEVELS):
    """The belief as a short list of outcomes per day: their chances and what each ticket pays."""
    a = np.minimum(chance(q, var975, levels), .5)[:, None]
    b = np.minimum(chance(q, var99, levels)[:, None], a)
    p = np.c_[1 - a, (a - b) * MID_W, b * FAR_W]
    loss = np.c_[np.zeros(len(q)), np.clip(level(q, b + (a - b) * MID, levels), var975[:, None], var99[:, None]),
                 np.maximum(level(q, b * FAR, levels), var99[:, None])]
    far = np.r_[np.zeros(1 + len(MID)), np.ones(len(FAR))]
    x = np.stack([np.ones_like(loss), np.broadcast_to(far / .01, loss.shape), (np.arange(loss.shape[1]) > 0) / .025
                  * np.ones_like(loss), np.maximum(loss - var975[:, None], 0) / (.025 * (es975 - var975))[:, None]], 2)
    return p, x


@partial(jax.jit, static_argnums=3)
def _solve(p, x, allowed, steps):
    """Cover's algorithm for the portfolio with the highest expected log growth, sped up with SQUAREM."""
    def improve(b):
        return b * jnp.einsum("nk,nkj->nj", p, x / jnp.einsum("nkj,nj->nk", x, b)[:, :, None])

    def step(b, _):
        b1 = improve(b)
        b2 = improve(b1)
        r, v = b1 - b, b2 - 2 * b1 + b
        a = -jnp.maximum(jnp.sqrt((r ** 2).sum(1) / jnp.maximum((v ** 2).sum(1), 1e-30)), 1.)[:, None]
        c = b - 2 * a * r + a * a * v
        c = improve(jnp.where((c >= 0).all(1, keepdims=True), c, b2))
        return c / c.sum(1, keepdims=True), None

    b = jnp.tile(allowed * jnp.array([.94, .02, .02, .02]), (len(p), 1))
    b = jax.lax.scan(step, b / b.sum(1, keepdims=True), None, length=steps)[0]
    ratio = jnp.einsum("nk,nkj->nj", p, x / jnp.einsum("nkj,nj->nk", x, b)[:, :, None])
    grow = (p * jnp.log(jnp.einsum("nkj,nj->nk", x, b))).sum(1)
    return b, grow, jnp.where(allowed > 0, ratio, 0).max(1) - 1


def best(q, var99, var975, es975, allowed=(1, 1, 1, 1), levels=LEVELS, steps=30, batch=20000):
    """Split of the money over cash and the tickets that grows fastest if the belief q is right.

    Returns the split, its expected log growth per day, and a certificate: no other split can do better than
    this growth plus the certificate (it is the duality gap)."""
    q, var99, var975, es975 = np.asarray(q, float), *(np.asarray(v, float) for v in (var99, var975, es975))
    out = []
    for i in range(0, len(q), batch):
        s = np.arange(i, i + batch) % len(q) if len(q) > batch else np.arange(len(q))    # same shape every time
        p, x = outcomes(q[s], var99[s], var975[s], es975[s], levels)
        out.append([np.asarray(a)[:len(q) - i] for a in _solve(p, x, jnp.asarray(allowed, float), steps)])
    return tuple(np.concatenate(a) for a in zip(*out))


def growth(bets, pay):
    """What one rupee became each day."""
    return (bets * pay).sum(1)


GRID = np.linspace(0, .5, 51)


def record_only(e, grid=GRID):
    """Log money of a bettor who picks each day's stake from the ticket's own past record. This is the GREE rule
    of Wang, Wang and Ziegel (E-backtesting, Management Science). e: what the ticket paid each day."""
    past = np.cumsum(np.log1p(grid * (np.asarray(e)[:, None] - 1)), 0)
    stake = np.r_[0, grid[past[:-1].argmax(1)]]
    return np.cumsum(np.log1p(stake * (e - 1)))


def repriced(past, var975, es975, pay, window=500, top=60, grid=GRID[::2]):
    """Daily growth under their second rule, GREL: price the last 500 losses at today's VaR and ES, and take the
    stake that would have done best. past: losses up to the day before the last one, oldest first."""
    past = np.r_[np.full(max(0, window + len(pay) - 1 - len(past)), np.nan), past][-(window + len(pay) - 1):]
    w = np.lib.stride_tricks.sliding_window_view(past, window)
    out = np.empty(len(pay))
    for i in range(0, len(pay), 4000):
        s = slice(i, i + 4000)
        known = np.isfinite(w[s]).sum(1)
        big = -np.partition(np.where(np.isfinite(w[s]), -w[s], np.inf), top, 1)[:, :top]
        e = np.maximum(np.where(np.isfinite(big), big, 0) - var975[s, None], 0) / (.025 * (es975 - var975))[s, None]
        quiet = (known - (e > 0).sum(1))[:, None] * np.log1p(-grid)
        score = np.where(e > 0, np.log1p(grid[:, None, None] * (e - 1)), 0).sum(2).T + quiet
        out[s] = 1 + np.where(known >= 100, grid[score.argmax(1)], 0) * (pay[s] - 1)
    return out


def split(*logs):
    """Log money of a rupee divided equally over several bettors who never share again."""
    a = np.stack(logs)
    m = a.max(0)
    return m + np.log(np.exp(a - m).mean(0))


def believer(growth):
    """Log money of a bettor who puts everything on one belief."""
    return np.cumsum(np.log(np.maximum(growth, 1e-300)))


def published(e, repriced):
    """Their GREM rule: half the money on GREE, half on GREL. The strongest of the three on the design data."""
    return split(record_only(e), believer(repriced))


def careful(growth, e, repriced):
    """Half the money follows a belief, half follows the published rule. If the belief is fooled the other half
    is still there, so this never has less than half of what the published rule has."""
    return split(believer(growth), published(e, repriced))


def play(rule, *x):
    """Bet with one rupee until it is worth 20 (a proof), then start again with a new rupee.

    Returns the log of the money after each day and a flag on the days a proof was completed."""
    n, i = len(x[0]), 0
    money, proof = np.empty(n), np.zeros(n, bool)
    while i < n:
        w = rule(*(v[i:] for v in x))
        hit = np.flatnonzero(w >= PROOF)
        j = i + hit[0] + 1 if len(hit) else n
        money[i:j] = w[:j - i]
        proof[j - 1] = len(hit) > 0
        i = j
    return money, proof


def red_zone(breaks, n=10, window=250):
    """Days on which the Basel count turns red: n breaks within one year. The count restarts after each."""
    out, seen = np.zeros(len(breaks), bool), []
    for t in np.flatnonzero(breaks):
        seen = [s for s in seen if t - s < window] + [t]
        if len(seen) >= n:
            out[t], seen = True, []
    return out


def kl(q, p=.01):
    """Evidence per day (nats) against a stated chance p when the true chance is q."""
    q = np.asarray(q, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(q > 0, q * np.log(np.where(q > 0, q, 1) / p), 0) + (1 - q) * np.log((1 - q) / (1 - p))
