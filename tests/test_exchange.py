"""The room's promises: its limit has a 1% chance by its own reckoning, and nobody inside can get rich against it."""
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from tailrisk import exchange

MEMBERS = ["a", "b", "c", "d"]


def hostile_market(days=1500, seed=0):
    """Members with erratic opinions and a market that is not even random: it breaks limits in long streaks."""
    rng = np.random.default_rng(seed)
    v975 = np.exp(rng.normal(0, .5, (days, 4)))
    v99 = v975 * rng.uniform(1.02, 2, (days, 4))
    es = v975 * rng.uniform(1.3, 3, (days, 4))
    loss = np.where((np.arange(days) // 40) % 3 == 0, v99.max(1) * 1.5, v975.min(1) * .5)
    d = pd.date_range("2000-01-03", periods=days)
    return pd.concat([pd.DataFrame({"next_date": d, "book": "x", "model": m, "var975": v975[:, i], "var99": v99[:, i],
                                    "es975": es[:, i], "loss": loss}) for i, m in enumerate(MEMBERS)])


def test_curve_repeats_the_three_reported_numbers():
    q = jnp.array([1., 1.3, 1.6])
    assert float(exchange.curve(1., q)) == pytest.approx(.025) and float(exchange.curve(1.3, q)) == pytest.approx(.01)
    x = np.linspace(1, 40, 400001)
    area = np.trapezoid(np.asarray(exchange.curve(x, q)), x)
    assert area == pytest.approx(.025 * .6, rel=1e-3) and float(exchange.beyond(1., q)) == pytest.approx(area, rel=1e-3)


@pytest.mark.parametrize("seed", range(5))
def test_nobody_gets_more_than_the_room_holds(seed):
    """Replay every member's bets against the room's limit with a separate bookkeeper."""
    f = hostile_market(seed=seed)
    room = exchange.trade(f, MEMBERS).set_index("next_date")
    richest = 0
    for m in MEMBERS:
        g = f[f["model"] == m].set_index("next_date").loc[room.index]
        p = np.asarray(exchange.curve(room["var99"].to_numpy(), jnp.asarray(g[["var975", "var99", "es975"]].to_numpy())))
        money = np.cumprod(np.where(room["loss"] > room["var99"], p / .01, (1 - p) / .99))
        assert np.allclose(money[:-1], 4 * room[f"share_{m}"].to_numpy()[1:], rtol=1e-6)
        richest = max(richest, money.max())
    assert richest <= 4 * (1 + 1e-9)


def test_room_is_never_outside_its_members_opinions():
    f = hostile_market()
    room = exchange.trade(f, MEMBERS)
    wide = f.pivot(index="next_date", columns="model", values="var99")
    assert (room["var99"].to_numpy() >= wide.min(axis=1).to_numpy() - 1e-9).all()
    assert (room["var99"].to_numpy() <= wide.max(axis=1).to_numpy() + 1e-9).all()
    assert np.allclose(room.filter(like="share_").sum(axis=1), 1)
