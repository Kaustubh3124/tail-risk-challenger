"""The inspector must not see the future, and must not care about units."""
import numpy as np
import pandas as pd
import pytest

from tailrisk import inspector as ai, markets
from tailrisk.lab import Storms

QUICK = dict(steps=60, seeds=1, batch=512)
REFITS = ["2004-01-01", "2006-01-01"]


@pytest.fixture(scope="module")
def returns():
    loss, _ = Storms().simulate(np.random.default_rng(0), 4, 2200)
    days = pd.bdate_range("2000-01-03", periods=2200)
    return {f"m{i}": pd.Series(-loss[:, i] / 100, index=days) for i in range(4)}


def beliefs(returns):
    rows = ai.panel(returns, {k: markets.eligible(r) for k, r in returns.items()})
    return ai.walk_forward(rows, refits=REFITS, jobs=1, **QUICK)[:2]


def test_beliefs_do_not_depend_on_later_data(returns):
    full, tail = beliefs(returns)
    cut, tail_cut = beliefs({k: r[:"2007-03-30"] for k, r in returns.items()})
    a, b = (x.set_index(["book", "date"])["sigma"] for x in (cut, full))
    assert len(a) > 2500 and np.allclose(a, b.loc[a.index], rtol=1e-6) and np.allclose(tail, tail_cut, rtol=1e-6)


def test_doubling_every_return_doubles_the_belief(returns):
    a, tail = beliefs(returns)
    b, tail2 = beliefs({k: 2 * r for k, r in returns.items()})
    assert np.allclose(b["sigma"], 2 * a["sigma"], rtol=1e-3) and np.allclose(tail, tail2, rtol=1e-3)


def test_tail_multiples_and_limits_are_in_order(returns):
    b, tail = beliefs(returns)
    assert (np.diff(tail.to_numpy(), axis=1) > 0).all()
    lim = ai.limits(b, tail)
    assert (lim["var99"] > lim["var975"]).all() and (lim["es975"] > lim["var975"]).all() and (lim["var975"] > 0).all()


def test_pegged_and_rarely_quoted_markets_are_left_out():
    days = pd.bdate_range("2000-01-03", periods=1500)
    rng = np.random.default_rng(1)
    free = pd.Series(rng.normal(size=1500), index=days)
    assert markets.eligible(free)[-500:].all()
    assert not markets.eligible(free.where(rng.random(1500) > .3, 0.))[-500:].any()
    assert not markets.eligible(free[::3])[-200:].any()


def test_a_currency_that_loses_its_zeros_is_not_a_gain():
    """Venezuela, 4 October 2021: a million old bolivars became one new one."""
    price = pd.Series([4.1e-7, 4.0e-7, .24, .23], index=pd.bdate_range("2021-09-30", periods=4))
    assert np.allclose(markets.changes(price), [-.1 / 4.1, -.01 / .24])
