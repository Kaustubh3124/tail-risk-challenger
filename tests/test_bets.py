"""The betting rules must be fair to a right model and optimal against a wrong one."""
import numpy as np
import pytest
from scipy import stats

from tailrisk import bets, lab


@pytest.fixture(scope="module")
def world():
    w = lab.Storms()
    loss, scale = w.simulate(np.random.default_rng(1), 250, 1250)
    return w, loss, scale


def test_tickets_cost_what_they_are_worth_if_the_model_is_right():
    for w, state in ((lab.Storms(), np.array([.5, 1., 4.])), (lab.Regimes(), np.array([-6., 0., 5.]))):
        p, x = bets.outcomes(w.quantiles(state, lab.FINE), *w.limits(state).T, levels=lab.FINE)
        assert np.allclose(p.sum(1), 1) and np.allclose(np.einsum("nk,nkj->nj", p, x), 1, atol=.004)


def test_a_right_model_is_rarely_accused(world):
    """250 markets, five years, and a bettor who knows no more than the model but bets anyway."""
    w, loss, scale = world
    wrong = np.random.default_rng(2).uniform(.6, 1.6, 250)           # everybody believes some wrong scale
    state, l = scale.T.reshape(-1), loss.T.reshape(-1)
    lim = w.limits(state).T
    b, _, _ = bets.best(w.quantiles(state * np.repeat(wrong, 1250), bets.LEVELS), *lim)
    pay = bets.payoff(l, *lim)
    accused = 0
    for i in range(250):
        s = slice(1250 * i, 1250 * (i + 1))
        new = bets.repriced(l[s][:-1], lim[1][s], lim[2][s], pay[s, 3])
        accused += (bets.careful(bets.growth(b[s], pay[s]), pay[s, 3], new) >= bets.PROOF).any()
    assert accused <= 250 * .05 + 3 * np.sqrt(250 * .05 * .95)


def test_no_other_split_of_the_money_grows_faster():
    rng, n = np.random.default_rng(0), 300
    t = lab.Student(4)
    q = rng.uniform(.5, 2, n)[:, None] * t.isf(bets.LEVELS)
    v975 = rng.uniform(1.5, 3, n)
    lim = v975 * rng.uniform(1.05, 1.4, n), v975, v975 * rng.uniform(1.2, 1.7, n)
    b, grow, gap = bets.best(q, *lim, steps=60)
    assert np.allclose(b.sum(1), 1) and (b >= 0).all() and gap.max() < 2e-3
    p, x = bets.outcomes(q, *lim)
    for other in rng.dirichlet([3, .3, .3, .3], (200, n)):
        assert ((p * np.log(np.einsum("nkj,nj->nk", x, .999 * other + .001 * b))).sum(1) <= grow + gap + 1e-9).all()


def test_evidence_is_how_often_plus_when():
    """Average evidence of someone who knows each day's chance = evidence in the average + information in the timing."""
    q = np.random.default_rng(3).beta(.4, 20, 100000)
    often, m = float(bets.kl(q.mean())), q.mean()
    when = np.mean(q * np.log(q / m) + (1 - q) * np.log((1 - q) / (1 - m)))
    assert bets.kl(q).mean() == pytest.approx(often + when, rel=1e-9) and when > 0


def test_speed_limits_quoted_in_the_paper():
    days = {q: np.log(20) / bets.kl(q) for q in (.015, .02, .03, .05)}
    assert [round(float(d)) for d in days.values()] == [2737, 765, 228, 73]


def test_every_proof_starts_again_with_one_rupee():
    g = np.where(np.arange(100) % 10 == 9, 30., .99)
    money, proof = bets.play(bets.believer, g)
    assert proof.sum() == 10 and (np.flatnonzero(proof) % 10 == 9).all()
    assert money[10] == pytest.approx(np.log(.99)) and money[proof].min() >= bets.PROOF


def test_half_the_money_is_safe_from_a_foolish_belief():
    rng = np.random.default_rng(4)
    e = np.where(rng.random(2000) < .03, 60., 0.)
    ruined, same = np.full(2000, 1e-6), np.ones(2000)
    assert (bets.careful(ruined, e, same) >= bets.published(e, same) - np.log(2) - 1e-9).all()


def test_stakes_ignore_the_day_they_are_placed_on():
    rng = np.random.default_rng(5)
    past, loss = stats.t.rvs(4, size=700, random_state=rng), stats.t.rvs(4, size=300, random_state=rng)
    v, es = np.full(300, 2.776), np.full(300, 3.99)           # nearly fair, so stakes are small
    stake = lambda l: 1 - bets.repriced(np.r_[past, l[:-1]], v, es, np.zeros(300))
    shock = loss.copy()
    shock[200:215] = 50.
    a, b = stake(loss), stake(shock)
    assert np.array_equal(a[:201], b[:201]) and b[215] > a[215]
    w = np.r_[past, loss][700 + 150 - 500:700 + 150]                 # one day worked out the slow way
    e = np.maximum(w - v[150], 0) / (.025 * (es[150] - v[150]))
    grid = bets.GRID[::2]
    assert a[150] == pytest.approx(grid[np.log1p(grid[:, None] * (e - 1)).sum(1).argmax()])


def test_red_zone_counts_ten_breaks_in_a_year():
    hit = np.zeros(1000, bool)
    hit[np.arange(10) * 27] = True                                   # 10 breaks in 244 days
    assert np.flatnonzero(bets.red_zone(hit)).tolist() == [243]
    hit[:] = False
    hit[np.arange(20) * 28] = True                                   # never 10 within 250 days
    assert not bets.red_zone(hit).any()
