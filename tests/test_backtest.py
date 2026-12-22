"""Backtests checked against known answers and simulated truth."""
import numpy as np
import pytest
from scipy import stats

from tailrisk import backtest as bt
from tailrisk import conformal
from tailrisk.benchmarks import _t_tail, tail


def test_kupiec_matches_hand_calculation():
    b = np.zeros(1000, int); b[:20] = 1
    ll = lambda q: 20 * np.log(q) + 980 * np.log(1 - q)
    assert bt.kupiec(b, 0.01) == pytest.approx(stats.chi2.sf(-2 * (ll(0.01) - ll(0.02)), 1))
    b[10:] = 0
    assert bt.kupiec(b, 0.01) == pytest.approx(1.0)


def test_christoffersen_flags_clusters_not_count():
    spread, bunched = np.zeros(1000, int), np.zeros(1000, int)
    spread[50::100] = 1; bunched[500:510] = 1
    assert bt.kupiec(spread, 0.01) == bt.kupiec(bunched, 0.01) == pytest.approx(1.0)
    assert bt.christoffersen(spread, 0.01) > 0.5 and bt.christoffersen(bunched, 0.01) < 1e-6


def test_no_breaches_is_handled():
    assert 0 < bt.kupiec(np.zeros(500, int), 0.01) < 0.01
    assert np.isfinite(bt.christoffersen(np.zeros(500, int), 0.01))


def test_basel_zones_and_addon():
    assert [bt.zone(n) for n in (0, 4, 5, 9, 10)] == ["green", "green", "yellow", "yellow", "red"]
    assert [bt.basel_addon(n) for n in (4, 5, 9, 10, 30)] == [0, 0.40, 0.85, 1.0, 1.0]


def test_fz_loss_is_minimised_by_the_truth():
    r = np.random.default_rng(1).standard_normal(400_000)
    v = -stats.norm.ppf(0.025); e = stats.norm.pdf(v) / 0.025
    best = bt.fz_loss(r, v, e, 0.025).mean()
    for a, b in [(1.1, 1.1), (0.9, 0.9), (1.0, 1.15), (1.0, 0.87)]:
        assert bt.fz_loss(r, v * a, e * b, 0.025).mean() > best


def test_acerbi_szekely_accepts_truth_and_rejects_low_es():
    r = np.random.default_rng(2).standard_normal(1500)
    v = np.full(1500, 1.96); e = stats.norm.pdf(1.96) / 0.025 * np.ones(1500)
    assert bt.acerbi_szekely(r, v, e, 0.025)[1] > 0.05
    assert bt.acerbi_szekely(r, v * 0.75, e * 0.75, 0.025)[1] < 0.01


def test_diebold_mariano_sign():
    rng = np.random.default_rng(3); a = rng.normal(0, 1, 2000)
    m, t = bt.diebold_mariano(a, a + 0.2 + rng.normal(0, 1, 2000))
    assert m < 0 and t < -3


def test_student_t_tail_matches_simulation():
    x = np.random.default_rng(4).standard_t(5, 2_000_000) * np.sqrt(3 / 5)
    assert np.allclose(_t_tail(5), tail(x), rtol=0.01)


def test_capital_multiplier_reacts_to_breaches():
    cfg = {"base_multiplier": 3.0, "horizon_days": 10, "average_days": 60}
    var, b = np.full(600, 0.02), np.zeros(600, int)
    assert bt.capital(var, b, cfg)[-1] == pytest.approx(3 * 0.02 * np.sqrt(10))
    b[400:410] = 1
    assert bt.capital(var, b, cfg)[-1] == pytest.approx(4 * 0.02 * np.sqrt(10))


def test_conformal_repairs_a_badly_wrong_model():
    """VaR that is half the right size: the correction must bring breaches back near 1%."""
    r = np.random.default_rng(5).standard_normal(5000)
    var = np.full(5000, 2.326 / 2)
    c = conformal.track(var, -r, 0.01, 0.05)
    assert (-r > var).mean() > 0.10
    assert abs((-r > var * c)[1000:].mean() - 0.01) < 0.003


def test_conformal_uses_only_the_past():
    loss = np.random.default_rng(6).standard_normal(300)
    changed = loss.copy(); changed[200:] = 99
    a, b = (conformal.track(np.full(300, 2.0), x, 0.01, 0.05) for x in (loss, changed))
    assert np.array_equal(a[:201], b[:201]) and a[201] != b[201]
