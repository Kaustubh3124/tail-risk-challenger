"""The test that matters most: forecasts must not change when the future is deleted."""
import numpy as np
import pandas as pd
import pytest

from tailrisk import pipeline as pl
from tailrisk import books

CUT = "2020-04-15"


@pytest.fixture(scope="module")
def two_runs():
    cfg = pl.config()
    cfg["training"]["n_portfolios"] = 12
    cfg["gbm"]["min_child_samples"] = 400
    cfg["nn"].update(seeds=1, epochs=60)
    return pl.forecasts(cfg, CUT), pl.forecasts(cfg, "2020-06-30")


def test_forecasts_do_not_depend_on_later_data(two_runs):
    a, b = (r.set_index(["model", "book", "date"])[["var99", "var975", "es975"]].sort_index() for r in two_runs)
    assert len(a) > 3000 and set(a.index.get_level_values(0)) == {"HS", "EWMA", "GARCH-t", "GJR-FHS", "GBM", "NN",
                                                                "GJR-FHS+CP", "GBM+CP", "NN+CP"}
    pd.testing.assert_frame_equal(a, b.loc[a.index], check_exact=False, rtol=1e-6)


def test_forecast_is_paired_with_the_next_session(two_runs):
    f = two_runs[0]
    _, _, idx, _ = books.load(pl.config(), pl.root(), CUT)
    g = f[(f.model == "HS") & (f.book == "Nifty 50")]
    assert (g.next_date > g.date).all()
    assert np.allclose(g.next_ret, idx["Nifty 50"].loc[g.next_date].to_numpy())


def test_order_of_risk_measures(two_runs):
    f = two_runs[1]
    assert (f.var975 > 0).all() and (f.var99 >= f.var975 - 1e-12).all() and (f.es975 >= f.var975 - 1e-12).all()


def test_books_use_lagged_signals():
    cfg = pl.config()
    ret, val, idx, sec = books.load(cfg, pl.root(), "2020-01-31")
    liq, mom = books.signals(ret, val, cfg)
    day = ret.index[-1]
    val2, ret2 = val.copy(), ret.copy()
    val2.loc[day] *= 100; ret2.loc[day] = 0.1
    liq2, mom2 = books.signals(ret2, val2, cfg)
    w, w2 = books.desk_weights(liq, mom, sec, day), books.desk_weights(liq2, mom2, sec, day)
    assert all(w[k].equals(w2[k]) for k in w)


def test_book_weights_add_up():
    cfg = pl.config()
    ret, val, idx, sec = books.load(cfg, pl.root(), "2020-01-31")
    liq, mom = books.signals(ret, val, cfg)
    w = books.desk_weights(liq, mom, sec, ret.index[-1])
    for k, v in w.items():
        assert v.sum() == pytest.approx(0.0 if "long-short" in k else 1.0, abs=1e-9)
