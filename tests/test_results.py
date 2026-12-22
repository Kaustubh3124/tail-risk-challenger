"""The stored results: complete, and the decision logic does what the protocol says."""
import json

import numpy as np
import pandas as pd
import pytest

from tailrisk import cli, evaluate, pipeline as pl


@pytest.fixture(scope="module")
def ev():
    return cli.load_results()[0]


def test_every_model_is_scored_on_the_same_days(ev):
    n = ev["holdout"]["rows"].groupby(["model", "book"]).size()
    assert n.nunique() == 1 and len(n) == 9 * 8


def test_periods_do_not_overlap(ev):
    assert ev["design"]["rows"].next_date.max() < pd.Timestamp("2022-01-01") <= ev["holdout"]["rows"].next_date.min()


def test_breaches_recomputed_by_hand(ev):
    g = ev["holdout"]["rows"].query("model == 'GJR-FHS' and book == 'Nifty 50'")
    row = ev["holdout"]["books"].query("model == 'GJR-FHS' and book == 'Nifty 50'").iloc[0]
    assert row.breaches99 == int((g.next_ret < -g.var99).sum())


def test_decision_needs_every_condition(ev):
    b, h1 = ev["holdout"]["books"].copy(), ev["tests"][0]
    assert evaluate.decision(b, h1)[1]
    assert not evaluate.decision(b, {**h1, "p_one_sided": 0.2})[1]
    red = b.copy(); red.loc[red.model == pl.CANDIDATE, "zone"] = "red"
    assert not evaluate.decision(red, h1)[1]


def test_kupiec_power_rises_with_the_error(ev):
    p = list(ev["power"].values())
    assert p == sorted(p) and p[0] < 0.2 and p[-1] > 0.95


def test_robustness_file_matches_the_forecasts(ev):
    rob = json.loads((cli.RES / "robustness.json").read_text())
    main = next(s for s in rob["seeds"] if s["model"] == "GBM")
    assert np.isclose(main["cp_vs_cp"], ev["tests"][0]["t"]) and np.isclose(main["cp_vs_raw"], ev["tests"][3]["t"])
