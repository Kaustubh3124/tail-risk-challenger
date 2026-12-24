"""docs/first/index.html, the page of the first study: built from the stored results, complete, and its JavaScript
agrees with the Python code."""
import base64
import json
import re
import shutil
import subprocess

import numpy as np
import pytest

from tailrisk import backtest as bt, evaluate, pipeline as pl, web_first as web

ROOT = pl.root()
STD, ML = pl.CHAMPION, pl.CANDIDATE
NODE = shutil.which("node")
BROWSER = NODE and subprocess.run([NODE, "-e", "require('playwright')"], capture_output=True).returncode == 0


@pytest.fixture(scope="module")
def page():
    return (ROOT / "docs" / "first" / "index.html").read_text(encoding="utf-8")


def split(html):
    """The page without its data, the dates, and the data as arrays."""
    data = re.search(r'<script id="data"[^>]*>(.*?)</script>', html, re.S)[1]
    d = json.loads(data)
    arrays = {(b, k): np.frombuffer(base64.b64decode(v), "<f4") for b, x in d["books"].items() for k, v in x.items()}
    arrays |= {k: np.frombuffer(base64.b64decode(v), "<f8") for k, v in d["lead"].items()}
    return html.replace(data, ""), d["dates"], arrays


def t_stat(d):
    return bt.diebold_mariano(d, np.zeros(len(d)))[1]


def test_page_is_up_to_date(page, ev, rob):
    """If this fails, run `tailrisk report`."""
    (html, dates, old), (html2, dates2, new) = split(page), split(web.build(ev, rob))
    assert html == html2 and dates == dates2 and old.keys() == new.keys()
    for k in new:
        np.testing.assert_allclose(old[k], new[k], rtol=1e-4, atol=1e-6, err_msg=str(k))


def test_page_is_one_complete_file(page):
    assert not re.search(r"\{\{\w+\}\}", page)
    assert not re.search(r'<(script|img|iframe)[^>]*\ssrc=|<link[^>]*stylesheet|@import|url\((?!"?data:)', page)


def test_the_headline(page, ev):
    """Four days, and not three, turn the win into a result that luck could explain."""
    x = ev["holdout"]["rows"].pivot_table(index="next_date", columns="model", values="fz", aggfunc="mean")
    lead = (x[STD + "+CP"] - x[ML]).to_numpy()
    without = lambda k: np.delete(lead, np.argsort(lead)[len(lead) - k:])
    assert t_stat(without(3)) > evaluate.CRITICAL > t_stat(without(4))
    assert f"Take away 4 days out of {len(lead):,} and the win is gone" in page


def test_counts_in_the_table(page, ev):
    x = ev["holdout"]["rows"]
    rows = re.findall(r"<tr><th scope=row>.*?</th><td>(\d+)</td>", page)
    assert rows == [str(int((x[x.model == m].next_ret < -x[x.model == m].var99).sum())) for m in web.MODELS]


def test_points_are_the_quantile_loss(ev):
    """The game's score ranks forecasts exactly as the 99% quantile loss does."""
    g = ev["holdout"]["rows"].query("model == @ML and book == 'Momentum'")
    gap = web.points(g.loss, g.var99) - bt.pinball(g.next_ret, g.var99, 0.01)
    np.testing.assert_allclose(gap, 0.01 * g.loss, atol=1e-12)


def test_the_models_are_level_on_the_games_score(ev):
    """The page says so under "My call"."""
    assert abs(evaluate.compare(ev["holdout"]["rows"], ML, STD, "pin99")["t"]) < 0.5


@pytest.mark.skipif(not NODE, reason="needs Node.js")
def test_javascript_scores_like_python(ev):
    rng = np.random.default_rng(0)
    loss, limit = rng.normal(0, 2, 400), rng.uniform(0.3, 8, 400)
    lead = evaluate.leads(ev["holdout"]["rows"])["fair"].to_numpy()
    js = """const S = require(process.argv[1]), d = JSON.parse(require("fs").readFileSync(0));
        console.log(JSON.stringify([d.loss.map((l, i) => S.points(l, d.limit[i])), S.dm(d.lead), S.best(d.lead, 4),
                                    [...Array(20).keys()].map(S.zone)]))"""
    out = subprocess.run([NODE, "-e", js, str(ROOT / "web" / "first" / "score.js")], text=True, capture_output=True, check=True,
                         input=json.dumps({"loss": loss.tolist(), "limit": limit.tolist(), "lead": lead.tolist()}))
    points, dm, best, zones = json.loads(out.stdout)
    np.testing.assert_allclose(points, web.points(loss, limit))
    assert np.isclose(dm, t_stat(lead)) and set(best) == set(np.argsort(lead)[-4:])
    assert zones == [bt.zone(n) for n in range(20)]


@pytest.mark.skipif(not BROWSER, reason="needs Node.js with Playwright")
def test_the_page_in_a_browser(ev):
    """Plays the first year without touching the limit, then flips every switch."""
    out = subprocess.run([NODE, str(ROOT / "tests" / "first_page.js"), str(ROOT / "docs" / "first" / "index.html")],
                         text=True, capture_output=True, check=True, timeout=120)
    got = json.loads(out.stdout)
    assert got["errors"] == [] and got["requests"] == [] and got["overflow"] == [0, 0]

    g = ev["scored"].query("book == 'Momentum'").pivot(index="next_date", columns="model", values="var99") * 100
    loss = ev["scored"].query("book == 'Momentum' and model == @STD").set_index("next_date").loss * 100
    k = g.index.get_loc("2023-09-05")
    year = slice(k, k + web.YEAR)
    limits = [g[STD].iloc[k - 1], g[STD].iloc[year], g[ML].iloc[year]]
    assert got["points"] == [f"{web.points(loss.iloc[year], v).sum():.1f}" for v in limits]
    assert [int(x.split()[0]) for x in got["breaks"]] == [int((loss.iloc[year] > v).sum()) for v in limits]

    lead = evaluate.leads(ev["holdout"]["rows"])
    fair, real = lead["fair"], lead["real"]
    want = [fair, fair.drop(fair.nlargest(4).index), fair.loc["2024":], real]
    assert got["switches"] == [f"{t_stat(d):.2f}" for d in want]
