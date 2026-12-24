"""docs/index.html, the page of the second study: complete, built from the stored results, and its JavaScript
inspector, room and gamblers do what the Python ones do."""
import base64
import json
import re
import shutil
import subprocess

import numpy as np
import pytest

from tailrisk import bets, exchange, lab, pipeline as pl, race, web

ROOT = pl.root()
NODE = shutil.which("node")
BROWSER = NODE and subprocess.run([NODE, "-e", "require('playwright')"], capture_output=True).returncode == 0
PACKED = {"days": "<u2", "a": "<u2", "b": "<u2", "m": "u1", "loss": "<f4", "var99": "<f4", "ai": "<f4",
          "published": "<f4", "q": "<f4"}
SETUP = """
const I = require(process.argv[1] + "/inspector.js"), M = require(process.argv[1] + "/models.js");
const d = JSON.parse(require("fs").readFileSync(0)), raw = s => Uint8Array.from(Buffer.from(s, "base64")).buffer;
const f32 = s => Array.from(new Float32Array(raw(s))), u16 = s => new Uint16Array(raw(s));
"""


def node(script, data):
    """Run a script with the page's own inspector.js (I) and models.js (M). `d` is the data."""
    out = subprocess.run([NODE, "-e", SETUP + script, str(ROOT / "web")], input=json.dumps(data), text=True,
                         capture_output=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def unpack(x, path=()):
    """The page's data as one flat dictionary, with packed numbers turned back into arrays."""
    if isinstance(x, dict):
        return {k: v for key, y in x.items() for k, v in unpack(y, path + (key,)).items()}
    if isinstance(x, list):
        return {k: v for key, y in enumerate(x) for k, v in unpack(y, path + (key,)).items()}
    kind = "<f4" if "returns" in path else PACKED.get(path[-1])
    return {path: np.frombuffer(base64.b64decode(x), kind) if isinstance(x, str) and kind else x}


@pytest.fixture(scope="module")
def page():
    return (ROOT / "docs" / "index.html").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def data():
    return web.data()


@pytest.fixture(scope="module")
def proofs():
    """Days on which the AI completed a proof on the Indian portfolios, from the stored results."""
    r = web.second("india_runs.parquet").query("inspector == 'AI' and proof")
    return {k: sorted(g["end"]) for k, g in r.groupby(["book", "model"])}


def test_page_is_up_to_date(page, data):
    """If this fails, run `tailrisk report`."""
    cut = lambda html: re.search(r'<script id="data"[^>]*>(.*?)</script>', html, re.S)[1]
    new = web.build()
    assert page.replace(cut(page), "") == new.replace(cut(new), "")
    old, now = unpack(json.loads(cut(page))), unpack(data)
    assert old.keys() == now.keys()
    for k, v in now.items():
        if isinstance(v, (float, np.ndarray)):
            np.testing.assert_allclose(old[k], v, rtol=1e-4, atol=1e-6, err_msg=str(k))
        else:
            assert old[k] == v, k


def test_page_is_one_complete_file(page):
    assert not re.search(r"\{\{\w+\}\}", page)
    assert not re.search(r'<(script|img|iframe)[^>]*\ssrc=|<link[^>]*stylesheet|@import|url\((?!"?data:)', page)


def test_network_of_the_first_test_years_is_not_on_the_page(data):
    """India is judged only by networks that were trained before the day they judge."""
    assert sorted(data["nets"]) == ["2020-01-01", "2023-01-01", "2026-01-01"]


@pytest.mark.skipif(not NODE, reason="needs Node.js")
def test_javascript_inspector_finds_the_same_proofs_on_the_same_days(data, proofs):
    got = node("""
        const all = u16(d.books.days), names = Object.keys(d.nets).sort(), nets = names.map(n => d.nets[n]), out = {};
        const from = names.map(n => (Date.parse(n) - Date.UTC(1990, 0, 1)) / 864e5);
        for (const [book, packed] of Object.entries(d.books.returns)) {
          const r = f32(packed), miss = all.length - r.length, first = d.books.first - miss, loss = r.map(x => -x);
          const belief = I.believe(r, nets, t => Math.max(0, from.filter(x => all[miss + t] >= x).length - 1));
          for (const [m, limits] of [["HS", M.history(loss, first)], ["EWMA", M.riskMetrics(loss, first)]])
            out[book + "|" + m] = I.inspect(r, limits, first, belief).proofs.map(i => all[d.books.first + i]);
        }
        console.log(JSON.stringify(out));""", data)
    assert len(got) == 16
    for k, days in got.items():
        assert days == list(web.since(proofs[tuple(k.split("|"))])), k


@pytest.mark.skipif(not NODE, reason="needs Node.js")
def test_javascript_bets_like_python():
    rng, n = np.random.default_rng(0), 400
    q = rng.uniform(.5, 2, n)[:, None] * lab.Student(4).isf(bets.LEVELS)
    v = rng.uniform(1.5, 3, n)
    lim = np.c_[v * rng.uniform(1.05, 1.4, n), v, v * rng.uniform(1.2, 1.7, n)]
    loss, g, hit = rng.standard_t(3, 200 + n), rng.normal(1.02, .05, n), rng.random(3000) < .05
    got = node("""
        const limits = d.lim.map(([var99, var975, es975]) => ({var99, var975, es975}));
        const pay = limits.map((m, i) => I.pays(d.loss[200 + i], m)), e = pay.map(p => p[3]);
        const n = I.repriced(d.loss, limits, e, 200);
        console.log(JSON.stringify({bets: limits.map((m, i) => I.best(d.q[i], m)), pay, n, ...I.play(d.g, e, n),
          chance: limits.map((m, i) => I.chance(d.q[i], m.var99)), kl: [.02, .05].map(x => I.kl(x)),
          red: I.redZone(d.hit)}));""",
               {"q": q.tolist(), "lim": lim.tolist(), "loss": loss.tolist(), "g": g.tolist(), "hit": hit.tolist()})
    pay = bets.payoff(loss[200:], *lim.T)
    new = bets.repriced(loss[:-1], lim[:, 1], lim[:, 2], pay[:, 3])
    money, proof = bets.play(bets.careful, g, pay[:, 3], new)
    np.testing.assert_allclose(got["bets"], bets.best(q, *lim.T)[0], atol=1e-6)
    np.testing.assert_allclose(got["chance"], bets.chance(q, lim[:, 0]))
    np.testing.assert_allclose(got["pay"], pay)
    np.testing.assert_allclose(got["n"], new)
    np.testing.assert_allclose(got["money"], money)
    np.testing.assert_allclose(got["kl"], bets.kl([.02, .05]))
    assert got["proofs"] == list(np.flatnonzero(proof)) and len(got["proofs"]) > 0
    assert got["red"] == list(np.flatnonzero(bets.red_zone(hit)))


@pytest.mark.skipif(not NODE, reason="needs Node.js")
def test_javascript_room_agrees_with_the_study(data):
    """Replay the page's 250 real days and compare limits and money with the stored room."""
    got = node("""
        const q = f32(d.room.q), loss = f32(d.room.loss), limits = [], shares = [];
        let w = Array(5).fill(.2);
        loss.forEach((l, t) => {
          const m = [...Array(5).keys()].map(i => q.slice((5 * t + i) * 3, (5 * t + i) * 3 + 3)), x = M.clear(w, m);
          limits.push(x); shares.push(w); w = M.settle(w, m.map(v => M.curve(x, v)), l > x);
        });
        console.log(JSON.stringify({limits, shares}));""", data)
    f = web.second("room_days.parquet").assign(book="S&P 500")
    room = exchange.trade(f, race.MEMBERS)
    np.testing.assert_allclose(got["limits"], room["var99"], rtol=1e-6)
    np.testing.assert_allclose(got["shares"], room[[f"share_{m}" for m in race.MEMBERS]], rtol=1e-4, atol=1e-7)


@pytest.mark.skipif(not NODE, reason="needs Node.js")
def test_right_models_on_the_page_are_rarely_accused(data):
    """The page promises that luck gets fewer than 1 in 20 to 20 rupees: gamblers, and the AI on simulated markets."""
    lucky, accused = node("""
        const names = Object.keys(d.nets).sort(), net = d.nets[names[names.length - 1]], warm = 800;
        const lucky = [1939, 1, 2, 3].map(s => M.gamblers(s, .01).filter(g => g.done > 0).length);
        let accused = 0;
        for (let s = 0; s < 200; s++) {
          const m = M.rightModel(s, warm + 250, d.right), b = I.believe(m.returns, [net], () => 0);
          accused += I.inspect(m.returns, m.limits.slice(warm), warm, b).proofs.length > 0;
        }
        console.log(JSON.stringify([lucky, accused]));""", data)
    assert np.mean(lucky) < 50 and accused <= 200 * .05


@pytest.fixture(scope="module")
def shown():
    out = subprocess.run([NODE, str(ROOT / "tests" / "page.js"), str(ROOT / "docs" / "index.html")], text=True,
                         capture_output=True, timeout=120)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.skipif(not BROWSER, reason="needs Node.js with Playwright")
def test_page_runs_on_every_screen_without_errors_or_downloads(shown):
    assert shown["errors"] == [] and shown["requests"] == [] and set(shown["overflow"]) == {0}


@pytest.mark.skipif(not BROWSER, reason="needs Node.js with Playwright")
def test_first_game_in_a_browser(shown):
    """Skips through the first piece of history and compares the four finishing days with the stored results."""
    s = web.second("stories.parquet").query("book == 'S&P 500' and start == '2007-03-01'")
    s = s[s["ai"].notna()].reset_index(drop=True)
    first = lambda hit: int(np.flatnonzero(hit)[0]) + 1
    days = [first(s["ai"] >= bets.PROOF - 1e-6), first(s["published"] >= bets.PROOF - 1e-6),
            first(bets.red_zone((s["loss"] > s["var99"]).to_numpy()))]
    assert shown["game"][0] == "Youno proof, ₹1.00 left"
    assert [int(re.search(r"day (\d+)$", x)[1]) for x in shown["game"][1:]] == days


@pytest.mark.skipif(not BROWSER, reason="needs Node.js with Playwright")
def test_counts_in_a_browser(shown, proofs):
    """The proofs written above the picture of all markets, and those of the workshop, for every choice."""
    want = web.second("world_summary.csv").set_index(["inspector", "model"])["proofs"]
    assert len(shown["tally"]) == 20
    for k, text in shown["tally"].items():
        assert int(re.search(r"(\d+) times$", text)[1]) == want[tuple(k.split("|"))], k
    assert len(shown["caught"]) == 16
    for k, n in shown["caught"].items():
        assert int(n) == len(proofs.get(tuple(k.split("|")), [])), k


@pytest.mark.skipif(not BROWSER, reason="needs Node.js with Playwright")
def test_own_model_in_a_browser(shown):
    """A limit that a third of all days break is caught at once. Unreadable data gets a plain answer."""
    few, bad = shown["own"]
    assert few == "I found 2 days. The AI needs at least 300."
    assert int(bad) > 5
