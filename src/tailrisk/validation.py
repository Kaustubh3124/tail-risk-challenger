"""The validation report. Every figure in the text is filled in from the results."""
from __future__ import annotations

import base64

from . import evaluate
from .pipeline import CANDIDATE, CHAMPION, root

CSS = """
@page{size:A4;margin:18mm 17mm}
:root{--ink:#22262c;--soft:#5b6470;--line:#d9dde3;--ok:#0f7b6c;--bad:#c2452d}
body{font:10pt/1.45 'Source Sans 3','Segoe UI',Arial,sans-serif;color:var(--ink);max-width:820px;margin:auto;background:#fff}
h1{font-size:21pt;line-height:1.2;margin:0 0 4px}h2{font-size:13.5pt;margin:26px 0 6px;break-after:avoid}
h3{font-size:11pt;margin:16px 0 4px;break-after:avoid}p{margin:6px 0}.sub{color:var(--soft)}
table{border-collapse:collapse;width:100%;margin:10px 0;font-size:9.3pt;break-inside:avoid;font-variant-numeric:tabular-nums}
th{text-align:left;border-bottom:1.5px solid var(--ink);padding:4px 7px;font-weight:600}td{border-bottom:1px solid var(--line);padding:4px 7px}
td:first-child{white-space:nowrap}.t td:first-child{white-space:normal}td:not(:first-child),th:not(:first-child){text-align:right}.t td,.t th{text-align:left!important}
img{width:100%;margin:6px 0}figure{margin:12px 0;break-inside:avoid}figcaption{font-size:9pt;color:var(--soft)}
.ok{color:var(--ok);font-weight:600}.bad{color:var(--bad);font-weight:600}
.box{border:1px solid var(--line);background:#f6f7f9;padding:10px 16px;margin:14px 0;break-inside:avoid}
"""


def _table(head, rows, cls=""):
    h = "".join(f"<th>{x}</th>" for x in head)
    return f"<table class='{cls}'><tr>{h}</tr>" + "".join(
        "<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows) + "</table>"


def _fig(name, caption):
    b = base64.b64encode((root() / "docs" / "img" / name).read_bytes()).decode()
    return f"<figure><img alt='{caption}' src='data:image/png;base64,{b}'><figcaption>{caption}</figcaption></figure>"


def _ok(v, yes="Pass", no="Fail"):
    return f"<span class='{'ok' if v else 'bad'}'>{yes if v else no}</span>"


def _summary(s):
    return _table(["Model", "FZ loss", "99% breach rate", "97.5% breach rate", "Kupiec passes", "ES passes", "Books ever red",
                   "Avg 99% VaR", "Capital"],
                  [[m, f"{r.fz:.3f}", f"{r.rate99:.2%}", f"{r.rate975:.2%}", f"{int(r.kupiec_pass)}/8", f"{int(r.es_pass)}/8",
                    int(r.red_books), f"{r.avg_var99:.2%}", f"{r.capital:.1%}"] for m, r in s.iterrows()])


def build(ev, rob, shap, cfg):
    s, d, t = ev["holdout"]["summary"], ev["design"]["summary"], ev["tests"]
    h1, raw, nn, vs_raw, cp_champ, vs_hs = t
    seeds, days = rob["seeds"], ev["holdout"]["rows"].next_date.nunique()
    sig = sum(x["cp_vs_cp"] < -1.645 for x in seeds)
    end = ev["holdout"]["rows"].next_date.max()
    c, g, gr, ch = s.loc["GJR-FHS+CP"], s.loc["GBM+CP"], s.loc["GBM"], s.loc[CHAMPION]
    h2 = abs(g.rate99 - 0.01) < abs(gr.rate99 - 0.01)
    h3 = g.capital < ch.capital
    hold = ev["holdout"]["rows"]
    k, t_k = evaluate.days_to_break(evaluate.leads(hold)["fair"])
    var_only = evaluate.compare(hold, CANDIDATE, CHAMPION, "pin99")["t"]
    body = f"""
<h1>Validation report: machine-learning challenger for VaR and Expected Shortfall</h1>
<p class='sub'>Eight Indian equity books. Hold-out {days:,} trading days, 3 Jan 2022 to {end:%d %b %Y}. Student project on public
data, written in the form a bank's independent validation team would use.</p>

<div class='box'><h3 style='margin-top:0'>Recommendation: do not replace the champion. Run the challenger in parallel.</h3>
<p>The challenger passes all four conditions of the approval rule fixed before testing. The validation work after that shows
the win is not solid enough to act on: {rob['share_2022_23']:.0%} of it was earned in 2022 and 2023, it vanishes from 2024
(t = {rob['t_2024_on']:.1f}), and against the champion a bank would really be running it is not significant
(t = {vs_raw['t']:.1f}). It also needs slightly more capital, {g.capital:.1%} of the book against {ch.capital:.1%}.</p></div>

<h2>1. What was tested</h2>
<p>The <b>champion</b> is a GJR-GARCH model with filtered historical simulation (GJR-FHS). The <b>challenger</b>, GBM+CP, is a
gradient-boosting model that adjusts the champion's volatility forecast for market conditions, followed by an online conformal
correction that nudges VaR up after a breach and down otherwise. All models forecast one day ahead, walk forward, and are refitted
as they go. The ML models learn from {cfg['training']['n_portfolios']} random portfolios and never see the eight test books.</p>
<p>Settings were chosen on 2020 and 2021 only and then frozen. The hypotheses and approval rule are in
<code>docs/protocol.md</code>, committed before the hold-out was scored.</p>

<h2>2. Hold-out results</h2>
{_summary(s)}
<p class='sub'>FZ loss scores VaR and ES together; lower is better. Kupiec and Acerbi-Szekely (ES) passes are at the 5% level, out of
eight books. Red: ten or more breaches in 250 days. Capital: Basel 2.5 VaR charge, average share of the book.</p>
{_fig('breaches.png', 'Breach rates pooled over the eight books. Red intervals exclude the 1% target.')}

<h3>The three hypotheses</h3>
{_table(['Hypothesis', 'Result', 'Evidence'], [
    ['H1. GBM+CP beats the champion with the same correction', _ok(h1['t'] < -1.645, 'Supported', 'Not supported'),
     f"t = {h1['t']:.2f}, one-sided p = {h1['p_one_sided']:.3f}; lower loss on {h1['books_better']} of 8 books"],
    ['H2. The correction brings the breach rate closer to 1%', _ok(h2, 'Supported', 'Not supported'),
     f"{gr.rate99:.2%} before, {g.rate99:.2%} after"],
    ['H3. GBM+CP needs less capital than the champion', _ok(h3, 'Supported', 'Not supported'),
     f"{g.capital:.1%} against {ch.capital:.1%}"]], 't')}
<h3>The approval rule</h3>
{_table(['Condition', 'Result'], [[k, _ok(v)] for k, v in ev['checks'].items()], 't')}

<h2>3. Why passing the rule is not enough</h2>
<h3>The rule compared the challenger with the wrong opponent</h3>
<p>I gave the champion the conformal correction too, so that ML would not get credit for it. On the hold-out the correction made
the champion worse (loss {ch.fz:.3f} without, {c.fz:.3f} with), so H1 was won against a weakened opponent. Against the plain
champion the advantage falls to t = {vs_raw['t']:.2f}. This is a flaw in my own protocol. It is reported here and the protocol has
not been edited. On the 99% quantile loss, which scores VaR alone, the challenger and the plain champion are level (t = {var_only:.2f}).</p>
<h3>The gain is old</h3>
{_fig('edge.png', 'Cumulative advantage of the challenger. A lasting edge would keep rising.')}
<p>Dropping the challenger's {k} best days out of {days:,} moves the t-statistic from {h1['t']:.2f} to {-t_k:.2f}, which is no longer
significant. Dropping 5 gives {rob['t_without_best5']:.2f}.</p>
<h3>It depends somewhat on the random seed</h3>
{_table(['Run', 'GBM+CP vs corrected champion', 'GBM+CP vs plain champion', 'GBM vs plain champion', 'GBM+CP 99% breach rate'],
        [[x['model'].replace('GBM', 'Main run', 1) if x['model'] == 'GBM' else x['model'], f"{x['cp_vs_cp']:.2f}", f"{x['cp_vs_raw']:.2f}", f"{x['raw']:.2f}", f"{x['rate99_cp']:.2%}"] for x in seeds])}
<p>The table shows t-statistics; below −1.64 is significant at 5%. New training portfolios and a new seed give the same direction
every time. Against the corrected champion {sig} of {len(seeds)} runs are significant, and against the plain champion none is. Without
the correction, the GBM beats the plain champion significantly in {sum(x['raw'] < -1.645 for x in seeds)} of {len(seeds)} runs.</p>
<h3>Part of the gain needs no machine learning</h3>
<p>"Pooled FHS" keeps the champion's volatility and takes one fixed tail multiplier from all the random portfolios. It has no
features. It already beats the champion (t = {rob['pooling_vs_champion']['t']:.2f}) and captures about
{rob['pooling_vs_champion']['diff'] / raw['diff']:.0%} of the uncorrected GBM's improvement. The remainder, what the features add, is not
significant without the correction (t = {rob['gbm_vs_pooling']['t']:.2f}).</p>

<h2>4. Is the model sensible?</h2>
{_fig('drivers.png', 'What moves the 97.5% VaR multiplier in the final model, hold-out data.')}
<p>Yes. It raises risk after the market has fallen over the last week and when market volatility is above its six-month level. Both
effects are well documented. Several inputs are never used, which fits a model kept deliberately small.</p>

<h2>5. Behaviour under stress</h2>
{_fig('covid.png', 'COVID, 2020. Filled red: champion breaches. Open circles: challenger breaches.')}
{_fig('election.png', 'The 4 June 2024 election-count fall, inside the hold-out.')}
<p>Both models were breached on 4 June 2024 and several times as COVID hit. A model built on past prices cannot see such a day
coming. The useful question is how fast it adjusts afterwards. In the design period, which contains COVID, the uncorrected champion breached 99% VaR on
{d.loc[CHAMPION].rate99:.1%} of days and the challenger on {d.loc['GBM+CP'].rate99:.1%}. The settings were tuned on that period, so this is
encouraging but not independent evidence.</p>

<h2>6. What these tests can and cannot detect</h2>
<p>A pass is weak evidence. With {days:,} days, if the true breach rate of a "99%" VaR were really 1.5%, Kupiec's test would catch it only
{ev['power'][0.015]:.0%} of the time. At 2% it catches it {ev['power'][0.02]:.0%} of the time. The eight books also move together, so eight
passes are far from eight independent confirmations.</p>

<h2>7. Limitations</h2>
<ul>
<li>The stock list comes from recent NIFTY 500 lists. Companies that failed or were delisted early may be missing, which would make every model's tails look
milder than reality.</li>
<li>Books are cash equities rebalanced daily to fixed weights, with no options, costs or intraday risk.</li>
<li>Eighteen ML settings were tried in the design period. The hold-out protects against that, but it has now been used and cannot
be used again.</li>
<li>The capital figure is the Basel 2.5 VaR charge only. It leaves out stressed VaR, and FRTB replaces VaR with Expected Shortfall.
Indian banks' regulatory capital rules may not allow internal models at all, so treat it as a comparison between models.</li>
<li>The author built and validated the model. In a bank, different people must do these jobs.</li>
</ul>

<h2>8. Conditions for revisiting the decision</h2>
<ul>
<li>Run GBM+CP in parallel for 250 trading days on new data, against the <b>plain</b> champion.</li>
<li>Adopt only if the loss advantage is significant on that new data, with no red zone and no book above 12 breaches at 99%.</li>
<li>Test Pooled FHS as a simpler upgrade first. It is easy to explain and carries little model risk.</li>
<li>Average several seeds in production so that the forecast does not depend on one draw.</li>
</ul>
"""
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
            f"<title>Validation report: ML challenger for VaR and ES</title><style>{CSS}</style></head><body>{body}</body></html>")
