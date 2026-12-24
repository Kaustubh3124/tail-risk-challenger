"""tailrisk forecast   refit every model walk-forward (about 5 minutes on 4 cores)
tailrisk robustness   seeds, pooling ablation, SHAP (about 3 minutes)
tailrisk report       score the saved forecasts and write figures, tables, the report and the page (seconds)

Second study, betting against risk models:
tailrisk markets      download 36 other markets and run the conventional models on them
tailrisk race         every inspector against every model on every market
tailrisk lab          the same inspectors in two artificial worlds where the truth is known
tailrisk paper        numbers, figures and PDF of the paper (seconds; the PDF needs pdflatex)
"""
from __future__ import annotations

import argparse
import json
import warnings

import pandas as pd
from joblib import Parallel, delayed

from . import evaluate, pipeline as pl

RES = pl.root() / "results"


def forecast():
    warnings.filterwarnings("ignore")
    pl.forecasts(pl.config()).to_parquet(RES / "forecasts.parquet", index=False, compression="zstd")


def robustness():
    from . import robustness as rb
    cfg = pl.config()
    seeds = Parallel(n_jobs=3)(delayed(rb.seed_run)(s) for s in (1, 2, 3))
    pd.concat(seeds).drop(columns="model").to_parquet(RES / "seeds.parquet", index=False)
    _, train, desks = pl.inputs(cfg)
    pooled = rb.pooled_fhs(train, desks, cfg)
    pooled.to_parquet(RES / "pooled.parquet", index=False)
    shap, trees = rb.explain(train, desks, cfg)
    shap.to_csv(RES / "shap.csv")
    (RES / "trees.json").write_text(json.dumps(trees))
    out = rb.attack(pd.read_parquet(RES / "forecasts.parquet"), pooled, seeds, cfg)
    (RES / "robustness.json").write_text(json.dumps(out, indent=1))


def markets():
    from . import markets as m
    warnings.filterwarnings("ignore")
    m.main(pl.config())


def race():
    from . import race as r
    warnings.filterwarnings("ignore")
    r.main(pl.config())


def lab():
    from . import inspector, lab as l, markets as m
    ret = m.returns("1990-01-01")
    runs = l.run(inspector.panel(ret, {k: m.eligible(r) for k, r in ret.items()}))
    runs.to_parquet(RES / "second" / "lab_runs.parquet", index=False)
    l.table(runs).to_csv(RES / "second" / "lab.csv")


def paper():
    from . import paper as p
    p.build()


def load_results():
    ev = evaluate.evaluate(pd.read_parquet(RES / "forecasts.parquet"), pl.config())
    return ev, json.loads((RES / "robustness.json").read_text()), pd.read_csv(RES / "shap.csv", index_col=0)


def report():
    from . import charts, validation, web, web_first
    ev, rob, shap = load_results()
    charts.all_figures(ev, shap, pl.root() / "docs" / "img")
    ev["holdout"]["summary"].to_csv(RES / "holdout_summary.csv")
    ev["holdout"]["books"].to_csv(RES / "holdout_by_book.csv", index=False)
    ev["design"]["summary"].to_csv(RES / "design_summary.csv")
    (pl.root() / "docs" / "validation_report.html").write_text(validation.build(ev, rob, shap, pl.config()))
    (pl.root() / "docs" / "first").mkdir(exist_ok=True)
    (pl.root() / "docs" / "first" / "index.html").write_text(web_first.build(ev, rob), encoding="utf-8")
    (pl.root() / "docs" / "index.html").write_text(web.build(), encoding="utf-8")
    print(ev["holdout"]["summary"].round(4).to_string())
    print("\nApproval rule:", *[f"\n  {'pass' if v else 'FAIL'}  {k}" for k, v in ev["checks"].items()])


def main(argv=None):
    ap = argparse.ArgumentParser("tailrisk", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["forecast", "robustness", "report", "markets", "race", "lab", "paper"])
    globals()[ap.parse_args(argv).command]()


if __name__ == "__main__":
    main()
