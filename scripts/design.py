"""Design-period experiments. Data after 2021-12-31 is never loaded here."""
import itertools, sys, time
from pathlib import Path
import numpy as np, pandas as pd, yaml
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from tailrisk import backtest as bt, benchmarks, books, challengers as ch, conformal, features as F
cfg = yaml.safe_load(open(ROOT / "config.yaml"))
B = books.build(cfg, ROOT, end="2021-12-31")
mkt = F.market_features(B["stocks"], B["liq"], B["index"])
S = cfg["periods"]["design_start"]
sr = benchmarks.champion_sigma(B["random"], cfg, "2019-01-01", refit=63, min_obs=120)
sd = benchmarks.champion_sigma(B["desks"], cfg, S)
tr, te = F.panel(B["random"], sr, mkt, B["index"]), F.panel(B["desks"], sd, mkt, B["index"])
out = te[["date", "book", "next_date", "next_ret"]].dropna(subset=["next_ret"])
g, n = cfg["gbm"], cfg["nn"]
GRID = {
    "gbm": {f"gbm L{l} m{m}": ("gbm", {**g, "num_leaves": l, "min_child_samples": m})
            for l, m in [(2, 1000), (4, 1000), (8, 1000), (4, 4000)]},
    "nn": {f"nn h{h} wd{w}": ("nn", {**n, "hidden": h, "weight_decay": w, "seeds": 3})
           for h, w in [(4, 1e-2), (8, 1e-2), (16, 1e-2), (8, 1e-1)]},
}
S = pd.Timestamp(S)
cache = ROOT / "output" / "design"; cache.mkdir(parents=True, exist_ok=True)
if len(sys.argv) > 1:                         # fit one family: bench | gbm | nn
    k, t = sys.argv[1], time.time()
    f = benchmarks.run(B["desks"], cfg, S, 2) if k == "bench" else ch.walk_forward(tr, te, cfg, S, GRID[k], jobs=2)
    f.to_parquet(cache / f"{k}.parquet"); print(k, round(time.time() - t), "s"); sys.exit()
fc = pd.concat([pd.read_parquet(f) for f in sorted(cache.glob("*.parquet"))])
fc = fc.merge(out, on=["date", "book"]); fc = fc[fc.next_date >= S].dropna(); fc["loss"] = -fc.next_ret
common = fc.groupby(["date", "book"]).model.nunique(); common = common[common == fc.model.nunique()].index
fc = fc.set_index(["date", "book"]).loc[common].reset_index()
def score(f):
    f = f.assign(fz=bt.fz_loss(f.next_ret, f.var975, f.es975, .025), b99=f.loss > f.var99, b975=f.loss > f.var975)
    f["year"] = f.next_date.dt.year
    r = f.groupby("model").agg(fz=("fz", "mean"), b99=("b99", "mean"), b975=("b975", "mean"), var99=("var99", "mean"))
    return r.join(f.pivot_table(index="model", columns="year", values="fz")).sort_values("fz")
print(score(fc).round(4).to_string())
for gm in (.02, .05, .1):
    print("conformal gamma", gm); print(score(conformal.apply(fc[fc.model.isin(["GJR-FHS", "gbm L4 m1000", "nn h8 wd0.01"])], gm)).round(4).to_string())
