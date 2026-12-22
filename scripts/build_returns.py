"""Build data/returns.parquet from the index-factory repo's cleaned NSE panel.

Reuses that project's corporate-action handling, so splits, bonuses, demergers and bad bars are
already dealt with. Only needed if you want to rebuild the file; it is committed.

    python scripts/build_returns.py /path/to/index-factory
"""
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "src"))
from idxf import corpactions as ca  # noqa: E402
from idxf.data import load_market  # noqa: E402

d = root / "data"
m = load_market(d / "panel.parquet", d / "sectors.csv", data_dir=d)
acts = ca.load_ca(d / "corporate_actions.csv")
adj = ca.price_adjustment(m.close, ca.share_factors(acts, m.calendar, m.tickers),
                          ca.special_dividends(acts, m.calendar, m.tickers))
ret = ca.adjusted_returns(m.close, adj).where(m.traded)

# Tata Communications: surplus-land demerger (Hemisphere Properties), a value transfer, not a loss
ret.loc["2019-09-17", "TATACOMM"] = float("nan")

raw = pd.read_parquet(d / "panel.parquet")
idx = {t: raw[raw.ticker == t].set_index("date")["last"].reindex(m.calendar).ffill().pct_change()
       for t in ("NIFTY50-INDEX", "NIFTYBANK-INDEX")}

long = ret.rename_axis(index="date", columns="ticker").stack().rename("ret").to_frame()
long["value"] = m.value.rename_axis(index="date", columns="ticker").stack()
long = long.reset_index()
for t, s in idx.items():
    long = pd.concat([long, s.dropna().rename("ret").rename_axis("date").reset_index().assign(ticker=t, value=0.0)])
long = long.astype({"ret": "float32", "value": "float32"}).sort_values(["ticker", "date"])
out = Path(__file__).resolve().parents[1] / "data"
long.to_parquet(out / "returns.parquet", index=False, compression="zstd")
m.sectors.rename("sector").rename_axis("ticker").to_csv(out / "sectors.csv")
print(long.shape, long.date.min().date(), long.date.max().date())
