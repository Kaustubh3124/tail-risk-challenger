import sys, json; from pathlib import Path
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R/"src"))
import pandas as pd
from tailrisk import robustness as rb, pipeline as pl
cfg=pl.config(); k=sys.argv[1]
if k=="seed": rb.seed_run(int(sys.argv[2])).to_parquet(R/f"output/seed{sys.argv[2]}.parquet")
else:
    _,tr,te=pl.inputs(cfg); rb.pooled_fhs(tr,te,cfg).to_parquet(R/"results/pooled.parquet",index=False)
    s,n=rb.explain(tr,te,cfg); s.to_csv(R/"results/shap.csv"); json.dump(n,open(R/"results/trees.json","w")); print(s.round(4)); print(n)
