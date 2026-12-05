"""Observed end of optical exposure to published complete RGB, beside the registered first native sample."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument("--out",type=Path,default=ROOT)
out=p.parse_args().out.resolve()
design=json.loads((ROOT/"design.json").read_text())
rows={}
for row in design["order"]:
    route,branch,arm,kind=row
    path=ROOT/"cases"/"-".join(row)/"vision/exposure-clock.npz"
    with np.load(path) as c:
        v=(c["published_host_s"]-c["close_observed_host_s"])*1000
        assert np.all(v>0) and len(v)==102
    rows[tuple(row)]=v
metrics={}
for arm in design["arms"]:
    metrics[arm]={}
    for kind in ["stop","go","all"]:
        vals=np.concatenate([v for k,v in rows.items() if k[2]==arm and (kind=="all" or k[3]==kind)])
        p50,p95=np.percentile(vals,[50,95],method="inverted_cdf")
        metrics[arm][kind]=dict(p50=p50,p95=p95,n=len(vals),within_6ms=int((vals<=6).sum()))
(out/"actual-close-age.json").write_text(json.dumps(metrics,indent=1)+"\n")
