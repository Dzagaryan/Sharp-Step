"""Conditional remaining frame time if one measured cost vanished."""
import json
from pathlib import Path
import sys
import numpy as np

root=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root
design=json.loads((root/"design.json").read_text())
scenarios={"observed":[], "instant_integration":["final_to_linear"], "instant_noise":["linear_to_raw"],
           "instant_restore":["raw_to_enhanced"], "instant_detection_publish":["enhanced_to_decision","decision_to_publish"],
           "instant_integrate_and_noise":["final_to_linear","linear_to_raw"]}
observations={}
for arm in design["arms"]:
    observations[arm]={}
    for kind in ("stop","go","all"):
        stages=[json.loads((out/"scores"/("-".join(row)+".json")).read_text())["stages_ms"]
                for row in design["order"] if row[2]==arm and (kind=="all" or row[3]==kind)]
        observations[arm][kind]={}
        for name,parts in scenarios.items():
            values=[]
            for st in stages:
                t=np.array(st["final_to_publish"])
                for p in parts:
                    t-=st[p]
                assert (t>=-1e-7).all()
                values.extend(t.tolist())
            p50,p95=np.percentile(values,[50,95],method="inverted_cdf")
            observations[arm][kind][name]=dict(p50_ms=p50,p95_ms=p95,within6=sum(v<=6 for v in values),n=len(values))
(out/"stage-bound.json").write_text(json.dumps(observations,indent=1)+"\n")
