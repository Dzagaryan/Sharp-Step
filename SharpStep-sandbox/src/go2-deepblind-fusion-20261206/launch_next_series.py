"""Start the third search only after the actual second validation matrix is complete and the target needs further work."""
import json
from pathlib import Path
import numpy as np
from study_data import HERE,ARMS,save_json
from screen import SEEDS
from selection import improvements
from optical_fusion import NAMES2

def decision():
    matrix={}
    for name in NAMES2:
        matrix[name]={}
        for arm in ARMS:
            p=HERE/"round2/fits"/f"{name}-{arm}-{SEEDS[0]}"/"done.json"
            if not p.exists():raise RuntimeError(f"Incomplete second-series validation file {p}")
            matrix[name][arm]=json.loads(p.read_text())["best"]
    best_rgb=min(m["rgb"] for m in matrix.values())
    rows=[dict(arch=a,relative_to_best_rgb=100*(1-v["full"]/best_rgb),increments=improvements(v)) for a,v in matrix.items()]
    candidate=[r["arch"] for r in rows if r["relative_to_best_rgb"]>=30 and min(r["increments"])>=10]
    record=dict(reason="all 20 second-series mechanisms have finished their first validation seed",best_rgb=best_rgb,
                candidates_meeting_all_targets=candidate,measurements=rows)
    save_json(HERE/"round3/search-decision.json",record)
    return not candidate
if __name__=="__main__":
    import sys
    raise SystemExit(0 if decision() else 3)
