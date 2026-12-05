"""Leave out each whole initial state and recompute pooled frame-age and window effects."""
from itertools import combinations
from pathlib import Path
from statistics import mean
import json
import math

root=Path(__file__).resolve().parent
arms=json.loads((root/"design.json").read_text())["arms"]
rows=[json.loads(p.read_text()) for p in (root/"scores-live").glob("*.json")]
primary=root.parent/"north-star-window-live-v1"
prior=[json.loads(p.read_text()) for p in (primary/"scores-live").glob("*.json")]
seeds=sorted(set(x["route"] for x in rows))
def measure(items):
    times=sorted(float("inf") if t is None else t for r in items for t in r["planned_ms"])
    return dict(p95=times[math.ceil(.95*len(times))-1],epe=mean(r["quality"]["scores"]["available"]["epe"] for r in items if r["quality"]["eligible"]))

def diff(items,a,b,group):
    def run(tag):
        return measure([r for r in items if r["arm"]==tag and r["kind"]=="stop" and r["route"] in group])
    x,y=run(a),run(b)
    return dict(p95_gain_ms=y["p95"]-x["p95"],epe_gain_px=y["epe"]-x["epe"])
pairs={}
for a,b in (("B","FP"),("B","S"),("BP","B"),("BP","FP"),("P","S"),("FP","S")):
    pairs[a+"/"+b]=[dict(retained=list(sub),**diff(rows,a,b,sub)) for n in (1,2,3) for sub in combinations(seeds,n)]
res=dict(initial_states=seeds,prospective_repeats=3,pairs=pairs,
    same_S_and_P_previous_randomized_block=diff(prior,"C","S",seeds),same_S_and_P_current_randomized_block=diff(rows,"P","S",seeds),
    one_sided_exact_sign_minimum_p_for_three_independent_seeds=1/8,scope="Leave-one-state and single-state summaries are sensitivity analyses. They are not 95% bounds.")
(root/"route-sensitivity.json").write_text(json.dumps(res,indent=2)+"\n")
for k in ("B/FP","B/S","BP/FP"):
    print(k,[(round(t["p95_gain_ms"],3),round(t["epe_gain_px"],6)) for t in pairs[k] if len(t["retained"])==2])
