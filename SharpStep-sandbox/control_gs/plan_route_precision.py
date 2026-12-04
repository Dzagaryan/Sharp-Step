"""Conditional planning estimates for a future eligible candidate, using whole-route variation."""
from pathlib import Path
import math
import numpy as np
from scipy.stats import chi2,norm
import json
from render import write_json

runs=Path(__file__).resolve().parents[1]/"runs"
visual=json.loads((runs/"north-star-live-confirm-v1/summary.json").read_text())
wall=json.loads((runs/"north-star-wall-clock-v1/photon-wall-results.json").read_text())["arms"]

def variation(values,margin):
    v=np.asarray(values)
    n=len(v)
    sd=float(np.std(v,ddof=1))
    upper=float(sd*np.sqrt((n-1)/chi2.ppf(.2,n-1)))
    critical=norm.ppf(1-.05/6)+norm.ppf(.80)
    return {"source_episodes":n,"observed_paired_sd":sd,"upper_80pct_sd_under_normal_approximation":upper,
            "practical_margin_above_threshold":margin,
            "approx_independent_episodes_80pct_power":math.ceil((critical*upper/margin)**2)}

def epe(arm):
    return np.array([r["live_camera"]["output"]["endpoint_px_at_192"] for r in visual['trials'] if r['arm']==arm])

def age(arm):
    rec=wall[arm]['by_seed']
    return np.array([v['native']['scheduled_center_to_applied_p95_ms'] for k,v in sorted(rec.items())])

q=variation(epe("fixed8-photon_s")-epe("motion_c-photon_c"),.010)
t=variation(age("fixed8-photon")-age("motion_c-photon_c"),5.)
write_json(runs/"north-star-autonomy-v1/precision-planning.json",{
   "scope":"Engineering planning only. Use only after a new candidate clears quality and latency gates on development. Assumed true EPE gain .030 versus acceptance .020 px; assumed true latency gain 10 versus 5 ms. The current candidate did not reach either target.",
   "family_assumption":"Bonferroni one-sided alpha .05/6, 80% power, upper 80% normal-theory SD bound using the 12 earlier routes.",
   "quality":q,"latency_pair_of_route_p95s":t,
   "latency_limitation":"This last calculation is a variation proxy. Final all-scheduled-frame p95 and comparator selection require a preregistered route-level simulation under the chosen phase/conditions.",
   "zero_failed_routes_for_95pct_success_lower_95":math.ceil(math.log(.05)/math.log(.95)),
   "zero_failed_routes_bonferroni_three":math.ceil(math.log(.05/3)/math.log(.95))})
