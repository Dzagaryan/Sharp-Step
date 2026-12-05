"""Secondary diagnostic on all actually realized choices of the hero shutter."""
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ds=[json.loads(p.read_text()) for p in sorted((HERE/"image-scores").glob("*.json"))]
by={(c["route"],c["branch"],c["arm"]):c for c in ds}
pairs=sorted({(c["route"],c["branch"]) for c in ds})
rows=[]
for r,b in pairs:
    two,eight=[by[r,b,a] for a in ("S2","S8")]
    arms=[two,eight]
    rows.append(dict(route=r,branch=b,first_stop_frame_identical=two["first_frame"]==eight["first_frame"],
         event_min_ms=min(c["age_event_ms"] for c in arms),center_min_ms=min(c["age_center_ms"] for c in arms),
         two_minus_best_event=two["age_event_ms"]-min(c["age_event_ms"] for c in arms),
         two_minus_best_center=two["age_center_ms"]-min(c["age_center_ms"] for c in arms),
         best_epe=min(c["metrics"]["restored"]["epe"] for c in arms) if all(c["metrics"]["restored"]["eligible"] for c in arms) else None))
supported=[v for v in rows if v["best_epe"] is not None]
epe={}
for a in ("S2","S8","C"):
    data=[by[d["route"],d["branch"],a]["metrics"]["restored"] for d in supported]
    epe[a]=dict(eligible_clips=len(data),mean_clip_epe=float(np.mean([m["epe"] for m in data])),
          mean_clip_retention=float(np.mean([m["retention"] for m in data])))
opt=float(np.mean([d["best_epe"] for d in supported]))
diff={a:{b:epe[b]["mean_clip_epe"]-epe[a]["mean_clip_epe"] for b in epe} for a in epe}
# Without a measurable track in one condition, a hypothetical bounded error can range from 0 to the cap.
# These bounds give a sensitivity scenario, not a measured error on an undefined denominator.
limits={b:[(len(supported)*diff["C"][b]+sign*2*(len(rows)-len(supported)))/len(rows) for sign in (-1,1)] for b in ("S2","S8")}
out=dict(cases=len(rows),same_first_frame=sum(d["first_stop_frame_identical"] for d in rows),
        always_s2_attains_min_event=all(abs(d["two_minus_best_event"])<1e-8 for d in rows),
        always_s2_attains_min_center=all(abs(d["two_minus_best_center"])<1e-8 for d in rows),
        best_possible_event_p95=float(np.quantile([d["event_min_ms"] for d in rows],.95,method="inverted_cdf")),
        best_possible_center_p95=float(np.quantile([d["center_min_ms"] for d in rows],.95,method="inverted_cdf")),
        valid=len(supported),missing=[d for d in rows if d["best_epe"] is None],
        supported_epe=epe,oracle_epe=opt,oracle_improvement_over_s2=epe["S2"]["mean_clip_epe"]-opt,
        oracle_improvement_over_s8=epe["S8"]["mean_clip_epe"]-opt,
        supported_improvement=diff,full_assignment_difference_sensitivity=limits)
(HERE/"finite-bound.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
