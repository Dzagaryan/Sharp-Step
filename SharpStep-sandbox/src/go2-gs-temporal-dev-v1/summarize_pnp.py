import json
from itertools import product
import numpy as np
from pnp_temporal import HERE
from summarize_temporal_photon import trajectory,KEYS,SIGN

def summarize(ms):
    previous=json.loads((HERE/"stage2-results.json").read_text())[str(ms)]
    other=json.loads((HERE/"stage2-results.json").read_text())['8']
    allrows=[json.loads((HERE/f"pnp-{k:02d}-{ms}ms.json").read_text()) for k in range(1,4)]
    per={}
    work={m:[] for m in ("P","PC")}
    stats={}
    for row in allrows:
        k=row["clip"];per[k]=dict(previous["per_route"][k])
        for m in ("P","PC"):
            per[k][m]=trajectory({"windows":row["quality"][m]},m);work[m].append(row["diagnostics"][m])
        per[k]["photon_GS8"]=other["per_route"][k]["photon"]
        per[k]["RGB_flow_GS8"]=other["per_route"][k]["rgb_flow"]
    for m,recs in work.items():
        events=[e for rec in recs for e in rec["events"] if not e.get("first_frame")]
        times=sum([q["times_ms"] for q in recs],[])
        angles=sum([q["rotation_error_deg"] for q in recs],[]);translations=sum([q["translation_error_m"] for q in recs],[])
        def quant(x,p):return float(np.quantile(x,p)) if len(x) else None
        stats[m]=dict(n_pairs=len(events),accepted=sum(int(e["accepted"]) for e in events),ransac_attempts=sum(int(e["ransac_attempt"]) for e in events),
             median_matched_points=float(np.median([e["n"] for e in events])),median_inliers=float(np.median([e["inliers"] for e in events])),
             median_seed_reproj_px=quant([e["seed_median_px"] for e in events if e.get("seed_median_px") is not None],.5),
             median_final_reproj_px=quant([e["final_median_px"] for e in events if e.get("final_median_px") is not None],.5),
             median_rotation_error_deg=quant(angles,.5),p90_rotation_error_deg=quant(angles,.9),
             median_translation_error_mm=1000*quant(translations,.5),p90_translation_error_mm=1000*quant(translations,.9),
             median_map_error_by_route=[q["map_error_median_px"] for q in recs],p90_map_error_by_route=[q["map_error_p90_px"] for q in recs],
             service_ms_p50=quant(times,.5),service_ms_p95=quant(times,.95))
    arr={m:np.array([[q[m][k] for k in KEYS] for q in per.values()]) for m in next(iter(per.values()))}
    means={m:dict(zip(KEYS,x.mean(0))) for m,x in arr.items()}
    pairs={}
    for m in ("P","PC"):
        for ref in ("photon","rgb_flow","photon_GS8","RGB_flow_GS8","P","C"):
            if m==ref:continue
            d=(arr[m]-arr[ref])*SIGN
            pairs[f"{m}_vs_{ref}"]={k:dict(mean=float(d[:,i].mean()),routes=d[:,i].tolist()) for i,k in enumerate(KEYS)}
    decision={}
    for m in ("P","PC"):
        def guards(ref):
            d=pairs[f"{m}_vs_{ref}"]
            return d["retention"]["mean"]>=-.03 and min(d["psnr_db"]["mean"],d["psnr_full"]["mean"])>=-.10
        d=pairs[f"{m}_vs_photon"]["epe_px192"];g=pairs[f"{m}_vs_rgb_flow"]["epe_px192"]
        feasible=d["mean"]>=.020 and sum(x>0 for x in d["routes"])>=2 and guards("photon")
        strong=g["mean"]>0 and sum(x>0 for x in g["routes"])>=2 and guards("rgb_flow")
        command=(pairs["PC_vs_P"]["epe_px192"]["mean"]>=.020 and guards("P")) if m=="PC" else None
        decision[m]={"generic_photon_gate":feasible,"strong_RGB_gate":strong,"short_vs_GS8_safe":guards("photon_GS8") and pairs[f"{m}_vs_photon_GS8"]["epe_px192"]["mean"]>=-.020,
           "architecture_eligible":feasible and strong,"command_specific":command}
    return dict(ms=ms,means=means,paired=pairs,per_route=per,technical=stats,decision=decision,
       mean_u8_difference_P_vs_PC_by_route=[r["mean_absolute_pixel_difference_P_vs_PC"] for r in allrows])


if __name__=="__main__":
    r={str(ms):summarize(ms) for ms in (2,8)}
    (HERE/"pnp-results.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    for k,v in r.items():
        print(k,v["decision"])
        for m in ("photon","rgb_flow","photon_GS8","P","PC"):
            print(m,v["means"][m])
        print(v["technical"])
