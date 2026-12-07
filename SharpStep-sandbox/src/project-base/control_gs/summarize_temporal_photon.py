"""Report the finite three-route optical headroom study; no confirmatory p-values."""
import argparse
from itertools import product
import json
import numpy as np
from temporal_photon_gs import OUT

KEYS=("epe_px192","retention","psnr_db","psnr_full","ssim")
SIGN=np.array([-1.,1.,1.,1.,1.])


def trajectory(record,method):
    a=[w["scores"][method] for w in record["windows"]]
    eligible=sum(v["near_sharp_eligible"] for v in a)
    return dict(epe_px192=sum(v["near_epe_sum"] for v in a)/eligible if eligible else None,
                retention=sum(v["near_tracked"] for v in a)/eligible if eligible else None,
                psnr_db=float(np.mean([v["psnr_db"] for v in a])),psnr_full=float(np.mean([v["psnr_full"] for v in a])),
                ssim=float(np.mean([v["ssim"] for v in a])),eligible=eligible,
                windows_with_support=sum(v["near_sharp_eligible"]>0 for v in a))


def analyze(ms,stage2):
    records=[json.loads((OUT/f"{k:02d}-{ms}ms.json").read_text()) for k in range(1,4)]
    if stage2:
        for k,r in enumerate(records,1):
            supplemental=json.loads((OUT/f"{k:02d}-{ms}ms-causal.json").read_text())
            r["times_ms"].update(supplemental["times_ms"])
            for w,v in zip(r["windows"],supplemental["windows"],strict=True):
                assert w["first"]==v["first"] and w["visible"]==v["visible"]
                w["scores"].update(v["scores"])
    methods=sorted(records[0]["windows"][0]["scores"])
    per={r["clip"]:{m:trajectory(r,m) for m in methods} for r in records}
    a={m:np.array([[v[m][key] if v[m][key] is not None else np.nan for key in KEYS] for v in per.values()]) for m in methods}
    raw={m:dict(zip(KEYS,np.nanmean(v,axis=0))) for m,v in a.items()}
    draws=np.array(list(product(range(3),repeat=3)))
    comps={}
    for m in methods:
        for b in (["photon","rgb_flow","S"] if stage2 else ["photon","rgb_flow"]):
            if m==b:continue
            delta=(a[m]-a[b])*SIGN
            B=np.nanmean(delta[draws],axis=1)
            comp={k:{"improvement":float(np.nanmean(delta[:,i])),"route_differences":delta[:,i].tolist(),
                  "descriptive_percentile_range":np.nanpercentile(B[:,i],[2.5,97.5]).tolist()} for i,k in enumerate(KEYS)}
            comps[f"{m}_vs_{b}"]=comp
    t={}
    for key in records[0]["times_ms"]:
        times=np.concatenate([r["times_ms"][key] for r in records])
        t[key]={"n":len(times),"p50_ms":float(np.median(times)),"p95_ms":float(np.quantile(times,.95))}
    support=sum(v["photon"]["eligible"] for v in per.values())
    c=comps["oracle2_vs_photon"];e=c["epe_px192"];
    go=bool(sum(x>0 for x in e["route_differences"])>=2 and e["improvement"]>=.020 and
         c["retention"]["improvement"]>=-.03 and min(c["psnr_db"]["improvement"],c["psnr_full"]["improvement"])>=-.10)
    return dict(ms=ms,near_eligible=support,support_per_seed=[v["photon"]["eligible"] for v in per.values()],
                means=raw,paired=comps,per_route=per,cpu=t,oracle_meets_trigger=go,
                stage2_go=bool(go and ms==2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stage2",action="store_true");args=p.parse_args()
    both={str(ms):analyze(ms,args.stage2) for ms in (2,8)}
    (OUT/("stage2-results.json" if args.stage2 else "stage1-results.json")).write_text(json.dumps(both,allow_nan=False,indent=2)+"\n")
