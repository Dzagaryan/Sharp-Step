"""Equal-route paired inference, including the predeclared alternate PSNR aggregation."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent


def pair(x,y):
    d=x-y
    h=t.ppf(.975,len(x)-1)*np.std(d,ddof=1)/np.sqrt(len(x))
    return dict(left=float(x.mean()),right=float(y.mean()),mean=float(d.mean()),ci95=[float(d.mean()-h),float(d.mean()+h)],
                positive=int(np.count_nonzero(d>0)),worst=float(d.min()),by_route=d.tolist())


def main(output_root=HERE,exclude=()):
    design=json.loads((HERE/"design.json").read_text())
    clips=[c for c in design["clips"] if c["clip_id"] not in exclude]
    result={"design_seed_order":[c["seed"] for c in clips],"domains":{}}
    def product(kind,clip):
        filename=clip["clip_id"]+".json"
        path=output_root/kind/filename
        return path if path.exists() else HERE/kind/filename
    data=[json.loads(product("scores",c).read_text()) for c in clips]
    assert all(len(rows)==30 for rows in data)
    for noisy,name in ((False,"clean"),(True,"noisy")):
        routes=[[r for r in rows if r["noisy"]==noisy] for rows in data]
        assert all([r["i"] for r in rows]==design["frame_ids"] for rows in routes)
        stats={}
        for method in routes[0][0]["metrics"]:
            summary={k:[] for k in ("psnr","ssim","crop8","pooled_psnr","sse")}
            zero=0
            enabled=0
            for rows in routes:
                metrics=[r["metrics"][method] for r in rows]
                for k in ("psnr","ssim","crop8"):
                    summary[k].append(np.mean([v[k] for v in metrics]))
                sse=sum(v["sse"] for v in metrics)
                summary["sse"].append(sse)
                summary["pooled_psnr"].append(10*np.log10(sum(v["n"] for v in metrics)*255**2/max(.25,sse)))
                zero+=sum(v["sse"]==0 for v in metrics)
                enabled+=sum(r["enabled"].get(method,False) for r in rows)
            stats[method]={k:np.asarray(v).tolist() for k,v in summary.items()}
            stats[method].update(enabled=enabled,exact_images=zero)
        controls=[("c","raw"),("c","s"),("c","s_gate4"),("c","blind"),("s","raw"),("blind","raw"),("c","photon")]
        if noisy:
            controls+=[("c_aware","photon"),("s_aware","photon"),("blind_aware","photon"),
                       ("c_aware","s_aware_gate4"),("c_aware","s_aware"),("c_aware","blind_aware"),("c_aware","c")]
        comparisons={f"{a}-{b}":{k:pair(np.array(stats[a][k]),np.array(stats[b][k]))
                                 for k in ("psnr","ssim","crop8","pooled_psnr")} for a,b in controls}
        result["domains"][name]=dict(routes=len(routes),frames=sum(map(len,routes)),history_valid=sum(r["history_valid"] for v in routes for r in v),
            scores=stats,comparisons=comparisons)
    geometry=[json.loads(product("geometry",c).read_text()) for c in clips]
    result["geometry"]={r["id"]:dict(min_object_clearance_m=min(r["min_clearance_m"]),outside_room_ticks=r["outside_room_ticks"]) for r in geometry}
    out = "sensitivity-excluding-invalid.json" if exclude else "results.json"
    (output_root/out).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
    repair=HERE/"clearance-repair"
    affected=json.loads((repair/"affected.json").read_text())
    for clip in affected:
        for kind in ("scores","geometry"):
            if not (repair/kind/(clip+".json")).is_file():
                raise RuntimeError(f"Missing repaired {kind} for clip {clip}")
    main(repair)
    main(exclude=affected)
