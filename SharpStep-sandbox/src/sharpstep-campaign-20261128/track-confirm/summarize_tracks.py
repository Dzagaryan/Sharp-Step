"""Report paired track endpoint and retention contrasts with starts as independent units."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
def effect(diff):
    n=len(diff)
    avg=diff.mean()
    half=t.ppf(.975,n-1)*diff.std(ddof=1)/np.sqrt(n)
    return dict(value=float(avg),ci95=[float(avg-half),float(avg+half)],
                positive=int((diff>0).sum()),by_route=diff.tolist())


def summarize():
    design=json.loads((HERE.parent/"rgb-confirm/design.json").read_text())
    routes={}
    windows=visited=all_features=0
    sums={}
    for spec in design["clips"]:
        key=spec["clip_id"]
        rows=json.loads((HERE/"tracks"/f"{key}.json").read_text())["windows"]
        assert [r["start"] for r in rows]==[24,69,114]
        n=sum(r["visible"] for r in rows)
        initial=sum(r["detected"] for r in rows)
        assert n>0
        windows+=sum(r["visible"]>0 for r in rows)
        visited+=n
        all_features+=initial
        a={}
        for k in rows[0]["methods"]:
            sums[k]=sums.get(k,0)+sum(r["methods"][k]["held"] for r in rows)
            a[k]=dict(epe=sum(r["methods"][k]["epe_sum"] for r in rows)/n,
                      retention=100*sum(r["methods"][k]["held"] for r in rows)/n,
                      invalid=100*sum(r["methods"][k]["flow_invalid"] for r in rows)/n)
        routes[key]=dict(visible=n,initial=initial,methods=a)
    means={k:{m:float(np.mean([g["methods"][k][m] for g in routes.values()]))
              for m in ("epe","retention","invalid")} for k in a}
    contrasts={}
    for cand,ctrl in (("clean_c","raw"),("clean_c","clean_s4"),("clean_c","clean_blind"),
                      ("sharp","raw"),("sharp","photon"),("noisy_c","photon"),
                      ("noisy_c","noisy_blind"),("noisy_c","noisy_s4"),
                      ("noisy_c","noisy_raw"),("photon","noisy_raw")):
        gains={}
        for m in ("epe","retention","invalid"):
            d=np.array([g["methods"][cand][m]-g["methods"][ctrl][m] for g in routes.values()])
            gains[m]=effect(d if m=="retention" else -d)
        contrasts[cand+"-"+ctrl]=gains
    result=dict(eligible_windows=windows,planned_windows=45,visible=visited,initial=all_features,
                held_endpoint_by_method=sums,route_means=means,contrasts=contrasts,routes=routes)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    summarize()
