"""Compare camera observation branches in identical geometry and at a common reference brightness."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
GAIN = HERE.parent / "north-star-photometric-gain-dev-v1"
NEW = ("adc14/raw","adc14/Photon","adc8/raw","adc8/Photon")
BASE = ("auto-F8/raw","auto-F8/Photon","auto-F8/known","auto-L/Photon","auto-L/known",
        "ideal-F8/Photon","ideal-L/Photon")


def read(path):
    return json.loads(path.read_text())


def interval(xs):
    arr=np.array(xs,float); n=len(arr)
    mean=arr.mean(); error=stats.t.ppf(.975,n-1)*arr.std(ddof=1)/np.sqrt(n)
    return dict(n=n,mean=float(mean),ci=[float(mean-error),float(mean+error)])


def analyze(folder,output):
    scored=sorted(folder.glob("*.json"))
    assert len(scored)==8
    results={};events={};time={k:[] for k in NEW[:2]};saturation={k:[] for k in ("adc14","adc8")}; rows={}
    coverage=dict(frames=0,windows=0,supported=0,points=0,adc_high=0)
    for path in scored:
        x=read(path);g=read(GAIN/"scores"/path.name)
        nstate,_,_,cue=x["row"]
        assert x["row"]==g["row"]
        wins=[w for w in x["windows"] if w["support"]]
        coverage["frames"]+=len(x["frames"]); coverage["windows"]+=len(x["windows"])
        coverage["supported"]+=len(wins);coverage["points"]+=sum(w["support"] for w in wins)
        coverage["adc_high"]+=sum(f["adc14"]["adc_high"] for f in x["frames"])
        for k in NEW+BASE:
            if k in NEW:
                tr=np.array([w["scores"][k] for w in wins])
                op=x["outputs"][k];q=np.array([r["psnr"] for r in op]); fired=[i for i,r in enumerate(op) if r["decision"]=="stop"]
            else:
                tr=np.array([g["windows"][w["first"]]["scores"][k] for w in wins])
                q=np.array(g["photo"][k],dtype=float)[:,:2]
                fired=[i for i,r in enumerate(g["events"][k]) if r["decision"]=="stop"]
            assert q.shape==(102,2) and np.isfinite(q).all()
            rows[nstate,cue,k]=np.r_[tr.mean(axis=0),q.mean(axis=0)]
            event=events.setdefault(k,dict(answered_stop=0,false_go_frames=0,first_stop={}))
            if cue=="stop":
                event["answered_stop"]+=int(bool(fired));event["first_stop"][nstate]=next(iter(fired),None)
            else:event["false_go_frames"]+=len(fired)
        for f in x["frames"]:
            time["adc14/raw"].append(f["adc14"]["tone_ms"]);time["adc14/Photon"].append(f["adc14"]["total_ms"])
            for k in saturation:saturation[k].append([f[k]["fraction_zero"],f[k]["fraction_clip"]])
    states=sorted({k[0] for k in rows})
    by={k:np.array([np.mean([rows[s,cue,k] for cue in ("go","stop")],axis=0) for s in states]) for k in NEW+BASE}
    metrics=("epe_px192","retention","psnr_full_db","psnr_crop_db")
    for k in ("adc14/Photon","adc8/Photon","adc14/raw"):
        for b in (*BASE, "adc8/Photon","adc14/raw"):
            if k==b:continue
            delta=(by[k]-by[b])*[-1,1,1,1]
            results[k+" vs "+b]={m:interval(delta[:,j]) for j,m in enumerate(metrics)}
    contrast=results["adc14/Photon vs auto-L/Photon"]
    limits=dict(zip(metrics,[.02,-.03,-.1,-.1],strict=True))
    record=dict(coverage=coverage, absolute={k:dict(zip(metrics,a.mean(axis=0))) for k,a in by.items()},
                contrasts=results, events=events,timing={k:{"p50":np.median(v),"p95":np.percentile(v,95)} for k,v in time.items()},
                output_endpoint_densities={k:dict(zip(("zero","at255"),np.mean(v,axis=0))) for k,v in saturation.items()},
                point_gate={m:contrast[m]["mean"]>=threshold for m,threshold in limits.items()},
                ci_gate={m:contrast[m]["ci"][0]>=threshold for m,threshold in limits.items()})
    output.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--scores",type=Path,default=HERE/"scores");ap.add_argument("--out",type=Path,default=HERE/"results.json")
    a=ap.parse_args();analyze(a.scores,a.out)
