"""State-weighted paired metrics. Photos use all frames, while the final overlap stays secondary."""
from collections import defaultdict
import argparse
import csv
import json
import numpy as np
from pathlib import Path
from scipy.stats import t

HERE=Path(__file__).resolve().parent
ARMS=("F2","F8","S","S0","J","Sold","Pold")
POST=("raw","W","D","C","fieldS")
METHODS=[a+"/"+p for a in ARMS for p in POST]+["recordedS","S0/S0"]
SENSOR=[a+"/"+p for a in ("F2","F8","S","S0","Sold") for p in POST]+["recordedS","S0/S0"]
METRICS=("epe","retention","full_db","crop_db")
def state(k):return k.rsplit("-",1)[0] if k.startswith("dense") else k
def interval(x):
    x=[a for a in x if a is not None];n=len(x)
    if not n:return dict(n=0,mean=None,ci95=None)
    avg=float(np.mean(x))
    h=float(t.ppf(.975,n-1)*np.std(x,ddof=1)/np.sqrt(n)) if n>1 else None
    return dict(n=n,mean=avg,ci95=[avg-h,avg+h] if n>1 else None)
def avg(x):
    x=[a for a in x if a is not None]
    return float(np.mean(x)) if x else None


def assemble(cases,tail):
    lifted={};windows={};frame_table=[];cov={};ordered={};exact_gray=0
    for name,z in cases.items():
        assigned=[w for w in z["windows"] if w["tail"]==tail]
        windows[name]=assigned
        photos=z["frames"][-12:] if tail else z["frames"]
        c=dict(windows=len(assigned),supported=sum(w["eligible"]>0 for w in assigned),points=sum(w["eligible"] for w in assigned),frames=len(photos))
        cov[name]=c;exact_gray+=len(photos)*2
        ordered[name]={}
        for k in METHODS:
            track={metric:avg([w["metrics"][k][metric] for w in assigned]) for metric in METRICS[:2]}
            photo=np.array([f["full_crop"][f["lookup"][k]] for f in photos])
            ordered[name][k]=dict(**track,full_db=float(photo[:,0].mean()),crop_db=float(photo[:,1].mean()))
        for f in photos:
            frame_table.append(dict(route=name,frame=f["i"],**f["ms"]))
    clusters=sorted({state(k) for k in cases})
    for s in clusters:
        b=[v for k,v in ordered.items() if state(k)==s]
        lifted[s]={n:{k:avg([q[n][k] for q in b]) for k in METRICS} for n in METHODS}
    table={a:{k:interval([z[a][k] for z in lifted.values()]) for k in METRICS} for a in METHODS}
    valid=[n for n in SENSOR if table[n]["epe"]["mean"] is not None]
    top=min((table[n]["epe"]["mean"] for n in valid),default=None)
    leaders=[n for n in valid if table[n]["epe"]["mean"]==top]
    best=min(leaders,key=lambda n:(-table[n]["full_db"]["mean"],-table[n]["crop_db"]["mean"],-table[n]["retention"]["mean"],n),default=None)
    def contrast(a,b):
        out={}
        for k in METRICS:
            x=[]
            for z in lifted.values():
                aa,bb=z[a][k],z[b][k]
                if aa is not None and bb is not None:x.append((bb-aa) if k=="epe" else (aa-bb))
            out[k]=interval(x);out[k]["states"]=dict(zip((s for s in clusters if lifted[s][a][k] is not None and lifted[s][b][k] is not None),x,strict=True))
        return out
    pairs=[("J/D",b) for b in METHODS]
    for a in ARMS:
        for u,v in (("D","W"),("D","raw"),("C","raw"),("D","C")):pairs.append((a+"/"+u,a+"/"+v))
    for a,b in (("J","S"),("Pold","Sold")):
        for p in POST:pairs.append((a+"/"+p,b+"/"+p))
    effects={a+" vs "+b:contrast(a,b) for a,b in dict.fromkeys(pairs)}
    for a in ARMS:
        q=effects[a+"/C vs "+a+"/raw"]
        for k in ("epe","retention"):assert q[k]["mean"] in (None,0.) and all(x==0 for x in q[k]["states"].values())
    missing=[];win_count=sum(c["windows"] for c in cov.values())
    for name,ws in windows.items():
        for w in ws:
            if w["eligible"] and best:missing.append(w["metrics"][best]["epe"]-w["metrics"]["J/D"]["epe"])
    empty=win_count-len(missing)
    bounds=[(sum(missing)-2*empty)/win_count,(sum(missing)+2*empty)/win_count] if best else None
    return dict(clusters=clusters,coverage=cov,strongest=best,equal_epe_leaders=leaders,absolute=table,contrast=effects,
                by_branch=ordered,by_state=lifted,assigned_bounds=bounds,exact_gray_pairs=exact_gray),frame_table


def main():
    records={}
    for path in sorted((HERE/"scores").glob("*.json")):records[path.stem]=json.loads(path.read_text())
    confirm={k:v for k,v in records.items() if v["domain"]=="confirm"}
    dense={k:v for k,v in records.items() if v["domain"]=="dense"}
    assert len(confirm)==12 and len(dense)==9
    outcome={};fs=[]
    for label,group,tail in (("confirm_full",confirm,False),("dense_full",dense,False),("confirm_tail",confirm,True)):
        outcome[label],frames=assemble(group,tail)
        if not tail:fs.extend(frames)
    (HERE/"results.json").write_text(json.dumps(outcome,indent=1,allow_nan=False)+"\n")
    with (HERE/"per-frame.csv").open("w") as f:
        wr=csv.DictWriter(f,fieldnames=fs[0]);wr.writeheader();wr.writerows(fs)
    with (HERE/"per-window.csv").open("w") as f:
        wr=csv.writer(f);wr.writerow(["case","first","tail","eligible","method","epe","retention"])
        for n,z in records.items():
            for w in z["windows"]:
                for method,x in w["metrics"].items():wr.writerow([n,w["first"],w["tail"],w["eligible"],method,x["epe"],x["retention"]])

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,default=HERE);HERE=a.parse_args().out.resolve();main()
