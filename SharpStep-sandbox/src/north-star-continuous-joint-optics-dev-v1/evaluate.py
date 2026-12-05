"""Pair contrast within state and preserve incomplete tracking support in both domains."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t
import model as m

METRICS=("epe","retention","full_db","crop_db")
NO_COMMAND=("S/S","S0/S0","recordedS","F2/raw","F8/raw","F2/Wiener","F8/Wiener","F2/S","F8/S","S/Wiener","S/raw")
def mean(x):return float(np.mean(x)) if x else None
def ci(x):
    x=np.asarray([v for v in x if v is not None],dtype=float)
    if not len(x):return dict(n=0,mean=None,ci95=None,raw=[])
    avg=float(x.mean());h=float(x.std(ddof=1)*t.ppf(.975,len(x)-1)/np.sqrt(len(x))) if len(x)>1 else None
    return dict(n=len(x),mean=avg,ci95=([avg-h,avg+h] if h is not None else None),raw=x.tolist())
def group(case):return case.rsplit("-",1)[0] if case.startswith("dense") else case
def effect(a,b,k):return (b-a) if k=="epe" else (a-b)
def write(path,rows):
    with path.open("w") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)


def domain(data,specs,pre):
    states=sorted({group(k) for k in data});names=list(next(iter(data.values()))["windows"][0]["methods"])
    branch={};cov={};flat=[];views=[]
    within=[];allc=[]
    for case,z in data.items():
        windows=z["windows"]
        cov[case]=dict(frames=len(z["frames"]),eligible_windows=sum(w["eligible"]>0 for w in windows),windows=len(windows),points=sum(w["eligible"] for w in windows))
        branch[case]={name:{k:mean([w["methods"][name][k] for w in windows if w["methods"][name][k] is not None]) for k in METRICS} for name in names}
        for w in windows:
            for name,val in w["methods"].items():flat.append(dict(case=case,state=group(case),first=w["first"],method=name,eligible=w["eligible"],**val))
        with np.load(m.ROOT/"predictions"/(case+".npz")) as f:
            ni=len(f["frame_id"]);rendered=[r["frame"] for r in z["frames"]]
            d=[]
            for a in range(ni):
                rec={k:int(f["ms_"+k][a]) for k in ("S","J","S0","J0","J5")}
                allc.append(rec)
                if a in rendered:within.append(rec)
    def choices(r):
        return dict(assigned=len(r),counts_short={k:sum(q[k]==2 for q in r) for k in r[0]},J_differs_S=sum(q["J"]!=q["S"] for q in r),
                    J_shortens_S=sum(q["J"]<q["S"] for q in r),J_lengthens_S=sum(q["J"]>q["S"] for q in r),J5_differs_J=sum(q["J5"]!=q["J"] for q in r))
    state={}
    for s in states:
        b=[v for key,v in branch.items() if group(key)==s]
        state[s]={method:{k:mean([r[method][k] for r in b if r[method][k] is not None]) for k in METRICS} for method in names}
    table={method:{k:ci([state[s][method][k] for s in states]) for k in METRICS} for method in names}
    strongest=min(NO_COMMAND,key=lambda n:table[n]["epe"]["mean"])
    pairs=[("J/J",a) for a in names]+[("S/J","S/S"),("J/S","S/S"),("J0/J0","S0/S0"),("S/S","S0/S0"),
        ("F2/J","F2/S"),("F8/J","F8/S"),("J5/J5","S/S")]
    effects={}
    for u,v in dict.fromkeys(pairs):
        per={k:[] for k in METRICS}
        for s in states:
            for k in METRICS:
                aa,bb=state[s][u][k],state[s][v][k]
                if aa is not None and bb is not None:per[k].append(effect(aa,bb,k))
        effects[u+" vs "+v]={k:ci(a) for k,a in per.items()}
    di={}
    for k in METRICS:
        vals=[]
        for s,a in state.items():
            x=[a[q][k] for q in ("J/J","S/S","J0/J0","S0/S0")]
            if all(v is not None for v in x):vals.append(effect(*x[:2],k)-effect(*x[2:],k))
        di[k]=ci(vals)
    mins=[]
    for z in data.values():
        for w in z["windows"]:
            a,b=w["methods"]["J/J"]["epe"],w["methods"][strongest]["epe"]
            if a is not None and b is not None:mins.append(b-a)
    total=sum(v["windows"] for v in cov.values());empty=total-len(mins)
    result=dict(states=states,coverage=cov,by_state=state,by_branch=branch,absolute=table,contrasts=effects,
                best_sensor=strongest,phase_increment_difference=di,scheduled=choices(allc),rendered=choices(within),
                bounds_all_assigned_J_vs_best=[(sum(mins)-2*empty)/total,(sum(mins)+2*empty)/total])
    return result,flat


def geometry():
    rows=list(csv.DictReader((m.ROOT/"motion-mse.csv").open()))
    groups={
        "confirm_all":[r for r in rows if r["domain"]=="confirm"],
        "confirm_window":[r for r in rows if r["domain"]=="confirm" and 36<=int(r["frame"])<48],
        "dense_all":[r for r in rows if r["domain"]=="dense"]}
    out={}
    for view,stream in groups.items():
        keys=[k for k in stream[0] if k not in ("domain","case","frame")]
        bucket=defaultdict(list)
        for r in stream:bucket[r["case"]].append(r)
        branch={case:{key:float(np.sqrt(np.mean([float(v[key]) for v in chunk]))) for key in keys} for case,chunk in bucket.items()}
        states=sorted({group(k) for k in branch});state={s:{k:float(np.mean([v[k] for n,v in branch.items() if group(n)==s])) for k in keys} for s in states}
        table={k:ci([q[k] for q in state.values()]) for k in keys}
        eff={}
        for stage,end in (("pre",""),("post","_2"),("post","_8")):
            for a,b in (("J","S"),("J0","S0"),("J","J0"),("S","S0"),("J5","S")):
                u=f"{stage}_{a}{end}";v=f"{stage}_{b}{end}"
                eff[u+" vs "+v]=ci([z[v]-z[u] for z in state.values()])
        out[view]=dict(frames=len(stream),state=state,absolute=table,difference=eff)
    return out


def main():
    specs=m.cases();result={};raw=[]
    for dom in ("confirm","dense"):
        z={s["key"]:m.read(m.ROOT/"optical"/(s["key"]+".json")) for s in specs if s["domain"]==dom}
        result[dom],r=domain(z,specs,None);raw.extend(r)
    m.save(m.ROOT/"results.json",dict(domains=result,geometric_rmse_px192=geometry()))
    write(m.ROOT/"optical-windows.csv",raw)
    for k,v in result.items():print(k,v["best_sensor"],v["contrasts"]["J/J vs S/S"]["epe"],flush=True)

if __name__=="__main__":main()
