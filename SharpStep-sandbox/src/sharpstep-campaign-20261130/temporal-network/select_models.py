"""Compare restoration families on the same images, preserving route pairing."""
from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
CLASSIC=HERE.parent/"temporal-restoration"
SIGNS=np.array([1.,1.,-1.,1.])

def read(path):
    return json.loads(path.read_text())

def table(root,light):
    columns={};units=[]
    for path in sorted(root.glob("*/"+str(light)+".json")):
        rec=read(path)
        windows=rec["windows"]
        if not windows:
            continue
        units.append(rec["id"])
        for m in next(iter(windows.values())):
            for tr in ("standard","gaussian"):
                v=[];pooled=[]
                for window in windows.values():
                    data=window[m]
                    t=data["tracks"][tr]["all"]
                    v.append([*data["rgb"]["db"],t["epe"],t["ret"]])
                    pooled.append(data["rgb"]["mse"])
                columns.setdefault(m+"-"+tr,[]).append(np.r_[np.mean(v,0),np.mean(pooled,0)])
    return units,{k:np.stack(v) for k,v in columns.items()}

def combine(classdir,networkdir,light):
    ids,classic=table(classdir,light)
    seen,nets=table(networkdir,light)
    assert seen==ids and len(ids)>0
    assert not (nets.keys() & classic.keys())
    return ids,classic,nets

def describe(x):
    a=x.mean(0)
    return dict(mean=a[:4].tolist(),pooled_db=(10*np.log10(255**2/a[4:6])).tolist())

def gap(candidate,base):
    return (candidate[:,:4]*SIGNS).mean(0)-np.max([(v[:,:4]*SIGNS).mean(0) for v in base.values()],0)

def compare(candidate,base):
    delta=np.stack([(candidate[:,:4]-v[:,:4])*SIGNS for v in base.values()],1)
    n=len(delta)
    idx=np.random.default_rng(5318729).integers(n,size=(12000,n))
    boot=np.vstack([delta[i].mean(1).min(1) for i in np.array_split(idx,60)])
    return dict(gain=delta.mean(0).min(0).tolist(),ci=np.quantile(boot,[.025,.975],axis=0).T.tolist())

def families(classic):
    return {"single":{k:v for k,v in classic.items() if "-single-" in k},
            "one_two":{k:v for k,v in classic.items() if any(s in k for s in ("-single-","-pair-","-pair_conf-"))},
            "all_classical":classic}

def settings(name):
    ms,mode,_=name.split("-")
    return int(ms),mode

def main():
    dest=HERE.parent/"restoration-confirm"
    selection={};scores={}
    opts={str(seed):{} for seed in (841135,841136)}
    for light in (50,200,1000):
        ids,classic,nets=combine(CLASSIC/"development/val",HERE/"evaluation/val/841135",light)
        assert len(ids)==15
        groups=families(classic)
        rgb=max(nets,key=lambda k:nets[k].mean(0)[0])
        eligible=[m for m,v in nets.items() if np.all(gap(v,classic)[[0,1,3]]>=[-.10,-.10,-3])]
        # If nothing meets the development guards keep the best EPE exploratory arm with its flag.
        joint=min(eligible or nets,key=lambda k:nets[k].mean(0)[2])
        chosen={"rgb":rgb,"joint":joint}
        selection[str(light)]=dict(chosen=chosen,eligible=bool(eligible))
        scores[str(light)]=dict(units=ids,means={m:describe(v) for m,v in (classic|nets).items()},
            selection={key:{name:compare(nets[m],g) for name,g in groups.items()} for key,m in chosen.items()})
        modes={pair for m in chosen.values() for pair in [(settings(m)[0],k) for k in ("rgb","video","motion","task")]}
        for seed in opts:
            opts[seed][str(light)]=sorted(modes)
    write=lambda path,x:path.write_text(json.dumps(x,indent=1,allow_nan=False)+"\n")
    write(HERE/"val-selection.json",scores)
    write(dest/"methods.json",dict(primary_light=50,primary_seed=841135,replication_seed=841136,
        classical_rgb="20-four_detail-standard",selection=selection,settings=opts))

if __name__=="__main__":
    main()
