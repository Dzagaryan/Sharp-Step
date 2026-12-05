"""Estimate the prospective content of a received command against currently issued yaw."""
from pathlib import Path
import argparse
import json
import numpy as np
from response import HERE, capture
from observations import OFFSETS


def load(phase):
    out = {}
    h = [capture.motion.read(HERE/"horizon.json")["horizon_ms"], capture.motion.read(HERE/"t90.json")["horizon_ms"]]
    for path in sorted((HERE/"data"/phase).glob("*.npz")):
        group = {}
        with np.load(path) as z:
            for ms in OFFSETS:
                for dt in h:
                    rows = []
                    for b in capture.BRANCHES:
                        st=f"{b}_{ms}_{dt}_"
                        keep=z[st+"valid"]
                        row={k:z[st+k][keep] for k in ("x","goal","xy","plan","wrong")}
                        row["base"]=z[st+"base"][:,keep]
                        row["eligible"]=int(keep.sum());row["total"]=len(keep)
                        assert row["eligible"]>0
                        if ms+dt<=0:
                            for key in ("xy","goal","valid"):
                                np.testing.assert_array_equal(z[st+key],z[f"keep_{ms}_{dt}_{key}"])
                            np.testing.assert_allclose(row["plan"],0,atol=1e-9)
                        if ms>=0:
                            np.testing.assert_allclose(row["plan"],0,atol=1e-4)
                        rows.append(row)
                    group[ms,dt]=rows
        out[path.stem]=group
    assert len(out)=={"dev":12,"transfer":18,"fresh":36}[phase]
    return out,h


def train(bank, key):
    block=[r for group in bank for r in group[key]]
    x=np.concatenate([r["x"] for r in block])
    y=np.concatenate([r["goal"]-r["base"][-1] for r in block])
    weight=np.concatenate([np.full(len(r["x"]),1/(len(block)*len(r["x"]))) for r in block])
    xm=np.average(x,axis=0,weights=weight);ym=np.average(y,axis=0,weights=weight)
    scale=np.sqrt(np.average((x-xm)**2,axis=0,weights=weight)).clip(1e-4)
    z=np.clip((x-xm)/scale,-8,8)
    mat=np.linalg.solve(z.T@(z*weight[:,None])+.15*np.eye(z.shape[1]), z.T@((y-ym)*weight[:,None]))
    return dict(xm=xm.tolist(),ym=ym.tolist(),scale=scale.tolist(),w=mat.tolist())


def calculate(group, key, weights):
    w={k:np.array(p) for k,p in weights.items()}
    stats={}
    for r in group[key]:
        pred=dict(zip(("hold","visual","gyro_visual","current_yaw"),r["base"]))
        pred["ridge"]=r["base"][-1]+w["ym"]+np.clip((r["x"]-w["xm"])/w["scale"],-8,8)@w["w"]
        for name,base in list(pred.items()):
            for packet,shift in (("sensor",0.),("plan",r["plan"]),("wrong",r["wrong"])):
                e=np.linalg.norm(base+shift-r["goal"],axis=1)/2
                stats.setdefault(f"{name}-{packet}",[]).append([float(e.mean()),float(np.quantile(e,.95))])
    return {m:np.mean(vals,axis=0).tolist() for m,vals in stats.items()}


def main(phase):
    data,h=load(phase)
    vals=list(data.values())
    trained=HERE/"selection.json"
    frozen=capture.motion.read(trained) if phase!="dev" else {}
    output={}
    for dt in h:
        for ms in OFFSETS:
            key=(ms,dt); label=f"{ms}_{dt}"
            if phase=="dev":
                model=train(vals,key)
                by={fam:calculate(g,key,train([v for f,v in data.items() if f!=fam],key)) for fam,g in data.items()}
                alg=min(("hold","visual","gyro_visual","current_yaw","ridge"),
                        key=lambda k:np.mean([r[k+"-sensor"][0] for r in by.values()]))
                frozen[label]=dict(model=model,selected=alg)
            else:
                alg=frozen[label]["selected"]
                by={fam:calculate(g,key,frozen[label]["model"]) for fam,g in data.items()}
            values={m:np.array([r[m] for r in by.values()]) for m in next(iter(by.values()))}
            draw=np.random.default_rng(202611301).integers(len(by),size=(20000,len(by)))
            comparisons={}
            for other in ("sensor","wrong"):
                e=values[alg+"-"+other]-values[alg+"-plan"]
                comparisons[other]=dict(reduction=e.mean(0).tolist(), ci=np.quantile(e[draw].mean(1),[.025,.975],axis=0).T.tolist(),
                                         positive=(e>1e-8).sum(0).tolist())
            num=np.sum([[sum(r[k] for r in g[key]) for k in ("eligible","total")] for g in vals],0)
            output[label]=dict(selected=alg, observed=num.tolist(), means={k:v.mean(0).tolist() for k,v in values.items()},
                               comparisons=comparisons,families=by)
            print(ms,dt,alg,np.round(values[alg+"-sensor"].mean(0),3),np.round(comparisons["sensor"]["reduction"],4))
    if phase=="dev":
        capture.motion.write(trained,frozen)
    capture.motion.write(HERE/(phase+"-results.json"),output)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["dev","transfer","fresh"])
    main(p.parse_args().phase)
