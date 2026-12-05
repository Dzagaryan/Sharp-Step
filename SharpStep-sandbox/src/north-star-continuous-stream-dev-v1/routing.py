"""Train selection only on dense command states and apply from the start of each new stream."""
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from summarize import interval,p95

ROOT=Path(__file__).resolve().parent
JOINT=ROOT.parent/"north-star-continuous-joint-optics-dev-v1"
REFERENCE="newS/newS"
SENSOR=[REFERENCE,"F2/raw","F8/raw","F2/newS","F8/newS","newS/raw"]
FULL=SENSOR+["newJ/raw","newJ/newS","newS/newJ","newJ/newJ"]
FIELDS=("epe","retention","full_db","crop_db")
FLAGS=[("S",SENSOR),("SJ",SENSOR),("S",FULL),("SJ",FULL)]
def read(p):
    return json.loads(p.read_text())
def get_features(pred,start,info):
    features=[]
    for head in (("S","J") if info=="SJ" else ("S",)):
        part=slice(max(0,start-6),start+1)
        diameter=pred["score_"+head][part]
        short=pred["ms_"+head][part]==2
        pose=pred["pre_"+head][part]
        features.extend([diameter[-1],diameter.mean(),diameter.std(),diameter[-1]-diameter[0],short.mean()])
        for offset in (0,3):
            xyz=pose[:,:,offset:offset+3]
            distance=np.linalg.norm(xyz[:,:,None]-xyz[:,None],axis=-1).max(axis=(1,2))
            features.extend([distance[-1],distance.mean()])
    return np.asarray(features,dtype=float)
def fit(x,y,states):
    pick=np.isfinite(y)
    a=x[pick];b=y[pick];names=states[pick];n=len(b)
    w=np.asarray([1./np.sum(names==name) for name in names])
    w*=n/w.sum()
    avg=np.average(a,axis=0,weights=w);sigma=np.sqrt(np.average((a-avg)**2,axis=0,weights=w))
    sigma[sigma<1.e-9]=1.
    z=(a-avg)/sigma;intercept=np.average(b,weights=w)
    coef=np.linalg.solve((z.T*w)@z+np.eye(z.shape[1]),z.T@(w*(b-intercept)))
    return {"mean":avg.tolist(),"scale":sigma.tolist(),"coef":coef.tolist(),"intercept":float(intercept)}
def predict(features,model):
    return float((features-model["mean"])/model["scale"]@model["coef"]+model["intercept"])
def choice(values,menu,guard):
    allowed=[m for m in menu if not guard or (values[m]["retention"]>=-.03 and min(values[m]["full_db"],values[m]["crop_db"])>=-.1)]
    assert REFERENCE in allowed
    return min(allowed,key=lambda m:values[m]["epe"])
def fit_domain():
    paths=sorted((JOINT/"optical").glob("dense-*.json"));assert len(paths)==9
    records=[]
    for p in paths:
        case=read(p)
        with np.load(JOINT/"predictions"/(p.stem+".npz")) as a:
            for w in case["windows"]:
                assert w["first"]%12==0
                targets={mode:w["methods"][mode.replace("new","")] for mode in FULL}
                records.append((p.stem[:8],{k:get_features(a,w["first"],k) for k in ("S","SJ")},targets))
    assert len(records)==108 and len({r[0] for r in records})==3
    models={}
    for info in ("S","SJ"):
        x=np.stack([r[1][info] for r in records]);states=np.array([r[0] for r in records])
        models[info]={}
        for m in FULL:
            learned={}
            for f in FIELDS:
                y=np.asarray([r[2][m][f]-r[2][REFERENCE][f] if r[2][m][f] is not None else np.nan for r in records])
                learned[f]=fit(x,y,states)
            models[info][m]=learned
    return models
def main():
    models=fit_domain()
    (ROOT/"routing-weights.json").write_text(json.dumps(models,indent=1,allow_nan=False)+"\n")
    paths=sorted((ROOT/"scores-joint").glob("*.json"));assert len(paths)==12
    all_choices={};by_state={};timeline={};coverage={}
    opts=[k+"-"+("sensor" if menu==SENSOR else "full") for k,menu in FLAGS]
    options=opts+["oracle-sensor","oracle-full","oracle-sensor-guard","oracle-full-guard",*FULL]
    for p in paths:
        rec=read(p);state=p.stem;choices={k:[] for k in options};by_state[state]={}
        windows={w["first"]:w for w in rec["windows"]}
        coverage[state]=sum(windows[start]["eligible"]>0 for start in range(0,96,12))
        with np.load(JOINT/"predictions"/(state+".npz")) as a:
            for start in range(0,102,12):
                cur={}
                for info in ("S","SJ"):
                    f=get_features(a,start,info)
                    prefix={k:a[k][:start+1] for head in (("S","J") if info=="SJ" else ("S",)) for k in ("pre_"+head,"ms_"+head,"score_"+head)}
                    np.testing.assert_array_equal(f,get_features(prefix,start,info))
                    cur[info]={m:{k:predict(f,mo) for k,mo in models[info][m].items()} for m in FULL}
                for (info,menu),key in zip(FLAGS,opts,strict=True):
                    choices[key].append(choice(cur[info],menu,True))
                for m in FULL:choices[m].append(m)
                for menu,key in ((SENSOR,"oracle-sensor"),(FULL,"oracle-full")):
                    for guard in (False,True):
                        tag=key+("-guard" if guard else "")
                        selected=REFERENCE
                        if start in windows and windows[start]["eligible"]:
                            w=windows[start];v={}
                            for m in menu:
                                v[m]={f:w["scores"][m][f]-w["scores"][REFERENCE][f] for f in FIELDS[:2]}
                                db=np.mean(rec["photo"][m][start:start+12],axis=0)-np.mean(rec["photo"][REFERENCE][start:start+12],axis=0)
                                v[m]["full_db"],v[m]["crop_db"]=db
                            selected=choice(v,menu,guard)
                        choices[tag].append(selected)
        all_choices[state]=choices
        for tag,path in choices.items():
            photo=[];geometry=[];schedules=[];short=[];times={"0":[],"1":[]}
            for j,m in enumerate(path):
                left=12*j;span=slice(left,min(left+12,102));clock=rec["clocks"]["methods"][m]
                photo.extend(rec["photo"][m][span]);short.extend(clock["short"][span])
                schedules.extend(clock["exp"][span])
                for budget in times:times[budget].extend(clock["ideal"][budget][span])
                if left in windows and windows[left]["eligible"]:
                    geometry.append([windows[left]["scores"][m][k] for k in FIELDS[:2]])
            assert len(photo)==102
            all_vals=[*np.mean(geometry,axis=0),*np.mean(photo,axis=0)] if geometry else [None,None,*np.mean(photo,axis=0)]
            by_state[state][tag]=dict(zip(FIELDS,all_vals,strict=True))
            target=timeline.setdefault(tag,{"ages":[],"short":[],"exp":[],"0":[],"1":[]})
            target["ages"].extend(rec["clocks"]["actual"]);target["short"].extend(short);target["exp"].extend(schedules)
            for budget in times: target[budget].extend(times[budget])
    results={};timing={};contrasts={}
    for tag in options:
        results[tag]={f:interval([v[tag][f] for v in by_state.values() if v[tag][f] is not None]) for f in FIELDS}
        t=timeline[tag];age=np.array(t["ages"]);q=p95(age)
        change=np.array(t["short"])
        timing[tag]={"short_frames":sum(x==2 for x in t["exp"]),"shorter_than_S":int(sum(change)),
                     "possible_crossings":int(sum(change&(age>q-5))),"max_shutter_gain":q-p95(np.where(change,0.,age)),
                     "ideal_p95_0ms":p95(t["0"]),"ideal_p95_1ms":p95(t["1"])}
    best=min(SENSOR+["S-sensor"],key=lambda m:results[m]["epe"]["mean"])
    for a,b in [("S-sensor","SJ-full"),("S-sensor","SJ-sensor"),("S-full","SJ-full"),("SJ-sensor","SJ-full"),
                (REFERENCE,"SJ-full"),("newJ/newJ","SJ-full"),(best,"SJ-full"),(best,"oracle-full"),(best,"oracle-full-guard"),
                ("oracle-sensor","oracle-full"),("oracle-sensor-guard","oracle-full-guard")]:
        contrasts[a+" → "+b]={f:interval([(1 if f=="epe" else -1)*(v[a][f]-v[b][f]) for v in by_state.values() if v[a][f] is not None]) for f in FIELDS}
    doc={"windows":coverage,"results":results,"timing":timing,"best_sensor":best,"contrasts":contrasts,"choices":all_choices}
    (ROOT/"routing.json").write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    print("Completed causal choices and upper bounds on",len(by_state),"states.")
if __name__=="__main__":main()
