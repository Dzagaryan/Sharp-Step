"""Closed-loop evaluation; labels of alternative current candidates are exposed only to the evaluator."""
import csv
from dataclasses import replace
import json
import pickle
import sys
import numpy as np
from policy import HERE,CAMP,MODES,Camera,vector,digest,segments,gyro_features,ORDER,N,optimum,save


def replay(seg,model,mode,delay,limit=N):
    camera=Camera(seg,delay)
    decisions=[]
    for i in range(limit):
        prior=camera.inbox(i)
        pred=model.predict(vector(seg,i,prior,mode))
        offset=pred[1:]-pred[1:].mean()
        if i==0 or i==N-1:
            j=1
        else:
            allowed=ORDER[abs(ORDER-decisions[-1]["choice"])<=1]
            j=int(allowed[np.argmax(offset[allowed])])
        latest=prior[-1] if prior else None
        previous=prior[-2] if len(prior)>=2 else None
        decisions.append(dict(choice=int(j),pred_scene=float(pred[0]),p0=float(offset[0]),p1=float(offset[1]),
                              p2=float(offset[2]),inbox_count=camera.delivered,latest_slot=latest.slot if latest else -1,
                              second_latest_slot=previous.slot if previous else -1,
                              latest_choice=latest.choice if latest else -1,
                              latest_quality=latest.quality if latest else None,
                              latest_age_ms=(seg.cut[i]-latest.stamp)*1000 if latest else None))
        camera.issue(i,j)
    return decisions

def check_causality(seg,model,mode,delay,decisions):
    for i in (0,1,139,N-1):
        y=np.full(seg.quality.shape,-999)
        tex=np.full(seg.texture.shape,-999.)
        kept=0
        for k in range(i):
            j=decisions[k]["choice"]
            if seg.pair_time[k,j]+delay<=seg.cut[i]:
                y[k,j],tex[k,j]=seg.quality[k,j],seg.texture[k,j]
                kept+=1
        assert kept==decisions[i]["inbox_count"]
        changed=replay(replace(seg,quality=y,texture=tex),model,mode,delay,limit=i+1)
        assert changed==decisions[:i+1]

def run(ride):
    spec=json.loads((HERE/"frozen.json").read_text())
    for name,h in spec["sha256"].items():assert digest(HERE/name)==h
    mods={}
    modes=MODES if ride=="calibration" else MODES[:-1]
    for mode in modes:
        with (HERE/f"frozen-{mode}.pkl").open("rb") as f:mods[mode]=pickle.load(f)
    with (CAMP/"physical-bridge"/f"{ride}-choices.csv").open() as f:
        old={(int(r["block"]),int(r["slot"]),r["method"]):r for r in csv.DictReader(f) if
             r["duration_ms"]=="10" and r["method"] in ("periodic","gyro_stereo","future_max_stereo")}
    rows=[]
    blocks=[4,5] if ride=="calibration" else range(6)
    for seg in segments(ride,blocks):
        truth=optimum(seg.quality)
        for delay_ms in (10,20):
            series={}
            for method in ("periodic","gyro_stereo","future_max_stereo"):
                ref=[old[seg.b,i,method] for i in range(N)]
                path=[int(rec["choice"]) for rec in ref]
                assert all(int(rec["matches"])==seg.quality[i,path[i]] for i,rec in enumerate(ref))
                assert method!="future_max_stereo" or np.array_equal(truth,path)
                series[method]=[dict(choice=j) for j in path]
            for mode in modes:
                decisions=replay(seg,mods[mode],mode,delay_ms/1000)
                if mode=="vision" and delay_ms==10:
                    check_causality(seg,mods[mode],mode,delay_ms/1000,decisions)
                series[mode]=decisions
            for name,decisions in series.items():
                j=np.array([r["choice"] for r in decisions])
                assert j[0]==j[-1]==1 and np.max(abs(np.diff(j)))<=1
                stamps=seg.actual[np.arange(N),j]
                assert .019<np.diff(stamps).min() and np.diff(stamps).max()<.051
                for i,(choice,stamp,rec) in enumerate(zip(j,stamps,decisions)):
                    row=dict(ride=ride,block=seg.b,slot=i,delay_ms=delay_ms,method=name,
                             cutoff_s=seg.cut[i],frame_s=stamp,selected_score=int(seg.quality[i,choice]),
                             y0=int(seg.quality[i,0]),y1=int(seg.quality[i,1]),y2=int(seg.quality[i,2]))
                    rows.append(row|rec)
        print("closed loop",ride,seg.b,flush=True)
    path=HERE/f"{ride}-choices.csv"
    with path.open("w") as f:
        writer=csv.DictWriter(f,fieldnames=sorted(set.union(*(set(r) for r in rows))))
        writer.writeheader()
        writer.writerows(rows)

if __name__=="__main__":run(sys.argv[1])
