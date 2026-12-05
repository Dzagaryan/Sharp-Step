from pathlib import Path
import json
import os
import sys
import time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"deadline-optics"))
from replay import actor
COLS=["fresh_actual_pct","timely_correct_actual_pct","fresh_request_pct","timely_correct_request_pct","visible_actual_pct",
    "tracker_valid_pct","tracker_correct_actual_pct","request_buffer_db","capture_full_db","fresh_among_visible_pct",
    "timely_correct_among_visible_pct","capped_buffer_error_request_px192","pose_yaw_error_rad_s","joint_ref_conditional_mrad","joint_ref_recurrent_mrad"]
def angles(z,model):
    key=z["key"]
    with np.load(HERE/"images"/key/"labels.npz") as a:
        ticks=a["ticks"];gt_x=a["tick_coord"][:,0];visible=a["tick_visible"];first=a["clock"][0]
    with np.load(HERE/"actors/test"/(key+".npz")) as a:
        ix=np.searchsorted(a["time"],ticks-1e-6);inputs=a["obs"][ix]
        scale,offset,order=a["scale"],a["offset"],a["order"]
    jt=np.asarray([u[5] for u in z["motor"]]);ctrl=np.asarray([u["yaw"] for u in z["sent"]])
    actual=(jt[:,np.argsort(order)]-offset)/scale
    x=inputs.copy();x[1:,36:48]=actual[:-1];x[:,11]=ctrl
    with torch.inference_mode():
        direct=model(torch.from_numpy(x)).numpy()
        assert np.max(abs((direct*scale+offset)[:,order]-jt))<3.e-5
        yy=np.clip(-2.4*(gt_x-191.5)/276.,-.7,.7)
        active=ticks>=first+1/30
        score=active&visible
        original=inputs.copy();modified=x.copy();modified[active,11]=yy[active]
        y=model(torch.from_numpy(modified)).numpy()
        pose_error=np.abs(ctrl-yy)
        delta=np.sqrt(np.mean(((y*scale+offset)[:,order]-jt)**2,axis=1))*1000
        # The continuously idealized control starts from the same recurrent actor state.
        recurrent=None;other=[]
        for i,k in enumerate(original):
            if active[i]:
                k[11]=yy[i]
            else:
                k[11]=ctrl[i]
            if recurrent is not None:
                k[36:48]=recurrent
            recurrent=model(torch.from_numpy(k)[None])[0].numpy()
            other.append((recurrent*scale+offset)[order].copy())
        longer=np.sqrt(np.mean((np.stack(other)-jt)**2,axis=1))*1000
    return ticks,score,np.column_stack((pose_error,delta,longer))
def table(records,model,end):
    unit=[];age=[];repeat={};keep=[]
    for z in records:
        times,visible,diff=angles(z,model);rows=[];ages=[];first=z['rows'][0]['request']
        for r in z['rows'][:end]:
            own=r["actual_metrics"];common=r["request_metrics"];arrival=r["first"]
            age0=(arrival-r["actual"])*1e-6 if arrival is not None else np.inf
            age1=(arrival-r["request"])*1e-6 if arrival is not None else np.inf
            a=age0<=1000/30;c=age1<=1000/30
            correct=own["own_error"] is not None and own["own_error"]<=2
            correct1=common["own_error"] is not None and common["own_error"]<=2
            rows.append([100*a,100*(a and correct),100*c,100*(c and correct1),100*own["visible"],100*r["valid"],100*correct,
                common["db"][0],r["image_full_db"],float(a) if own["visible"] else np.nan,float(a and correct) if own["visible"] else np.nan,
                min(12.,common["buffer_error"]) if common["buffer_error"] is not None else 12.])
            ages.append(age0)
        vals=np.asarray(rows)
        if end==12:
            visible=visible&(times<times[0]+(z["rows"][11]["request"]-z["sent"][0]["nominal"])*1e-9+1e-8)
        extra=np.mean(diff[visible],axis=0) if visible.any() else np.full(3,np.nan)
        av=np.nansum(vals,axis=0)/np.isfinite(vals).sum(0).clip(1);av[9:11]*=100
        keep.append((z['key'],z['repeat'],np.r_[av,extra]));age.extend(ages)
    for k in sorted({v[0] for v in keep}):
        rr=[v[2] for v in keep if v[0]==k];assert len(rr)==4
        unit.append(np.nanmean(rr,axis=0))
    for k in range(4):
        repeat[str(k)]=np.nanmean([r[2] for r in keep if r[1]==k],axis=0).tolist()
    arr=np.stack(unit);tail=np.quantile(age,.95,method="inverted_cdf")
    return arr,dict(means=np.nanmean(arr,axis=0).tolist(),repeat_means=repeat,actual_p95_ms=float(tail) if np.isfinite(tail) else None,
        never_used=int(np.isinf(age).sum()),forecasts=len(age),route_means=arr.tolist())
def main():
    os.sched_setaffinity(0,{16});torch.set_num_threads(1)
    while len(list((HERE/"test").glob("*/*.json")))<144:
        time.sleep(2)
    model=actor();records=[json.loads(v.read_text()) for v in sorted((HERE/"test").glob("*/*.json"))]
    probs=np.random.default_rng(74625).integers(12,size=(16000,12))
    out={}
    for end in (12,60):
        stats={};by={}
        for policy in ("sync","fixed","selective"):
            by[policy],stats[policy]=table([r for r in records if r["policy"]==policy],model,end)
        comps={}
        for name,ctrl in (("vs_sync",("sync",)),("vs_fixed",("fixed",)),("vs_best_uniform",("sync","fixed"))):
            d=np.stack([by["selective"]-by[k] for k in ctrl],axis=1)
            d[:,:,11:]*=-1
            q=np.vstack([np.nanmean(d[s],axis=1).min(1) for s in np.array_split(probs,50)])
            comps[name]=dict(mean=np.nanmean(d,axis=0).min(0).tolist(),ci=np.quantile(q,[.025,.975],axis=0).T.tolist())
        out[end]=dict(groups=stats,gain=comps)
    dest=dict(columns=COLS,cohorts=out,jobs=len(records),unique_routes=12,motor_receipts=sum(len(v["motor"]) for v in records),
        all_joint_words_reproduced_from_camera_decision=True)
    (HERE/"results.json").write_text(json.dumps(dest,indent=1,allow_nan=False)+"\n")
if __name__=="__main__":
    main()
