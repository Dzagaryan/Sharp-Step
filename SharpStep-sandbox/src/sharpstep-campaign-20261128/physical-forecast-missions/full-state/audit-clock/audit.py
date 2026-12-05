"""Reconstruct every input and exposure in absolute integer nanoseconds from original archives."""
import json,sys,tarfile
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
PROJ=H.parents[4]
sys.path[:0]=[str(PROJ),str(PROJ/"cache/grandtour-cadence/python")]
from grandtour_read import zarr_array
ROOT=PROJ/"cache/grandtour-exposure"
FEET=["LF_FOOT","RF_FOOT","LH_FOOT","RH_FOOT"]
F={ "hdr_front":[], "stim320_imu":["ang_vel"], "anymal_command_twist":["angular","linear"],
    "anymal_imu":["ang_vel","lin_acc"],"anymal_state_state_estimator":["joint_positions","joint_velocities"]+
        [f+"_contact" for f in FEET]+[f+"_wrench_force" for f in FEET]}


def load(folder):
    out={}
    for name,keys in F.items():
        with tarfile.open(folder/(name+".tar")) as arc:
            t=zarr_array(arc,name+"/timestamp")
            ns=np.rint(t.astype(np.longdouble)*1e9).astype("i8")
            assert (np.diff(ns)>0).all()
            out[name]=(ns,[zarr_array(arc,name+"/"+k) for k in keys])
    return out


def previous(clock,queries,age):
    ix=np.searchsorted(clock,queries,"right")-1
    gap=queries-clock[np.maximum(0,ix)]
    return np.maximum(0,ix),(ix>=0)&(gap>=0)&(gap<=age*1e6)


def run(tag,heads,archive):
    inp=load(ROOT/tag);ts=inp["hdr_front"][0]
    start=ts-5_500_000;cut=start-25_000_000
    queries=cut[:,None]-np.array([100,40,15,0])*1_000_000
    g,ga=inp["stim320_imu"];c,ca=inp["anymal_command_twist"]
    ixg,vg=previous(g,queries,6);ixc,vc=previous(c,queries,200);_,vs=previous(c,queries-250_000_000,200)
    gyro=ga[0][ixg];now=np.column_stack([ca[0][:,2],ca[1][:,:2]])[ixc]
    feature=[gyro.reshape(len(ts),-1)]
    mask=(ts-ts[0]>=2_000_000_000)&vg.all(1)&vc.all(1)&vs.all(1)
    latest=[g[ixg[:,-1]],c[ixc[:,-1]]]
    for stream in ("anymal_imu","anymal_state_state_estimator"):
        t,vals=inp[stream];ii,v=previous(t,queries,20);mask&=v.all(1);latest.append(t[ii[:,-1]])
        for v in vals:
            features=v[ii].reshape(len(ts),-1)
            mask&=np.isfinite(features).all(1);feature.append(features)
    tick=start[:,None]+np.arange(12)*1_000_000
    hi=np.searchsorted(g,tick,"left")
    mask&=((hi>0)&(hi<len(g))).all(1);hi=hi.clip(1,len(g)-1)
    span=g[hi]-g[hi-1];mask&=(span<=6_000_000).all(1)
    ix=np.flatnonzero(mask)
    support=np.min(g[hi[ix]-1],axis=1)
    latest=np.max(np.column_stack(latest)[ix],axis=1)
    assert np.all(latest<=cut[ix]) and np.all(support>cut[ix])
    alpha=((tick[ix]-g[hi[ix]-1])/span[ix])[:,:,None]
    r=ga[0][hi[ix]-1]+alpha*(ga[0][hi[ix]]-ga[0][hi[ix]-1])
    target=.5*r[:,0]+r[:,1:-1].sum(1)+.5*r[:,-1]
    move=now[ix,-1]-now[ix,0];event=np.abs(move[:,0])>=.10
    planar=np.linalg.norm(move[:,1:],axis=1)
    errors={}
    for name,cols in (("body",feature),("current",[feature[0],now.reshape(len(ts),-1),*feature[1:]])):
        x=np.concatenate(cols,axis=1)[ix];m=heads[name]
        pred=11*gyro[ix,-1]+((x-m["mx"])/m["sx"])@m["coef"]+m["my"]
        errors[name]=np.linalg.norm(target-pred,axis=1)
    out={"total":len(ts),"used":len(ix),"events":int(event.sum()),"both_0p05":int((event&(planar>=.05)).sum()),
         "both_0p1":int((event&(planar>=.10)).sum()),"both_0p2":int((event&(planar>=.20)).sum()),
         "planar_only_0p1":int((~event&(planar>=.10)).sum()),"earliest_target_minus_cut_ms":min(support-cut[ix])/1e6,
         "min_last_input_age_ms":min(cut[ix]-latest)/1e6,"max_last_input_age_ms":max(cut[ix]-latest)/1e6,
         "min_last_input_to_first_target_ms":min(support-latest)/1e6}
    for label,m in (("all",np.ones(len(ix),bool)),("updates",event),("combined",event&(planar>=.1)),("low_linear",event&(planar<.1))):
        if m.any():out[label]=dict(n=int(m.sum()),**{name:float(e[m].mean()) for name,e in errors.items()})
    out["max_mission_metric_difference"]=max(abs(out[k][arm]-archive[k][arm]) for k in ("all","updates") for arm in errors)
    assert len(ix)==archive["valid"] and event.sum()==archive["changed"]
    return out,planar[event]


def main():
    frozen=json.loads((H.parent/"frozen.json").read_text());source=json.loads((H.parent/"results.json").read_text())
    rows={};linear=[]
    for tag in frozen["holdout"]:
        obs,ds=run(tag,frozen["models"],source["missions"][tag]);rows[tag]=obs;linear.extend(ds)
    rng=np.random.default_rng(391172);boots=rng.integers(14,size=(20000,14))
    summary={}
    for k in ("all","updates","combined","low_linear"):
        group=[x[k] for x in rows.values() if k in x]
        n=np.array([x["n"] for x in group]);b=np.array([x["body"] for x in group]);p=np.array([x["current"] for x in group])
        result=dict(n=int(sum(n)),missions=len(n),body=float(b.mean()),current=float(p.mean()),
                    mission_gain_pct=100*(1-p.mean()/b.mean()),frame_gain_pct=100*(1-(p@n)/(b@n)),
                    positive=int(sum(p<b)))
        if len(group)==14:
            result["ci95"]=np.quantile(100*(1-p[boots].mean(1)/b[boots].mean(1)),[.025,.975]).tolist()
        summary[k]=result
    out=dict(missions=rows,summary=summary,planar_update_norm_quantiles_m_s=np.quantile(linear,[0,.25,.5,.75,.9,1]).tolist(),
             min_first_target_to_latest_input_ms=min(x["min_last_input_to_first_target_ms"] for x in rows.values()),
             max_mean_error_diff_to_archive_mrad=max(x["max_mission_metric_difference"] for x in rows.values()))
    (H/"audit.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
