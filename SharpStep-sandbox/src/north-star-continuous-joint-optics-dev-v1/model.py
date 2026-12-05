"""Continuous direct-joint observer and phase interactions on per-packet delivery clocks."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
CORPUS=RUNS/"go2-gs-corpus-v1"
CONF=RUNS/"north-star-acquisition-confirm-v1"
DENSE=RUNS/"north-star-dense-commands-dev-v1"
JOINT_LAGS=np.array([0.,.020,.040,.080,.120])
GYRO_LAGS=np.array([0.,.050,.100,.200])
OFF=np.array([-.01,-.005,0,.005,.01])
CUTOFF=lambda t:np.floor(np.asarray(t)*200+1e-8)/200
read=lambda p:json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=1,allow_nan=False)+"\n")
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def casefile(spec):
    if "record" not in spec:return CORPUS/"motion"/(spec["clip_id"]+".npz")
    return spec["record"]/"physics/trajectory.npz"


def cases():
    d=read(CONF/"design.json");ss={s["clip_id"]:s for s in d["clips"]}
    result=[dict(ss[n],key=n,domain="confirm",record=CONF/"cases"/f"{n}-{b}-Sm6x-stop") for n,b in d["assignments"]]
    d=read(DENSE/"design.json")
    result += [dict(s,key=s["clip_id"]+"-"+b,domain="dense",record=DENSE/"cases"/(s["clip_id"]+"-"+b)) for s in d["clips"] for b in "ABZ"]
    return result


def load(spec):
    case=spec.get("record")
    path=casefile(spec)
    meta=read(case/"physics/metadata.json" if case else path.with_suffix(".json"))
    joints=meta["joint_names"];feet=meta["foot_names"]
    foot_index=[next(j for j,f in enumerate(feet) if n.split("_")[0]==f.split("_")[0]) for n in joints]
    assert feet==["FL_foot","FR_foot","RL_foot","RR_foot"] and len(foot_index)==12
    with np.load(path) as z:
        def field(n):
            a=z[n]
            return a[0] if case else a
        t=z["time_s"];pos=field("camera_position_m");quat=field("camera_orientation_wxyz")
        times=z["joint_target_issued_s"];arr=z["joint_target_available_s"];applied=z["joint_target_applied_s"]
        keep=times>=-1e-10
        time_target=times[keep];target=field("joint_target_issued_rad")[keep]
        assert np.all(np.diff(time_target)>.019) and abs(time_target[0])<1e-9
        np.testing.assert_allclose(arr[keep],time_target,atol=1e-8,rtol=0)
        np.testing.assert_allclose(applied[keep],time_target,atol=1e-8,rtol=0)
        streams={}
        for n,key,stride,lag in (("imu","imu",20,.020),("q","joints",4,.020),("force","contacts_n",2,.005)):
            streams[n]=(t[::stride],t[::stride]+lag,field(key)[::stride].astype("f4"))
        info=dict(commands=len(time_target),warmup_records_excluded=int((~keep).sum()),receipt="modeled zero-delay direct copy; ties excluded")
        if case is None:
            ctr=z["reference_s"]
        elif spec["domain"]=="confirm":
            cam=read(case/"vision/camera.json")
            ctr=np.array([r["center_s"] for r in cam["frames"]])
            np.testing.assert_allclose(CUTOFF(ctr-.020),[cam["preparations"][str(i)]["native_lock_s"] for i in range(len(ctr))],rtol=0,atol=1e-9)
        else:
            ctr=np.array([r["center_s"] for r in read(case/"choices.json")["frames"]])
    if case:
        with np.load(case/"actual-actions.npz") as z:
            sent=z["processed_joint_targets_12"];h=z["issued_host_monotonic_s"];ha=z["applied_host_monotonic_s"]
            np.testing.assert_allclose(z["applied_s"],time_target,atol=1e-8,rtol=0)
            np.testing.assert_array_equal(sent,target)
            assert np.all(h<=ha) and np.all(np.diff(h)>0) and sent.shape==(len(time_target),12)
            target=sent.copy()
            info.update(actuator_published_12_exact=True,min_issue_to_applied_host_ms=float(np.min(ha-h)*1000))
    streams["j"]=(time_target,arr[keep],target.astype("f4"))
    return ctr,streams,np.array(foot_index),t,pos,quat,info


def pick(stream,cuts,lags,direct=False):
    measure,arrival,data=stream
    queries=cuts[:,None]-np.asarray(lags)
    idx=np.searchsorted(arrival,queries+1e-10,side="right")-1
    if direct:idx=np.minimum(idx,(np.searchsorted(measure,cuts-1e-10)-1)[:,None])
    good=idx>=0
    if len(arrival):
        idx=idx.clip(min=0)
        v=np.where(good[:,:,None],data[idx],0.);age=np.where(good,queries-measure[idx],0.)
        assert np.all(arrival[idx][good]<=queries[good]+1e-9)
        if direct:assert np.all(measure[idx][good]<np.broadcast_to(cuts[:,None],good.shape)[good]-1e-11)
    else:
        v=np.zeros((*good.shape,data.shape[1]),"f4");age=np.zeros(good.shape)
    return v,age,good


def features(streams,foot_index,cuts,kind):
    cuts=np.asarray(cuts,dtype="f8")
    flat=lambda v:v.reshape(len(cuts),-1)
    imu,ia,im=pick(streams["imu"],cuts,GYRO_LAGS)
    force,fa,fm=pick(streams["force"],cuts,JOINT_LAGS)
    enc,ea,em=pick(streams["q"],cuts,JOINT_LAGS)
    q,dq=np.split(enc,2,axis=2)
    if kind=="S":src,age,valid=q+.020*dq,ea,em
    else:src,age,valid=pick(streams["j"],cuts,JOINT_LAGS,direct=True)
    f=np.clip(force,0,200)
    e=(src-q)*(valid&em)[:,:,None]
    diff=np.zeros_like(src)
    diff[:,:-1]=(src[:,:-1]-src[:,1:])*(valid[:,:-1]&valid[:,1:])[:,:,None]
    foot_load=(np.tanh((f-20)/25)*fm[:,:,None])[:,:,foot_index]
    shift=np.zeros_like(f)
    shift[:,:-1]=np.clip((f[:,:-1]-f[:,1:])/60,-1,1)*(fm[:,:-1]&fm[:,1:])[:,:,None]
    delta_force=shift[:,:,foot_index]
    diagonal=((f[:,:,0]+f[:,:,3]-f[:,:,1]-f[:,:,2])/(20+f.sum(axis=2)))[:,:,None]
    parts=[flat(imu),ia,im,flat(enc),ea,em,flat(f),fa,fm,flat(src),age,valid,flat(e),flat(diff)]
    plain=np.column_stack(parts)
    interactions=[flat(v*g) for g in (foot_load,delta_force,diagonal) for v in (e,diff)]
    x=np.column_stack([plain,*interactions])
    prior=np.zeros((len(cuts),5,6));prior[:,:,3:]=OFF[None,:,None]*imu[:,0,None,:3]
    active=im[:,0]|fm[:,0]|em[:,0]|valid[:,0]
    return x,plain.shape[1],prior,active


def delivery(streams,delay):
    if not delay:return streams
    a,b,v=streams["j"]
    return dict(streams,j=(a,b+delay,v))


def crop(streams,cut):
    return {k:tuple(r[s[1]<=cut+1e-10] for r in s) for k,s in streams.items()}


def truth(t,pos,q,ctr):
    times=ctr[:,None]+OFF[None,:]
    assert times.min()>=t[0] and times.max()<=t[-1]
    xyz=np.stack([np.interp(times,t,v) for v in pos.T],axis=2)
    rots=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))(times.ravel()).as_matrix().reshape(len(ctr),5,3,3)
    inv=rots[:,2].transpose(0,2,1)
    return np.concatenate((np.einsum("bij,btj->bti",inv,xyz-xyz[:,2:3]),Rotation.from_matrix((inv[:,None]@rots).reshape(-1,3,3)).as_rotvec().reshape(len(ctr),5,3)),axis=2)


def train():
    specs=[s for s in read(CORPUS/"design.json")["clips"] if s["split"]=="train"]
    assert len(specs)==40
    test=cases()
    for k in ("seed","scene_seed"):
        assert set(s[k] for s in specs).isdisjoint(s[k] for s in test)
    models=ROOT/"models";models.mkdir(exist_ok=True)
    metadata={}
    for stage in ("pre","post"):
        for arm in ("S","J"):
            feats=[]; ys=[]; by={}
            for spec in specs:
                c,s,feet,t,pos,q,info=load(spec);expected=truth(t,pos,q,c)
                tags=(None,) if stage=="pre" else (2,8)
                for ms in tags:
                    cut=CUTOFF(c+(-.020 if ms is None else ms/2000))
                    xx,n,prior,active=features(s,feet,cut,arm);feats.append(xx)
                    ys.append((expected-prior).reshape(len(c),30));by[spec["clip_id"]]=len(c)
            x=np.vstack(feats);y=np.vstack(ys);del feats,ys
            for name,end in ((arm,x.shape[1]),(arm+"0",n)):
                # Keep exactly the same deployed dimensions for the additive ablation.
                base=x[:,:end];mu=base.mean(0);sc=base.std(0).clip(min=1e-6);z=(base-mu)/sc
                y0=y.mean(0);w=np.linalg.solve(z.T@z+len(z)*.03*np.eye(end),z.T@(y-y0))
                full_mu=np.zeros(x.shape[1]);full_sc=np.ones(x.shape[1]);full_w=np.zeros((x.shape[1],30))
                full_mu[:end]=mu;full_sc[:end]=sc;full_w[:end]=w
                np.savez(models/(stage+"_"+name+".npz"),mu=full_mu,scale=full_sc,w=full_w,b=y0)
                metadata[stage+"_"+name]=dict(train_clips=len(specs),samples=len(x),width=x.shape[1],used=end,rows_per_clip=by,
                                               model_sha=sha(models/(stage+"_"+name+".npz")))
    save(ROOT/"train.json",dict(models=metadata,train_ids=[s["clip_id"] for s in specs],
         train_sources={s["clip_id"]:sha(casefile(s)) for s in specs},seed_disjoint=True))


def estimate(stage,arm,x,prior,active):
    with np.load(ROOT/"models"/(stage+"_"+arm+".npz")) as z:
        # Row-wise evaluation also used when the caller presents a single frame.
        raw=np.einsum("ij,jk->ik",(x-z["mu"])/z["scale"],z["w"],optimize=False)+z["b"]
    out=(raw.reshape(-1,5,6)+prior).astype("f4")
    out[:,2]=0.;out[~active]=0.
    return out


if __name__=="__main__":train()
