"""Causal GS20 motion-field development on held-out archived Go2 pairs."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
sys.path.insert(0,str(RUNS.parent / "restoration"))
from motion_pilot import projected_pixels

SPAN = np.array([-.010,-.005,0.,.005,.010])
DEPTHS=(.6,1.,1.75,5.)
MODES=("S_base","C_base","S_joint","C_joint")
CONDITIONS=("absent","nominal","fast")


def read(path):
    return json.loads(path.read_text())


def split():
    raw = RUNS/"research-scope-v1/fork_confirmation_recordings"
    held = [p for s in ("flat","wave","uneven") for p in sorted(raw.glob("exposure-restoration-state-"+s+"-*"))[:4]]
    train = sorted((RUNS/"research-isaac5-cpu-v1/recordings").glob("*/data/trajectories.npz"))
    return train,[p/"data/trajectories.npz" for p in held]


def streams(z,branch,condition):
    t=z["time_s"]
    def sensor(name, hz, delay):
        stride=round(.005**-1/hz)
        return t[::stride]+delay,t[::stride],z[name][branch,::stride]
    def issued(values,group):
        return z[group+"_available_s"],z[group+"_issued_s"],z[values][branch]
    d={
        "imu":sensor("imu",200 if condition=="fast" else 10,.005 if condition=="fast" else .020),
        "joint":sensor("joints",50,.020),
        "cmd":issued("body_command_m_s_rad_s","body_command"),
        "target":issued("joint_target_issued_rad","joint_target"),
    }
    if condition!="absent":
        d["stance"]=sensor("contacts_n",100,.005)
    return d


def history(stream,ready,lag_s):
    arrival,measured,values=stream
    cut=ready[:,None]-np.asarray(lag_s)
    inds=np.searchsorted(arrival,cut+1e-12,side="right")-1
    if inds.min()<0: raise RuntimeError("Insufficient history")
    if np.any(arrival[inds]>cut+1e-11): raise AssertionError("Future sensor sample")
    return values[inds],cut-measured[inds]


def features(d,ready):
    def unfold(values): return values.reshape(len(ready),-1)
    def series(key,lags):
        values,age=history(d[key],ready,lags)
        return values,[unfold(values),age]
    imu,base=series("imu",[0,.05,.10,.20])
    if "stance" in d:
        f,b=series("stance",[0,.02,.04,.08,.12])
        f=f.clip(0,200)
        base += [unfold(f),b[-1],unfold(np.diff(f,axis=1))]
    joint,j=series("joint",[0,.02,.04,.08,.12])
    q=joint[:,:,:12]
    j += [unfold(np.diff(q,axis=1))]
    cmd,c=series("cmd",[0,.04,.10,.20])
    target,act=series("target",[0,.02,.04,.08,.12])
    c+=act+[unfold(np.diff(target,axis=1)),unfold(np.diff(cmd,axis=1))]
    feat={
        "S_base":np.column_stack(base),
        "C_base":np.column_stack(base+c),
        "S_joint":np.column_stack(base+j),
        "C_joint":np.column_stack(base+j+c+[unfold(target-q)]),
    }
    speed=np.pad(imu[:,0,:3],((0,0),(3,0)))
    return feat, speed[:,None,:]*SPAN[None,:,None]


def truth(z,branch,center):
    t=z["time_s"]
    query=center[:,None]+SPAN
    p=np.stack([np.interp(query,t,k) for k in z["camera_position_m"][branch].T],axis=2)
    r=Slerp(t,Rotation.from_quat(z["camera_orientation_wxyz"][branch][:,[1,2,3,0]]))(query.ravel()).as_matrix().reshape(len(center),len(SPAN),3,3)
    inv=r[:,2].transpose(0,2,1)
    xyz=np.einsum("bij,btj->bti",inv,p-p[:,2:3])
    a=Rotation.from_matrix((inv[:,None]@r).reshape(-1,3,3)).as_rotvec().reshape(xyz.shape)
    return np.concatenate([xyz,a],axis=2)


def load(path,condition,check):
    meta=read(path.with_name("metadata.json"))
    with np.load(path,allow_pickle=False) as z:
        clock=z["time_s"]
        center=(np.arange(int(clock[-1]*30))+.5)/30
        center=center[(center>.5)&(center+SPAN[-1]<=clock[-1])]
        ready=center+.01
        branches=[]
        for k in range(len(meta["runs"])):
            d=streams(z,k,condition)
            feat,prior=features(d,ready)
            if check:
                for i in (len(ready)//3,2*len(ready)//3):
                    tr={name:tuple(v[available<=ready[i]+1e-12] for v in (available,measured,values)) for name,(available,measured,values) in d.items()}
                    m,p=features(tr,ready[i:i+1])
                    for name in MODES: np.testing.assert_array_equal(m[name],feat[name][i:i+1])
                    np.testing.assert_array_equal(p,prior[i:i+1])
            branches.append((feat,prior,truth(z,k,center)))
    return meta["seed"],branches


def fit(rows,mode):
    x=np.concatenate([feat[mode] for _,bs in rows for feat,_,_ in bs])
    y=np.concatenate([truth-prior for _,bs in rows for _,prior,truth in bs])
    y=y.reshape(len(x),-1)
    mean=x.mean(axis=0); scale=x.std(axis=0).clip(min=1e-6); y0=y.mean(axis=0)
    X=(x-mean)/scale
    weights=np.linalg.solve(X.T@X+len(X)*.03*np.eye(X.shape[1]),X.T@(y-y0))
    return dict(mean=mean,scale=scale,weights=weights,intercept=y0)


def predict(model,input,prior):
    y=(input-model["mean"])/model["scale"]@model["weights"]+model["intercept"]
    return prior+y.reshape(prior.shape)


def errors(pred,gt):
    delta=pred-gt
    out={"z_rmse_mm":np.sqrt(np.mean(delta[:,:,2]**2))*1000,
         "roll_rmse_deg":np.rad2deg(np.sqrt(np.mean(delta[:,:,3]**2))),
         "pitch_rmse_deg":np.rad2deg(np.sqrt(np.mean(delta[:,:,4]**2)))}
    for depth in DEPTHS:
        px=projected_pixels(pred,depth)-projected_pixels(gt,depth)
        out[f"proj_rmse_px_{depth}m"]=np.sqrt(np.mean(np.sum(px**2,axis=-1)))
    return out


def evaluate():
    train,held=split()
    out={"recorder_type":"archived Isaac 5.1 CPU paired forks, GS20 estimated from reference trajectory",
         "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "protocol_sha256":hashlib.sha256((HERE/"protocol.json").read_bytes()).hexdigest(),
         "sources_sha256":{str(p.relative_to(RUNS)):hashlib.sha256(p.read_bytes()).hexdigest() for p in train+held}}
    n_val=None
    for condition in CONDITIONS:
        rows=[load(p,condition,False) for p in train]
        models={m:fit(rows,m) for m in MODES}
        for m in MODES: np.savez_compressed(HERE/f"model-{condition}-{m}.npz",**models[m])
        data={}
        for path in held:
            seed,branches=load(path,condition,True)
            gt=np.concatenate([t for _,_,t in branches])
            record={"gyro":errors(np.concatenate([p for _,p,_ in branches]),gt)}
            for m in MODES:
                motions=[predict(models[m],x[m],p) for x,p,_ in branches]
                record[m]=errors(np.concatenate(motions),gt)
            data[str(seed)]=record
        agg={m:{k:float(np.mean([r[m][k] for r in data.values()])) for k in next(iter(data.values()))[m]} for m in ("gyro",*MODES)}
        k="proj_rmse_px_1.0m"
        diff=np.array([r["S_joint"][k]-r["C_joint"][k] for r in data.values()])
        rng=np.random.default_rng(5267)
        bounds=np.percentile(rng.choice(diff,(10000,len(diff))).mean(axis=1),[2.5,97.5]).tolist()
        out[condition]={"mean_metrics":agg,"by_seed":data,"paired_projection_gain_of_commands_px":{"mean":float(diff.mean()),"descriptive_percentiles_95":bounds},
                        "projection_recommendation":min(agg,key=lambda m:agg[m][k])}
        n_val=len(data)
    out["validation_seeds"]=n_val
    out["causal_prefix_rechecks"]=len(held)*2*2*len(CONDITIONS)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    return out


if __name__=="__main__":
    report=evaluate()
    for condition in CONDITIONS:
        row=report[condition]
        print(condition,row["projection_recommendation"],{m:round(x["proj_rmse_px_1.0m"],4) for m,x in row["mean_metrics"].items()},row["paired_projection_gain_of_commands_px"])
