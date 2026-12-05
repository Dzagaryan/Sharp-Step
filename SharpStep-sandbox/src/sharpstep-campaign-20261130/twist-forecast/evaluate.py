"""Use only common pre-action state and the actually received body velocity; rebuild all pose references."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from state import HERE,samples,HORIZONS
from sensor import load_sensor,estimate

NAMES=("base","xplus","xminus","yplus","yminus","wplus","wminus","mixed")
METHODS=("analytic","state","common","linear","conditioned","opposite","irrelevant","late")

def read(p):
    return json.loads(p.read_text())

def acquire(group,design):
    rows={s["branch"]:s for s in design["clips"] if s["family"]==group["family"]}
    truth=[];deltas=[]
    prefix=None
    for name in NAMES:
        spec=rows[name]
        root=HERE/"physical"/spec["clip_id"]
        if not (root/"complete.json").exists():
            raise FileNotFoundError(root)
        events=read(root/"wire.json")["events"]
        assert len(events)==3 and {e["kind"] for e in events}=={"issued","motor","observer"}
        receipts={e["kind"]:e for e in events}
        for e in events:
            raw=bytes.fromhex(e["hex"])
            assert hashlib.sha256(raw).hexdigest()==e["sha256"] and json.loads(raw)==spec["packet"]
        assert len({e["hex"] for e in events})==1
        b=spec["apply"];cut=b-.020
        assert receipts["observer"]["sim_s"]<=cut and receipts["motor"]["sim_s"]<=b
        target=np.array([spec["packet"][k] for k in ("forward_m_s","left_m_s","yaw_rad_s")])
        deltas.append(target-group["baseline"])
        file=root/"physics/trajectory.npz"
        x,y,prior=samples(file,[cut])
        with np.load(file) as z,np.load(root/"actor.npz") as a:
            # The trajectory retains one pre-zero warmup request, the physical callback starts at zero.
            motor=np.searchsorted(z["body_command_policy_use_s"],a["t"]-1e-8)
            np.testing.assert_allclose(z["body_command_policy_use_s"][motor],a["t"],rtol=0,atol=1e-7)
            np.testing.assert_allclose(z["joint_target_applied_s"][motor],a["t"],rtol=0,atol=1e-7)
            np.testing.assert_allclose(a["cmd"],z["body_command_m_s_rad_s"][0,motor],rtol=0,atol=1e-6)
            np.testing.assert_allclose(a["joints"],z["joint_target_issued_rad"][0,motor],rtol=0,atol=1e-6)
            k=z["time_s"]<=cut+1e-10
            acc=hashlib.sha256()
            for key in ("imu","joints","contacts_n","foot_position_b_m","joint_target_rad","camera_position_m","camera_orientation_wxyz"):
                acc.update(np.ascontiguousarray(z[key][0,k]).tobytes())
            start=int(np.argmin(abs(a["t"]-b)));assert abs(a["t"][start]-b)<1e-7
            np.testing.assert_allclose(a["cmd"][start],target,rtol=0,atol=1e-6)
            np.testing.assert_allclose(a["cmd"][start-1],group["baseline"],rtol=0,atol=1e-6)
            active=(a["t"]>=b-1e-8)&(a["t"]<spec["packet"]["end_sim_s"]-1e-8)
            assert np.max(abs(a["cmd"][active]-target))<1e-6
        if prefix is None:
            prefix=acc.hexdigest();state=x.copy();anchor=prior.copy()
        else:
            assert prefix==acc.hexdigest()
            np.testing.assert_array_equal(x,state);np.testing.assert_array_equal(prior,anchor)
        truth.append(y[0])
    Y=np.stack(truth)
    np.testing.assert_array_equal(Y[:,0],np.broadcast_to(Y[0,0],Y[:,0].shape))
    return state[0],Y,anchor[0],np.stack(deltas)

def state_descriptor(x):
    # Available body gyro, angular acceleration trend, and measured load on four feet.
    return np.column_stack((x[:,-1,:3],x[:,-1,:3]-x[:,-6,:3],x[:,-1,30:34]/100.,x[:,-1,-3:]))

def project(pose,depth):
    a=np.asarray(pose);shape=a.shape[:-1]
    u,v=np.meshgrid(np.linspace(-75,75,9),np.linspace(-41,41,7))
    rays=np.stack((np.ones(63),-2*u.ravel()/276.,-2*v.ravel()/276.),1)*depth
    mats=Rotation.from_rotvec(a[...,3:].reshape(-1,3)).as_matrix().reshape(*shape,3,3)
    xyz=(rays-a[...,:3,None].swapaxes(-1,-2))@mats
    return -138.*xyz[...,1:]/xyz[...,:1]

def errors(p,y):
    p=np.broadcast_to(p,y.shape).copy()
    mm=np.linalg.norm(p[...,:3]-y[...,:3],axis=-1)*1000
    rr=Rotation.from_rotvec(p[...,3:].reshape(-1,3)).inv()*Rotation.from_rotvec(y[...,3:].reshape(-1,3))
    ang=np.rad2deg(rr.magnitude()).reshape(mm.shape)
    pix=[np.linalg.norm(project(p,d)-project(y,d),axis=-1).mean(-1) for d in (.6,1.,3.,8.)]
    return np.stack((mm,ang,*pix),-1)

def fit(z,y,base,delta):
    # Linear response from the actual signed siblings; the composite never enters fitting.
    beta=np.stack([(y[:,1+2*j]-y[:,2+2*j])/(delta[:,1+2*j,j,None,None]-delta[:,2+2*j,j,None,None])
                  for j in range(3)],1)
    zm=z.mean(0);zs=z.std(0).clip(.025);xn=(z-zm)/zs
    def ridge(target,shrink):
        mean=target.mean(0)
        flat=(target-mean).reshape(len(z),-1)
        w=np.linalg.solve(xn.T@xn+len(z)*shrink*np.eye(z.shape[1]),xn.T@flat)
        return mean,w.reshape((z.shape[1],*mean.shape))
    bm,bw=ridge(beta,2.)
    cm,cw=ridge(y[:,:7].mean(1)-base,1.)
    return dict(zm=zm,zs=zs,bm=bm,bw=bw,cm=cm,cw=cw)

def heads(model,z,learned,prior,delta):
    norm=(z-model["zm"])/model["zs"]
    common=(learned+model["cm"]+np.tensordot(norm,model["cw"],axes=(1,0)))[:,None]
    slopes=model["bm"]+np.tensordot(norm,model["bw"],axes=(1,0))
    def action(d):
        return common+np.einsum("nbj,njhk->nbhk",d,slopes)
    # Independent, deterministic source: next family and cyclic branch index;
    # retain its actual announced delta around its own baseline.
    other=np.roll(np.roll(delta,1,axis=0),1,axis=1)
    return dict(analytic=prior[:,None],state=learned[:,None],common=common,linear=common+np.einsum("nbj,jhk->nbhk",delta,model["bm"]),
        conditioned=action(delta),opposite=action(-delta),irrelevant=action(other),late=common)

def scenarios(err,views):
    out={}
    for label,ind in views.items():
        val={m:e[:,ind].mean(1) for m,e in err.items()}
        comp={}
        for a,b in (("conditioned","common"),("linear","common"),("conditioned","linear"),("conditioned","state"),
                    ("conditioned","irrelevant"),("conditioned","opposite"),("common","state")):
            d=val[b]-val[a];n=len(d)
            pop=np.random.default_rng(761234).integers(n,size=(15000,n))
            bs=np.vstack([d[inds].mean(1) for inds in np.array_split(pop,10)])
            comp[a+" vs "+b]=dict(gain=d.mean(0).tolist(),ci=np.quantile(bs,[.025,.975],axis=0).tolist())
        out[label]=dict(means={m:v.mean(0).tolist() for m,v in val.items()},comparisons=comp)
    return out

def main(phase):
    torch.set_num_threads(1)
    data=read(HERE/"design.json")
    group=[r for r in data["families"] if r["split"]==phase]
    packs=[acquire(g,data) for g in group]
    x,y,p,d=[np.stack(col) for col in zip(*packs)]
    net,sc=load_sensor();pred=estimate(x,p,net,sc)
    desc=state_descriptor(x)
    if phase=="dev":
        model=fit(desc,y,pred,d);np.savez(HERE/"response.npz",**model)
    else:
        with np.load(HERE/"response.npz") as f:
            model={k:f[k] for k in f.files}
    estimate_arrays=heads(model,desc,pred,p,d)
    scores={m:errors(z,y) for m,z in estimate_arrays.items()}
    results=scenarios(scores,{"all":np.arange(8),"axis_only":np.arange(1,7),"forward":[1,2],"lateral":[3,4],
        "yaw":[5,6],"composite":[7],"unchanged":[0]})
    np.savez(HERE/(phase+"-predictions.npz"),truth=y,sensor_history=x,delta=d,**estimate_arrays)
    (HERE/(phase+"-results.json")).write_text(json.dumps(dict(families=[v["family"] for v in group],
        horizon_ms=[20,55,100,160],columns=["translation_mm","angle_deg","pixel_0.6m","pixel_1m","pixel_3m","pixel_8m"],
        results=results),indent=1,allow_nan=False)+"\n")

if __name__=="__main__":
    main(sys.argv[1])
