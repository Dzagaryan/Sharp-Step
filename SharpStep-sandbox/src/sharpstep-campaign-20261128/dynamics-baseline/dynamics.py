"""Causal command-to-motion step-response baselines in body camera coordinates."""
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
CAMP=HERE.parent
sys.path.insert(0,str(CAMP/"fast-imu"))
import motion

KNOTS=motion.NODES
GRID_DELAY=np.array([0,5,10,15,20])/1000
GRID_TAU=np.array([5,10,20,40,80,160])/1000
GRID_RIDGE=(.001,.01,.1,1.)


def pack_inputs(centers,cut,measured,receipt):
    command=receipt["packet"]
    knots=centers[:,None]+KNOTS
    cutoff=cut[:,None]
    active=cut>=receipt["sim_s"]-motion.TOL
    amplitude=active*(float(command["yaw_rad_s"])-measured)
    return knots,cutoff,amplitude,command["apply_sim_s"],command["end_sim_s"]


def first_order(record,delay,tau):
    t,cut,u,start,end=record
    def integrated(event):
        age=np.maximum(t-np.maximum(cut,event+delay),0.)
        return age+tau*np.expm1(-age/tau)
    area=integrated(start)-integrated(end)
    return (area-area[:,2,None])*u[:,None]


def fir(record):
    t,cut,u,start,end=record
    t=np.maximum(t,cut)[:,:,None]
    cut=cut[:,:,None]
    limits=np.arange(8)*.010
    def integral(x):
        return (np.maximum(x,0.)**2-np.maximum(x-.010,0.)**2)/.020
    def response(event):
        d=t-event-limits
        c=cut-event-limits
        return integral(d)-integral(c)-(t-cut)*np.clip(c/.010,0.,1.)
    a=response(start)-response(end)
    return (a-a[:,2:3])*u[:,None,None]


@dataclass
class Family:
    cmd:list
    target:np.ndarray


def development():
    design=motion.read(motion.DEV/"design.json")
    heads=motion.load_heads()
    bank={}
    for spec in design["clips"]:
        name=spec["family"]
        directory=motion.DEV/"physical"/spec["clip_id"]
        seg=motion.load_streams(directory/"physics/trajectory.npz",0)
        receipt=motion.packet(directory)
        centers=receipt["packet"]["apply_sim_s"]+np.arange(-8,29)*.005
        cut=motion.cutoffs(centers,"pre")
        ready=motion.features(seg,centers,cut,"fast")
        reg,_,gain=heads["fast","pre"]
        y=motion.truth(seg,centers)-motion.sensor(ready,reg,gain)
        bank.setdefault(name,[]).append((pack_inputs(centers,cut,ready[2],receipt),y))
    groups=[]
    for name,rows in sorted(bank.items()):
        assert len(rows)==3
        target=np.stack([r[1] for r in rows])
        groups.append(Family([r[0] for r in rows],target-target.mean(0,keepdims=True)))
    assert len(groups)==3
    return groups


def matrices(groups,extract):
    xs,ys=[],[]
    for g in groups:
        x=np.stack([extract(cmd) for cmd in g.cmd])
        x-=x.mean(0,keepdims=True)
        xs.append(x.reshape(-1,x.shape[-1]))
        ys.append(g.target.reshape(-1,6))
    return np.stack(xs),np.stack(ys)


def scalar_fit(x,y):
    a=x.ravel(); b=y[...,5].ravel()
    return max(0.,float(a@b/max(a@a,1e-25)))


def fir_fit(x,y,penalty):
    x=x.reshape(-1,x.shape[-1]); y=y.reshape(-1,6)
    scale=np.maximum(np.sqrt(np.mean(x**2,axis=0)),1e-10)
    z=x/scale
    return np.linalg.solve(z.T@z+len(z)*penalty*np.eye(z.shape[1]),z.T@y)/scale[:,None]


def train():
    groups=development()
    masks=np.arange(len(groups))
    trial=[]
    for lag in GRID_DELAY:
        for tau in GRID_TAU:
            x,y=matrices(groups,lambda cmd:first_order(cmd,lag,tau)[:,:,None])
            errors=[]
            for i in masks:
                gain=scalar_fit(x[masks!=i],y[masks!=i])
                errors.append(np.mean((x[i,:,0]*gain-y[i,:,5])**2))
            trial.append(dict(lag=float(lag),tau=float(tau),mse=float(np.mean(errors)),folds=errors))
    winner=min(trial,key=lambda m:m["mse"])
    x,y=matrices(groups,lambda cmd:first_order(cmd,winner["lag"],winner["tau"])[:,:,None])
    gain=scalar_fit(x,y)
    x,y=matrices(groups,fir)
    fir_trials=[]
    for penalty in GRID_RIDGE:
        errors=[]
        for i in masks:
            w=fir_fit(x[masks!=i],y[masks!=i],penalty)
            errors.append(np.mean((x[i]@w[:,5]-y[i,:,5])**2))
        fir_trials.append(dict(penalty=penalty,mse=float(np.mean(errors)),folds=errors))
    pen=min(fir_trials,key=lambda m:m["mse"])["penalty"]
    w=fir_fit(x,y,pen)
    summary=dict(lag=winner["lag"],tau=winner["tau"],gain=gain,penalty=pen,fir_weights=w.tolist(),
                 first_order_grid=trial,fir_grid=fir_trials,dev_families=3,windows=333)
    (HERE/"development.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


def corrections(inputs,weights):
    step=np.zeros((len(inputs[0]),5,6))
    step[:,:,5]=first_order(inputs,weights["lag"],weights["tau"])*weights["gain"]
    if np.all(np.max(inputs[0],axis=1)<=inputs[1][:,0]+1e-12):
        step.fill(0.)
        full=np.zeros_like(step)
    else:
        full=fir(inputs)@np.asarray(weights["fir_weights"])
    yaw=np.zeros_like(full);yaw[:,:,5]=full[:,:,5]
    rotation=np.zeros_like(full);rotation[:,:,3:]=full[:,:,3:]
    return dict(fopdt=step,fir_yaw=yaw,fir_rotation=rotation,fir_pose=full)


if __name__=="__main__":train()
