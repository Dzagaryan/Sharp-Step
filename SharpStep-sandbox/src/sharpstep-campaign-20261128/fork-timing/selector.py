"""Fit paired acquisition policies on the earlier twelve families and measure information value."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
MEASURES=("correct","fraction","psnr","crop8","visible","accepted")
PENALTIES=(100.,10.,1.,.1)


def read(split):
    files=sorted((HERE/"measurements"/split).glob("*.npz"))
    assert len(files)=={"train":12,"test":18}[split]
    groups={}
    for f in files:
        with np.load(f) as z:
            data=dict(z)
        data["fraction"]=100*data["correct"]/data["initial"][None,None,:]
        groups[f.stem]=data
    return groups


def inputs(g,use_command,shift=0):
    s=np.repeat(g["sensor"][:,None,:],8,axis=1)
    texture=np.broadcast_to(g["texture"][None,:,:],(3,8,4))
    if not use_command:
        return np.concatenate([s,texture],axis=-1)
    cmd=np.repeat(np.roll(g["command"],shift,axis=0)[:,None,:],8,axis=1)
    return np.concatenate([s,texture,cmd],axis=-1)


def fit(groups,mode,penalty):
    xs,ys=[],[]
    for g in groups:
        x=inputs(g,mode)
        y=np.moveaxis(g["correct"],1,-1)
        xs.append(x.reshape(-1,x.shape[-1]))
        ys.append((y-y.mean(-1,keepdims=True)).reshape(-1,3))
    x,y=np.concatenate(xs),np.concatenate(ys)
    mean=x.mean(0)
    scale=x.std(0).clip(min=1e-6)
    x=(x-mean)/scale
    bias=y.mean(0)
    weights=np.linalg.solve(x.T@x + len(x)*penalty*np.eye(x.shape[1]), x.T@(y-bias))
    return dict(mean=mean,scale=scale,bias=bias,weights=weights)


def choose(g,mode,weights,shift=0):
    x=(inputs(g,mode,shift)-weights["mean"])/weights["scale"]
    return (x@weights["weights"]+weights["bias"]).argmax(-1)


def picked(metric,idx):
    return np.take_along_axis(np.moveaxis(metric,1,-1),idx[...,None],axis=-1)[...,0]


def dump(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def train():
    groups=read("train")
    bank={}
    validation={}
    for name,mode in (("sensor",False),("command",True)):
        vals=[]
        for penalty in PENALTIES:
            folds=[]
            for key,g in groups.items():
                weights=fit([v for k,v in groups.items() if k!=key],mode,penalty)
                folds.append(picked(g["correct"],choose(g,mode,weights)).mean())
            vals.append(float(np.mean(folds)))
        penalty=PENALTIES[int(np.argmax(vals))]
        bank.update({name+"_"+k:v for k,v in fit(groups.values(),mode,penalty).items()})
        validation[name]=dict(selected=penalty,grid=PENALTIES,validation_correct=vals)
    np.savez(HERE/"policy.npz",**bank)
    dump(HERE/"validation.json",validation)


def bound_actions(correct,shared,cross):
    choice=np.zeros((3,8),dtype=int)
    for eval_ids in (np.arange(4),np.arange(4,8)) if cross else (np.arange(8),):
        train_ids=np.setdiff1d(np.arange(8),eval_ids) if cross else eval_ids
        # Independent photon draws at fixed true branch. No test labels in operational heads.
        score=correct[:,:,train_ids].mean(-1)
        if shared:
            index=np.full(3,score.mean(0).argmax())
        else:
            index=score.argmax(1)
        choice[:,eval_ids]=index[:,None]
    return choice


def describe(values):
    a=np.asarray(values)
    h=t.ppf(.975,len(a)-1)*a.std(ddof=1)/len(a)**.5
    return dict(effect=a.mean(),ci95=[a.mean()-h,a.mean()+h],positive=int((a>0).sum()),negative=int((a<0).sum()))


def test():
    groups=read("test")
    with np.load(HERE/"policy.npz") as z:
        models={k:{m:z[k+"_"+m] for m in ("mean","scale","bias","weights")} for k in ("sensor","command")}
    scores={}
    selections={}
    latent=[]
    for key,g in groups.items():
        choices={k:choose(g,k=="command",v) for k,v in models.items()}
        assert np.array_equal(choices["sensor"],np.broadcast_to(choices["sensor"][0],(3,8)))
        for shift in (1,2):
            choices["wrong"+str(shift)]=choose(g,True,models["command"],shift=shift)
        for i,k in enumerate(("early","middle","late")):
            choices[k]=np.full((3,8),i)
        for cross in (True,False):
            for common in (True,False):
                name=("cross_" if cross else "seen_")+("common" if common else "branch")
                choices[name]=bound_actions(g["correct"],common,cross)
        scores[key]={}
        for arm,idx in choices.items():
            scores[key][arm]={m:float(picked(g[m],idx).mean()) for m in MEASURES}
            scores[key][arm]["clock_motor_lb_no_compute_ms"]=float(np.array([20.,20.,40.])[idx].mean())
            scores[key][arm]["clock_motor_lb_1ms_compute_ms"]=float(np.array([20.,40.,40.])[idx].mean())
            scores[key][arm]["timing_counts"]=np.bincount(idx.ravel(),minlength=3).tolist()
        scores[key]["wrong_mean"]={m:.5*(scores[key]["wrong1"][m]+scores[key]["wrong2"][m]) for m in MEASURES}
        latent.append((choices["command"]!=choices["sensor"]).mean())
        selections[key]={k:a.tolist() for k,a in choices.items()}
    comparisons={}
    pairs=[("command","sensor"),("command","wrong_mean"),("command","early"),("command","middle"),("command","late"),
           ("sensor","early"),("cross_branch","cross_common"),("seen_branch","seen_common"),
           ("cross_branch","sensor"),("seen_branch","sensor"),("cross_common","sensor")]
    for a,b in pairs:
        comparisons[a+"-"+b]={m:describe([v[a][m]-v[b][m] for v in scores.values()]) for m in MEASURES}
    dump(HERE/"results.json",dict(families=scores,comparisons=comparisons,
        changed_fraction=float(np.mean(latent)),initial_mean=float(np.mean([g["initial"].mean() for g in groups.values()]))))
    dump(HERE/"decisions.json",selections)


if __name__=="__main__":
    if sys.argv[1]=="train":
        train()
    elif sys.argv[1]=="test":
        test()
    else:
        raise ValueError(sys.argv[1])
