from pathlib import Path
import hashlib
import json
import os
import pickle
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from features import BASE, HERE, GROUPS, load, old, parts


HORIZ = (20, 50)
ALLOWED = {
    "original": ["original"],
    "instruments": ["original","instruments"],
    "previous": ["original","instruments","previous"],
    "legs": ["original","instruments","previous","legs"],
    "wheel_packet": ["original","instruments","previous","wheel_packet"],
    "all": ["original","instruments","previous","legs","wheel_packet","all"],
    "one_packet": ["original","instruments","previous","one_packet"],
}


def optics(split, horizon, K):
    parent = BASE/"go2-early-pixel-ipc"
    folder = (parent/"residual" if split=="test" else parent)/"records"/split
    items = [w for w in json.loads((BASE/"go2-motor-pixels/design.json").read_text())["windows"] if w["split"]==split]
    rows = []
    for i, w in enumerate(items):
        with np.load(folder/f"{w['j']}.npz") as r:
            ids = r["ids"+str(horizon)]
            uv = r["uv"][ids]
            observed = r["obs"+str(horizon)]
            local = r["res"][ids] * r["good"][ids,None] * (.001*horizon/float(r["dt"]))
            bearings = np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(ids))]
            rows.append((np.full(len(ids),i),bearings,local,observed))
    return (np.array([w["clock"] for w in items]), np.array([w["block"] for w in items]),
            *[np.concatenate(v) for v in zip(*rows)])


def pixel_metric(bank, angles, K, share):
    times, _, group, rays, local, measured = bank
    rot = Rotation.from_rotvec(angles).as_matrix()
    changed = np.einsum("ni,nij->nj", rays, rot[group])
    pred = changed[:,:2] / changed[:,2:3] * np.diag(K)[:2] + K[:2,2] + share*local
    dist = .4*np.linalg.norm(pred-measured,axis=1)
    n = np.bincount(group,minlength=len(times))
    return np.divide(np.bincount(group,weights=dist,minlength=len(n)),n,out=np.full(len(n),np.nan),where=n>0)


def standardize(input_rows):
    mean = input_rows.mean(axis=0)
    std = input_rows.std(axis=0)
    active = std > 1e-5
    return mean[active], std[active], active


def design(input_rows, model):
    return ((input_rows[:, model["active"]]-model["mean"])/model["std"]).clip(-12,12).astype("f4")


def output(input_rows, model, tag):
    xx = design(input_rows, model)
    if tag == "hold":
        return np.zeros((len(xx), 6))
    if tag.startswith("ridge"):
        return (xx@model[tag] + model["offset"]) * model["scale"]
    x = xx
    for i, (w, bias) in enumerate(model[tag]):
        x = x@w.T + bias
        if i < 2:
            x = np.maximum(0.,x)
    return (xx@model["ridge0.3"] + model["offset"] + x) * model["scale"]


def train_group(rows, target):
    mu, sd, active = standardize(rows)
    scale = np.maximum(np.std(target,axis=0),1e-7).astype("f4")
    y = (target/scale).astype("f4")
    model = {"mean":mu, "std":sd, "active":active, "scale":scale, "offset":y.mean(axis=0)}
    x = design(rows,model)
    xd = x.astype("f8")
    centered = y-model["offset"]
    for reg in (.03,.3):
        cov = xd.T@xd
        cov.flat[::len(cov)+1] += reg*len(x)
        model[f"ridge{reg}"] = np.linalg.solve(cov,xd.T@centered).astype("f4")
    z = torch.from_numpy(x)
    residual = torch.from_numpy(centered - x@model["ridge0.3"])
    torch.manual_seed(614531)
    gr = torch.Generator().manual_seed(759182)
    mlp = torch.nn.Sequential(torch.nn.Linear(x.shape[1],64),torch.nn.ReLU(),
                              torch.nn.Linear(64,64),torch.nn.ReLU(),torch.nn.Linear(64,6))
    torch.nn.init.zeros_(mlp[-1].weight)
    torch.nn.init.zeros_(mlp[-1].bias)
    opt = torch.optim.AdamW(mlp.parameters(),lr=.0008,weight_decay=.005)
    for step in range(1,1001):
        ids = torch.randint(len(z),(128,),generator=gr)
        opt.zero_grad()
        torch.nn.functional.smooth_l1_loss(mlp(z[ids]),residual[ids]).backward()
        opt.step()
        if step in (100, 350, 1000):
            model[f"mlp{step}"] = [(a.weight.detach().numpy().copy(),a.bias.detach().numpy().copy()) for a in mlp if isinstance(a,torch.nn.Linear)]
    return model


def rotations(models, data, X, info, T):
    by = {}
    baseline = old.feats(data,T)
    for h in HORIZ:
        offset = 0 if h == 20 else 3
        held = info["gyro"]*h*.001
        by[h] = {("original","hold"): held,
                 ("original","legacy"): held + old.predict(models["archived"][h,"sensor"],old.designmat(baseline,"sensor")),
                 ("legs","legacy"): held + old.predict(models["archived"][h,"current"],old.designmat(baseline,"current"))}
        for g in GROUPS:
            for t in ("ridge0.03","ridge0.3","mlp100","mlp350","mlp1000"):
                by[h][g,t] = held + output(X[g],models[g],t)[:,offset:offset+3]
    return by


def main():
    os.sched_setaffinity(0,{9,11})
    torch.set_num_threads(2)
    d, K = load()
    t0 = old.rigdata()[0]["left_t"][0]
    train = t0 + np.arange(.15,47.85,.02)
    X, info = parts(d,train)
    target = np.concatenate([old.actual(d,train,h)-info["gyro"]*.001*h for h in HORIZ],axis=1)
    models = {g:train_group(X[g],target) for g in GROUPS}
    with (BASE/"go2-motor-pixels/parameters.pkl").open("rb") as f:
        models["archived"] = pickle.load(f)[0]
    opt = {h:optics("val",h,K) for h in HORIZ}
    times = opt[50][0]
    x, vv = parts(d,times)
    rot = rotations(models,d,x,vv,times)
    report = {}
    pick = {}
    for h in HORIZ:
        results = {(g,t,p):float(np.nanmean(pixel_metric(opt[h],v,K,p))) for (g,t),v in rot[h].items() for p in (0.,.5)}
        pick[h] = {group:min((q for q in results if q[0] in allowed),key=results.get) for group,allowed in ALLOWED.items()}
        for group in GROUPS:
            pick[h][group+"_own"] = min((q for q in results if q[0]==group),key=results.get)
        pick[h]["leg_neural"] = min((q for q in results if q[0]=="legs" and q[1].startswith("mlp")),key=results.get)
        pick[h]["previous_neural"] = min((q for q in results if q[0]=="previous" and q[1].startswith("mlp")),key=results.get)
        report[h] = {"/".join(map(str,k)):v for k,v in results.items()}
    content = pickle.dumps(models,protocol=4)
    (HERE/"models.pkl").write_bytes(content)
    frozen = {"unix":time.time(),"training_times":len(train),"sha256":hashlib.sha256(content).hexdigest(),
              "files":{f:hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in ("features.py","fit_models.py","PROTOCOL.md","DELIVERY.md")},
              "selection":pick,"validation":report}
    (HERE/"frozen.json").write_text(json.dumps(frozen,indent=1)+"\n")
    print(pick, flush=True)


if __name__ == "__main__":
    main()
