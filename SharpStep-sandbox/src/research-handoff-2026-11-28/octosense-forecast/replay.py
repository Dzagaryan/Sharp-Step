"""Blocked cross-validation of incremental motor-target information on one Go2-W log."""
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "cache/octosense/short/data.h5"
HORIZON = .020


def held(times, values, query):
    idx = np.searchsorted(times, query, side="right") - 1
    assert np.all(idx >= 0) and np.all(times[idx] <= query)
    return values[idx]


def command_history(times, targets, anchors, shift):
    q = held(times, targets, anchors[:,None] - shift - np.array([0,.020,.040,.080]))
    return np.concatenate([q[:,0], (q[:,1:]-q[:,:1]).reshape(len(q),-1)], axis=1)


def target_rotation(times, gyro, anchors):
    ticks = anchors[:,None] + np.linspace(0,HORIZON,21)
    assert ticks.max() <= times[-1] and ticks.min() >= times[0]
    omega = np.stack([np.interp(ticks, times, g) for g in gyro.T], axis=-1)
    rotation = Rotation.identity(len(anchors))
    for i in range(20):
        rotation = rotation * Rotation.from_rotvec((omega[:,i]+omega[:,i+1])*.0005)
    return rotation.as_rotvec()


def predict(x, y, train, test):
    mean, scale = x[train].mean(0), x[train].std(0)
    scale[scale < 1e-8] = 1
    a, b = (x[train]-mean)/scale, (x[test]-mean)/scale
    center = y[train].mean(0)
    reg = np.eye(a.shape[1]) * len(a) * .03
    return center + b @ np.linalg.solve(a.T @ a + reg, a.T @ (y[train]-center))


def main():
    with h5py.File(DATA) as recording:
        it = recording["vectornav/t"][:]
        gyro = recording["vectornav/ang_vel_raw"][:]
        ct = recording["robot/low_cmd/t"][:]
        targets = recording["robot/low_cmd/motor_q"][:,:12]
        state = recording["robot/low_state"]
        st = state["t"][:]
        legs = np.column_stack([state["motor_q"][:,:12],state["motor_dq"][:,:12],state["foot_force"][:]])
        anchors = recording["img/left/t"][::2]
    assert all(np.all(np.diff(stream)>0) for stream in (ct,it,st))
    changed_t = ct[1:][np.any(np.diff(targets,axis=0)!=0,axis=1)]
    begin = max(it[0]+.080, ct[0]+.280, changed_t[0], st[0]+.100)
    anchors = anchors[(anchors>=begin)&(anchors<=it[-1]-HORIZON)]
    change_age = anchors-held(changed_t,changed_t,anchors)
    g = held(it,gyro,anchors[:,None]-np.array([0,.005,.010,.020,.040,.080]))
    prior = g[:,0]*HORIZON
    y = target_rotation(it, gyro, anchors)
    g = g.reshape(len(anchors),-1)
    measured = held(st,legs,anchors[:,None]-np.array([0,.050,.100])).reshape(len(anchors),-1)
    features = {"gyro_history":g,"gyro_legs":np.column_stack([g,measured])}
    for name, shift in (("gyro_targets",0),("gyro_delayed_targets",.200)):
        q = command_history(ct,targets,anchors,shift)
        features[name] = np.column_stack([g,q])
        features[name.replace("gyro_", "gyro_legs_")] = np.column_stack([g,measured,q])
    preds = {"gyro_hold":prior, **{k:np.empty_like(y) for k in features}}
    edges = np.linspace(anchors[0],anchors[-1],7)
    block = np.searchsorted(edges[1:-1],anchors,side="right")
    for j in range(6):
        test = block == j
        train = (anchors < edges[j]-.350) | (anchors > edges[j+1]+.350)
        assert train.any() and test.any() and not (train & test).any()
        for name,x in features.items():
            preds[name][test] = prior[test] + predict(x,y-prior,train,test)
    errors = {k: np.linalg.norm(np.rad2deg(p-y),axis=1) for k,p in preds.items()}
    def scores(mask):
        return dict(anchors=int(mask.sum()), recent_target_change_pct=float((change_age[mask]<=.020).mean()*100),
                    rmse_deg={k:float(np.sqrt(np.mean(v[mask]**2))) for k,v in errors.items()})
    out = dict(data=DATA.name,horizon_ms=20,elapsed_s=float(anchors[-1]-anchors[0]),
               edges_s=edges.tolist(),all=scores(np.ones(len(anchors),bool)),by_block=[scores(block==j) for j in range(6)])
    forward = block >= 4
    forward_scores = {}
    for name,x in features.items():
        estimate = prior[forward] + predict(x,y-prior,anchors<edges[4]-.350,forward)
        delta = np.rad2deg(estimate-y[forward])
        forward_scores[name] = float(np.sqrt(np.mean(np.sum(delta**2,axis=1))))
    out["forward"] = dict(anchors=int(forward.sum()),rmse_deg=forward_scores)
    (HERE/"results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    with (HERE/"errors.csv").open("w") as f:
        writer=csv.writer(f)
        writer.writerow(["anchor_s","block","last_target_change_age_s",*errors])
        writer.writerows(zip(anchors,block,change_age,*errors.values()))


if __name__ == "__main__":
    main()
