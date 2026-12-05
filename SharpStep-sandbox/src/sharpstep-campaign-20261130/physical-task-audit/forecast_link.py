"""Pair strictly earlier frozen motion forecasts with the image-only survival of landmarks."""
import json
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

from sensors import CACHE, FEET, HERE, MISSIONS, PROJ, Reference, read

FROZEN = PROJ/"runs/sharpstep-campaign-20261128/physical-forecast-missions/full-state/proper-state"
MODELS = json.loads((FROZEN/"frozen.json").read_text())["models"]


def idx(t, query, max_age):
    i = np.searchsorted(t, query, "right")-1
    kept = np.maximum(i,0)
    return kept, ((i>=0) & ((query-t[kept])<=max_age)).all(1)


def forecasts(tag, camera):
    folder = CACHE/tag
    ts = camera.ts
    shutter = ts-.0055
    h = (shutter-.025)[:,None] + np.array([-.100,-.040,-.015,0.])
    _, raw = read(folder,"stim320_imu",["timestamp","ang_vel"])
    gt = raw["timestamp"]-camera.origin
    gi, eligible = idx(gt,h,.006)
    gyro = raw["ang_vel"][gi]
    _, raw = read(folder,"anymal_command_twist",["timestamp","angular","linear"])
    ct = raw["timestamp"]-camera.origin
    ci, valid = idx(ct,h,.2)
    now = np.column_stack([raw["angular"][:,2],raw["linear"][:,:2]])[ci]
    _, stale = idx(ct,h-.25,.2)
    eligible &= valid & stale & (ts>=2)
    extra = []
    fields = ["joint_positions","joint_velocities",*[f+"_state" for f in FEET],*[f+"_wrench_force" for f in FEET]]
    for name, keys in (("anymal_imu",["ang_vel","lin_acc"]),("anymal_state_state_estimator",fields)):
        _, raw = read(folder,name,["timestamp",*keys])
        ii, ok = idx(raw["timestamp"]-camera.origin,h,.020)
        eligible &= ok
        for k in keys:
            values = raw[k]
            if k.endswith("_state"):
                assert np.isin(values,[0,1,2]).all()
                values = np.column_stack([values==1,values==2])
            vec = values[ii].reshape(len(ts),-1)
            eligible &= np.isfinite(vec).all(1)
            extra.append(vec)
    # Match the complete population used in the frozen study.
    tick = shutter[:,None] + np.arange(12)*.001
    right = np.searchsorted(gt,tick)
    eligible &= ((right>0)&(right<len(gt))).all(1)
    right=right.clip(1,len(gt)-1)
    span=gt[right]-gt[right-1]
    eligible &= (span<=.006).all(1)
    _, raw = read(folder,"stim320_imu",["ang_vel"])
    fraction=((tick-gt[right-1])/span)[...,None]
    g=raw["ang_vel"][right-1]+fraction*(raw["ang_vel"][right]-raw["ang_vel"][right-1])
    target=((g[:,:-1]+g[:,1:])*.5).sum(axis=1)
    recorded=json.loads((FROZEN/"results.json").read_text())["missions"][tag]
    assert eligible.sum()==recorded["valid"]
    out={}
    for arm,m in MODELS.items():
        if arm not in ("body","current"):
            continue
        cols=[gyro.reshape(len(ts),-1)]
        if arm=="current":
            cols.append(now.reshape(len(ts),-1))
        x=np.column_stack([*cols,*extra])
        est=11*gyro[:,-1]+((x-m["mx"])/m["sx"])@m["coef"]+m["my"]
        err=np.linalg.norm(target[eligible]-est[eligible],axis=1).mean()
        np.testing.assert_allclose(err,recorded["all"][arm],rtol=1e-9)
        out[arm]=camera.axes.apply(est/1000)
    return eligible,out


def projection_score(v, sensor):
    pix=np.array([[x*480,y*320] for x in (.25,.5,.75) for y in (.3,.5,.7)])
    uv=cv2.fisheye.undistortPoints(pix[:,None],sensor.k,sensor.d)[:,0]
    rays=np.column_stack([uv,np.ones(len(uv))])
    rotation=Rotation.from_rotvec(v)
    mapped=cv2.fisheye.projectPoints(rotation.inv().apply(rays)[:,None],np.zeros(3),np.zeros(3),sensor.k,sensor.d)[0][:,0]
    return float(np.quantile(np.linalg.norm(mapped-pix,axis=1),.9))


def main():
    result={}
    points=[]
    for tag in MISSIONS:
        camera=Reference(tag)
        obs=json.loads((HERE/(tag+".json")).read_text())
        mask, pred=forecasts(tag,camera)
        scores=[]
        for row in obs:
            i=row["start"]
            if not (row["ref"]["eligible"] and mask[i]):
                continue
            counts=row["arms"]["raw"]["counts"]
            loss=1.-counts[-1]/counts[0] if counts[0] else 1.
            entry=dict(tag=tag,start=i,loss=loss,measured_trace=row["ref"]["trace_px"][0],
                       future_angle=row["ref"]["angle_deg"],**{a:projection_score(p[i],camera) for a,p in pred.items()})
            scores.append(entry)
        measures=("body","current","measured_trace","future_angle")
        rho={k:float(spearmanr([o[k] for o in scores],[o["loss"] for o in scores]).statistic) for k in measures}
        result[tag]=dict(n=len(scores),rho=rho,delta=rho["current"]-rho["body"])
        points.extend(scores)
    draws=np.random.default_rng(391172).integers(len(MISSIONS),size=(20000,len(MISSIONS)))
    diff=np.array([o["delta"] for o in result.values()])
    summary=dict(n=len(points),mean_rho={k:float(np.mean([x["rho"][k] for x in result.values()])) for k in measures},
                 delta=float(diff.mean()),ci=np.quantile(diff[draws].mean(1),[.025,.975]).tolist())
    (HERE/"forecast-results.json").write_text(json.dumps(dict(summary=summary,missions=result,points=points),
                                                    indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()

