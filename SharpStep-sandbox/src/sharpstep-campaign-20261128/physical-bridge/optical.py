"""Angular-only, per-ray RMS blur in the rectified stereo scorer's pixels."""
import argparse
import csv

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from bridge import SUPPORT, json_out, optimum
from octosense_replay import WIDTH
from video import HERE, N, load


def rectified_camera(data,imu_to_camera):
    w,h = data["resolution"]
    wh = (WIDTH,round(WIDTH*h/w))
    scale = np.diag([WIDTH/w,wh[1]/h,1])
    k = [scale @ data[f"{s}_intrinsics"] for s in ("left","right")]
    inverse = np.linalg.inv(data["right_to_left"])
    r,_,p,*_ = cv2.stereoRectify(k[0],data["left_dist"],k[1],data["right_dist"],
                                 wh,inverse[:3,:3],inverse[:3,3],alpha=0)
    x,y = np.meshgrid((np.arange(4)+.5)*wh[0]/4,(np.arange(3)+.5)*wh[1]/3)
    rays = np.column_stack((x.ravel(),y.ravel(),np.ones(x.size))) @ np.linalg.inv(p[:,:3]).T
    return rays,p[:,:3],r@imu_to_camera


def footprint(data,centers,camera):
    rays,k,axes = camera
    grid = centers.reshape(-1,1)+np.linspace(-.005,.005,21)
    t = data["imu_t"]
    imu = np.stack([np.interp(grid,t,v) for v in data["gyro"].T],axis=-1)
    w = imu@axes.T
    rot = Rotation.identity(len(grid))
    traj = []
    for j in range(21):
        if j:
            rot = rot*Rotation.from_rotvec(.00025*(w[:,j-1]+w[:,j]))
        proj = np.einsum("ri,nij->nrj",rays,rot.as_matrix()) @ k.T
        assert np.all(proj[:,:,2] > .8)
        traj.append(proj[:,:,:2]/proj[:,:,2:])
    xy = np.stack(traj,axis=1)
    weights = np.ones(21)/20
    weights[[0,-1]]*=.5
    avg = np.einsum("t,ntrj->nrj",weights,xy)
    var = np.einsum("t,ntrj->nr",weights,(xy-avg[:,None])**2)
    return np.sqrt(var).mean(axis=1).reshape(centers.shape)


def score(ride):
    data,blocks,_ = load(ride)
    with np.load(HERE/"frozen.npz") as model:
        camera = rectified_camera(data,model["transform"])
    if ride=="calibration":
        label = np.load(SUPPORT/"stereo_matches.npy")
        use = (4,5)
    else:
        label = np.stack([np.load(HERE/f"long-stereo-{b}.npy") for b in range(6)])
        use = range(6)
    with (HERE/f"{ride}-choices.csv").open() as f:
        records = [r for r in csv.DictReader(f) if r["duration_ms"]=="10" and r["method"]
                   in ("periodic","future_min_blur","future_max_stereo")]
    result, centered, all_scores = {}, [], {}
    for b in use:
        blur = footprint(data,blocks[b].left_s,camera)
        y = label[b]
        paths = {"future_min_optical":optimum(-blur)}
        for method in ("periodic","future_min_blur","future_max_stereo"):
            paths[method]=np.array([int(r["choice"]) for r in records if r["method"]==method and int(r["block"])==b])
        centered.append(np.column_stack(((blur-blur.mean(axis=1,keepdims=True)).ravel(),
                                         (y-y.mean(axis=1,keepdims=True)).ravel())))
        for method,idx in paths.items():
            assert len(idx)==N
            all_scores.setdefault(method,[]).append(np.column_stack((blur[np.arange(N),idx],y[np.arange(N),idx])))
    for j,block in enumerate([*use,"all"]):
        xy = np.concatenate(centered) if block=="all" else centered[j]
        metric = {}
        for method,arrays in all_scores.items():
            a = np.concatenate(arrays) if block=="all" else arrays[j]
            metric[method] = dict(mean_spread_px=float(a[:,0].mean()),mean_matches=float(a[:,1].mean()),
                                  spread_above_1px_pct=float(100*(a[:,0]>1).mean()))
        result[str(block)] = dict(metrics=metric, corr_within_slot=float(np.corrcoef(xy.T)[0,1]))
    json_out(f"{ride}-optical.json",result)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ride",choices=["calibration","holdout"])
    score(parser.parse_args().ride)
