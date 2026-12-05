"""Render the early photograph and evaluate every method at the same nominal-center geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from predict import HERE, BRIDGE, transform
sys.path.insert(0,str(BRIDGE))
import optics
from score import metric, reference_tracks, follow_tracks

cv2.setNumThreads(1)
NAMES=("on_time","early_raw","B","S","F","true_pose","true_pose_depth")
HEIGHT,WIDTH=216,384
focal=276.
u,v=np.meshgrid(np.arange(WIDTH,dtype="f4"),np.arange(HEIGHT,dtype="f4"))
rays=np.stack((np.ones_like(u),(191.5-u)/focal,(107.5-v)/focal),axis=-1)


def warp(raw,relative,depth):
    rotation=Rotation.from_rotvec(relative[3:]).as_matrix().astype("f4")
    origin=relative[:3].astype("f4")
    inverse_depth=1/depth
    directions=rays@rotation.T
    directions+=origin*inverse_depth[...,None] if isinstance(inverse_depth,np.ndarray) else origin*inverse_depth
    assert np.all(directions[...,0]>.01)
    mx=191.5-focal*directions[...,1]/directions[...,0]
    my=107.5-focal*directions[...,2]/directions[...,0]
    im=cv2.remap(raw,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return im,float(np.mean((mx<0)|(mx>383)|(my<0)|(my>215)))


def quality(image,target):
    err=(image.astype("f4")-target)**2
    return [float(10*np.log10(255**2/np.mean(x,dtype="f8"))) for x in (err,err[8:-8,8:-8])]


def calculate(name,out,pred,stats):
    c=next(c for c in optics.D["clips"] if c["clip_id"]==name)
    orig=json.loads((BRIDGE/"scores"/(name+".json")).read_text())
    with np.load(pred/(name+".npz")) as z:
        states={m:z[m] for m in ("B","S","F")}
        centers=z["center"]
        np.testing.assert_array_equal(z["cutoff"],centers-.006)
        cold=z["missing_any_history"].tolist()
    trajectory,pose=optics.load(name);pos,rot=pose(centers)
    truth=transform(trajectory["time_s"],trajectory["camera_position_m"][0],trajectory["camera_orientation_wxyz"][0],centers)
    early_pos,early_rot=pose(centers-.010)
    np.testing.assert_allclose(early_pos+np.einsum("nij,nj->ni",early_rot,truth[:,:3]),pos,atol=1.e-10)
    np.testing.assert_allclose(early_rot@Rotation.from_rotvec(truth[:,3:]).as_matrix(),rot,atol=1.e-10)
    times,weights=optics.render.quadrature(centers-.010,8,48)
    assert times.min()>0 and times.max()<trajectory["time_s"][-1]
    pp,rr=pose(times.ravel());pp=pp.reshape(150,48,3);rr=rr.reshape(150,48,3,3)
    view=optics.render.Renderer.from_pose(pos[0],rot[0],c["scene_seed"],True)
    folder=BRIDGE/"images"/name
    raw_on=np.load(folder/"raw8.npy",mmap_mode="r")
    sharp=np.load(folder/"sharp.npy",mmap_mode="r")
    depth=np.load(folder/"depth.npy",mmap_mode="r")
    noise=optics.TileNoise(c["scene_seed"],1000,"serial",pin=False)
    sha={k:hashlib.sha256() for k in NAMES}
    photo={k:[] for k in NAMES};gray={k:[] for k in NAMES};edges={k:[] for k in (*states,"true_pose","true_pose_depth")}
    timing={k:[] for k in edges}
    try:
        for i in range(150):
            if i in (0,74,149):
                view.paint(pos[i],rot[i]);np.testing.assert_array_equal(optics.render.to_uint8(view.linear.astype("f8")),sharp[i])
            linear=np.zeros((HEIGHT,WIDTH,3),dtype="f8")
            for p,r,w in zip(pp[i],rr[i],weights,strict=True):
                view.paint(p,r);linear+=np.multiply(view.linear,w,dtype="f8")
            noise.prepare(i,8);raw=noise.acquire(linear,i,8)
            if i==0:
                np.testing.assert_array_equal(warp(raw,np.zeros(6),.75)[0],raw)
            images={"on_time":raw_on[i],"early_raw":raw}
            for j,m in enumerate(np.roll(list(edges),i%len(edges))):
                selected=states[m][i] if m in states else truth[i]
                z=depth[i] if m=="true_pose_depth" else .75
                start=perf_counter_ns()
                images[m],outside=warp(raw,selected,z)
                timing[m].append((perf_counter_ns()-start)/1.e6)
                edges[m].append(outside)
            for m,im in images.items():
                sha[m].update(im.tobytes());photo[m].append(quality(im,sharp[i]))
                gray[m].append(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY))
    finally:
        noise.close()
    sharp_gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in sharp]
    windows=[]
    for old in orig["windows"]:
        if not old["primary"]:continue
        first=old["start"];s=slice(first,first+12)
        gt,_,_=reference_tracks(sharp_gray[first],depth[s],pos[s],rot[s],max_depth=1.)
        keep=follow_tracks(sharp_gray[s],gt,2.)[0][-1] if gt.shape[1] else np.zeros(0,bool)
        assert keep.sum()==old["support"]
        scores={m:metric(*follow_tracks(seq[s],gt,2.),keep) if keep.any() else None for m,seq in gray.items()}
        if keep.any():assert scores["on_time"]==old["scores"]["raw8"]
        windows.append(dict(first=first,high=old["ray20"]>=optics.D["train_q75_px192"],support=int(keep.sum()),scores=scores))
    np.testing.assert_allclose(photo["on_time"],orig["photo"]["raw8"],atol=1e-10,rtol=0)
    motion={}
    for m,params in states.items():
        residual_rot=Rotation.from_rotvec(params[:,3:]).inv()*Rotation.from_rotvec(truth[:,3:])
        motion[m]={"translation_mm":(1000*np.linalg.norm(params[:,:3]-truth[:,:3],axis=1)).tolist(),
                   "rotation_deg":np.rad2deg(residual_rot.magnitude()).tolist()}
    record=dict(route=name,times={"early_center":(centers-.010).tolist(),"nominal_center":centers.tolist(),"cutoff":(centers-.006).tolist()},
                hashes={k:h.hexdigest() for k,h in sha.items()},photo=photo,edge_fraction=edges,windows=windows,
                history_under_120ms=cold,pose_error=motion)
    out.mkdir(parents=True,exist_ok=True)
    (out/(name+".json")).write_text(json.dumps(record,allow_nan=False,separators=(",",":"))+"\n")
    if stats:
        stats.mkdir(parents=True,exist_ok=True)
        (stats/(name+".json")).write_text(json.dumps(timing)+"\n")


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("route");a.add_argument("--out",type=Path,default=HERE/"scores");a.add_argument("--pred",type=Path,default=HERE/"predictions")
    a.add_argument("--timing",type=Path)
    o=a.parse_args();calculate(o.route,o.out,o.pred,o.timing)
