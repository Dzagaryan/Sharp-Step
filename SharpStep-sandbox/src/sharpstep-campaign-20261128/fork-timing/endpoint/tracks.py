"""Score complete, equal-duration LK tracks from a common observed first image."""
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from fork_capture import BRANCHES,families,save_npz
from measure import LK,REPEATS,observe,project
cv2.setNumThreads(1)


def geometry(world,p,r,depth):
    uv,z=project(world,p,r)
    h,w=depth.shape
    inside=(z>0)&(uv[:,0]>=1)&(uv[:,0]<w-1)&(uv[:,1]>=1)&(uv[:,1]<h-1)
    ix=np.rint(uv).astype(int).clip([0,0],[w-1,h-1])
    visible=inside & (np.abs(depth[ix[:,1],ix[:,0]]-z) <= .015+.03*z)
    return uv,visible


def score_chain(images,known,initial):
    pts=initial.copy()
    valid=np.ones(len(pts),bool)
    held=valid.copy()
    result={}
    for frame in range(1,len(images)):
        q,ok,_=cv2.calcOpticalFlowPyrLK(images[frame-1],images[frame],pts,None,**LK)
        back,bw,_=cv2.calcOpticalFlowPyrLK(images[frame],images[frame-1],q,None,**LK)
        valid &= ok[:,0].astype(bool) & bw[:,0].astype(bool) & (np.linalg.norm(back[:,0]-pts[:,0],axis=1)<=1.5)
        error=np.linalg.norm(q[:,0]-known[frame],axis=1)
        held &= valid & (error<=1.5)
        if frame in (2,11):
            result[frame]=(np.where(valid,np.minimum(2.,error*.5),2.),held.copy(),valid.copy())
        pts=q
    return result


def run(job):
    split,key,group=job
    out=HERE/"measurements"/split/(key+".npz")
    if out.exists():
        return
    with np.load(HERE.parent/"optics"/split/(key+".npz")) as z:
        src=dict(z)
    with np.load(HERE.parent/"measurements"/split/(key+".npz")) as z:
        root={k:z[k] for k in ("sensor","command","texture","psnr","initial")}
    shape=(3,3,REPEATS)
    metrics={f"{m}{n}":np.empty(shape) for m in ("epe","held","valid","n") for n in (3,12)}
    seed=group["keep"][1]["scene_seed"]
    for i,branch in enumerate(BRANCHES):
        with np.load(HERE/"optics"/split/key/(branch+".npz")) as z:
            later=dict(z)
        for v in range(REPEATS):
            _,prior=observe(src["prior_raw"],[854191,seed,v,0])
            initial=cv2.goodFeaturesToTrack(prior,maxCorners=160,qualityLevel=.01,minDistance=7,blockSize=7)
            assert len(initial)==root["initial"][v]
            uv=initial[:,0]
            ix=uv.astype(int)
            z=src["prior_depth"][ix[:,1],ix[:,0]]
            rays=np.column_stack([np.ones(len(uv)),(191.5-uv[:,0])/276.,(107.5-uv[:,1])/276.])
            world=src["prior_xyz"]+(rays*z[:,None])@src["prior_rot"].T
            candidates=[geometry(world,src["xyz"][i,j],src["rot"][i,j],src["depth"][i,j]) for j in range(3)]
            rest=[geometry(world,p,r,depth) for p,r,depth in zip(later["xyz"],later["rot"],later["depth"])]
            common=np.logical_and.reduce([v[1] for v in candidates])
            masks={3:common & rest[0][1],12:common & np.logical_and.reduce([v[1] for v in rest])}
            after=[observe(a,[854191,seed,v,2,i,j])[1] for j,a in enumerate(later["raw"])]
            for j in range(3):
                _,now=observe(src["raw"][i,j],[854191,seed,v,1,i,j])
                known=[uv,candidates[j][0]]+[a[0] for a in rest]
                results=score_chain([prior,now]+after,known,initial)
                for n,mask in masks.items():
                    assert mask.any()
                    error,held,valid=results[n-1]
                    for m,value in (("epe",error[mask].mean()),("held",100*held[mask].mean()),
                                    ("valid",100*valid[mask].mean()),("n",mask.sum())):
                        metrics[f"{m}{n}"][i,j,v]=value
    for n in (3,12):
        npoints=metrics["n"+str(n)]
        assert np.all(npoints==npoints[:,:1,:])
    save_npz(out,dict(**root,**metrics))
    print("tracked",split,key,flush=True)


if __name__=="__main__":
    split=sys.argv[1]
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        list(pool.map(run,[(split,k,g) for k,g in families(split).items()]))
