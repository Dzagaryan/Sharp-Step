from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

HERE=Path(__file__).resolve().parent
SRC=HERE.parent/"causal-frame-fusion/independent"
sys.path.insert(0,str(HERE.parent/"temporal-network"))
from inputs import previous
K=np.array([[276.,0.,191.5],[0.,276.,107.5],[0.,0.,1.]])
B=np.array([[0,-1.,0],[0,0,-1.],[1.,0,0]])
KT=np.array([[428.,0.,511.5],[0,428.,287.5],[0,0,1.]])
# Coordinates in the oversampled image map to native columns/rows -0.25,+0.25,...
SUP=np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1.]])

def photograph(info,azimuth):
    img=cv2.imread(info["path"],cv2.IMREAD_UNCHANGED)[:,:,:3][:,:,::-1].copy()
    if info["kind"].startswith("hdr"):
        y,x=np.indices((576,1024),dtype="f4")
        rx=(x-511.5)/428.;ry=(y-287.5)/428.
        mx=((np.arctan(rx)+azimuth)/(2*np.pi)+.5)*img.shape[1]-.5
        my=(np.arctan2(ry,np.sqrt(1+rx*rx))/np.pi+.5)*img.shape[0]-.5
        tex=cv2.remap(img,mx.astype("f4"),my.astype("f4"),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    else:
        x=img.astype("f4")/np.iinfo(img.dtype).max
        x=np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
        h,w=x.shape[:2]
        hh,ww=int(min(h,w*9/16)),int(min(w,h*16/9))
        u,v=(w-ww)//2,(h-hh)//2
        tex=cv2.resize(x[v:v+hh,u:u+ww],(1024,576),interpolation=cv2.INTER_AREA if ww>1024 else cv2.INTER_CUBIC)
    median=float(np.median(tex[150:426,280:744].mean(axis=2)))
    return np.ascontiguousarray(np.maximum(tex,0)*(.25/max(median,1e-5)),dtype="f4")

def one(job):
    spec,info=job
    out=HERE/"images"/(spec["key"]+".npz")
    if out.exists():
        return spec["key"]
    out.parent.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    with np.load(SRC/"motion"/(spec["motion"]+".npz")) as z:
        clock=z["time_s"];pos=z["camera_position_m"].reshape(-1,3)
        rot=Slerp(clock,Rotation.from_quat(z["camera_orientation_wxyz"].reshape(-1,4)[:,[1,2,3,0]]))
        centers=z["reference_s"][spec["start"]:spec["start"]+12].copy()
    if len(centers)!=12:
        raise ValueError("Incomplete upstream native window")
    tex=photograph(info,spec["azimuth"])
    p0=np.array([np.interp(centers[0],clock,c) for c in pos.T])
    r0=B@rot(centers[0]).as_matrix().T
    def matrices(ts):
        o=(np.stack([np.interp(ts,clock,c) for c in pos.T],1)-p0)@r0.T
        r=r0@rot(ts).as_matrix()@B.T
        return KT@((spec["depth"]-o[:,2,None,None])*r+o[:,:,None]*r[:,2:3,:])@np.linalg.inv(K)
    def render(m):
        hi=cv2.warpPerspective(tex,m@SUP,(768,432),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        return cv2.resize(hi,(384,216),interpolation=cv2.INTER_AREA)
    ms_by_l={50:20,200:12,1000:8}
    centers_m=matrices(centers)
    sharp_float=np.stack([render(m) for m in centers_m])
    sharp=np.rint(sharp_float.clip(0,1)*255).astype("u1")
    g=cv2.cvtColor(sharp[0],cv2.COLOR_RGB2GRAY)
    features=cv2.goodFeaturesToTrack(g,160,.008,7)
    q=np.empty((0,2)) if features is None else features[:,0]
    homog=np.c_[q,np.ones(len(q))]@centers_m[0].T
    traj=np.stack([homog@np.linalg.inv(m).T for m in centers_m])
    uv=traj[:,:,:2]/traj[:,:,2:]
    valid=((uv>=[6,6]) & (uv<=[377,209])).all((0,2))
    uv=np.asarray(uv[:,valid],dtype="f4")
    corners=np.array([[0,0,1],[383,0,1],[0,215,1],[383,215,1]],"f8")
    xy=corners@centers_m.transpose(0,2,1);xy=xy[:,:,:2]/xy[:,:,2:]
    outside=((xy<0)|(xy>[1023,575])).any(2)
    records=dict(sharp=sharp,centers=centers,truth=uv,source_corners=xy,center_corners_outside=outside.sum(),
        clipped_fraction=(sharp_float>=1).mean(),n_all=uv.shape[1])
    for light,ms in ms_by_l.items():
        images=[];checks=[]
        for j,center in enumerate(centers):
            def exposure(nodes):
                ts=center+((np.arange(nodes)+.5)/nodes-.5)*ms/1000
                total=np.zeros((216,384,3),"f8")
                for m in matrices(ts):
                    total+=render(m)
                return total/nodes
            clean=exposure(16)
            if j==5:
                ref=exposure(48)
                checks.append(float(np.sqrt(np.square(clean.clip(0,1)-ref.clip(0,1)).mean())*255))
            photons=light*ms/8
            rng=np.random.default_rng([spec["seed"],light,ms,j])
            # Bright scene values may exceed sensor white, so clipping takes place after noise.
            noisy=rng.poisson(photons*clean)+rng.normal(0,3,clean.shape)
            images.append(np.rint(255*np.clip(noisy/photons,0,1)).astype("u1"))
        records[f"raw_{light}_{ms}"]=np.stack(images);records[f"quadrature_{light}"]=np.array(checks)
    tmp=out.with_suffix(".tmp.npz")
    np.savez(tmp,**records);tmp.replace(out)
    return spec["key"]

if __name__=="__main__":
    design=json.loads((HERE/"design.json").read_text())
    src={s["name"]:s for s in design["sources"]}
    with ProcessPoolExecutor(4) as pool:
        for key in pool.map(one,[(s,src[s["source"]]) for s in design["assignments"]]):
            print("recorded",key,flush=True)
