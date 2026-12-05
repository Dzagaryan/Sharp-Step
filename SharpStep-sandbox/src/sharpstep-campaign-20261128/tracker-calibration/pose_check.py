"""Estimate terminal camera pose from tracked initial RGB-D landmarks without end-pose or visibility inputs."""
from pathlib import Path
import json
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from geometry import K,FLU_TO_CV
from methods import LK

HERE=Path(__file__).resolve().parent
TRACK=HERE.parent/'track-confirm'
RGB=HERE.parent/'rgb-confirm'
DST=HERE/'pose-diagnostic'
cv2.setNumThreads(1)


def detect(im):
    mask=np.zeros_like(im)
    mask[9:-9,9:-9]=255
    found=cv2.goodFeaturesToTrack(im,maxCorners=96,qualityLevel=.02,minDistance=6,mask=mask)
    return found[:,0] if found is not None else np.empty((0,2),'f4')


def xyz0(uv,depth):
    u,v=np.rint(uv).astype(int).T
    rays=np.column_stack(((uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(u))))
    return rays*depth[v,u,None]


def follow(ims,uv):
    q=uv[:,None].copy()
    valid=np.ones(len(uv),bool)
    for a,b in zip(ims,ims[1:]):
        if not valid.any():break
        xy,f,_=cv2.calcOpticalFlowPyrLK(a,b,q,None,**LK)
        back,bw,_=cv2.calcOpticalFlowPyrLK(b,a,xy,None,**LK)
        valid &= f[:,0].astype(bool)&bw[:,0].astype(bool)&(np.linalg.norm(back[:,0]-q[:,0],axis=1)<=2)&np.isfinite(xy).all((1,2))
        q=xy
    return q[:,0],valid


def pnp(xyz,xy,seed=121128):
    if len(xy)<6:return None
    cv2.setRNGSeed(seed)
    ok,r,t,ids=cv2.solvePnPRansac(xyz,xy.astype('f8'),K,None,iterationsCount=100,reprojectionError=3.,
                                   confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or ids is None or len(ids)<6:return None
    idx=ids[:,0]
    r,t=cv2.solvePnPRefineLM(xyz[idx],xy[idx].astype('f8'),K,None,r,t)
    return cv2.Rodrigues(r)[0],t[:,0],len(idx)


def compare(solution,R,t):
    if solution is None:return dict(success=False)
    M,b,n=solution
    center=-M.T@b
    refcenter=-R.T@t
    return dict(success=True,inliers=n,center_cm=(center*100).tolist(),rotation_matrix=M.tolist(),
                position_error_cm=float(np.linalg.norm(center-refcenter)*100),
                rotation_error_deg=float(np.rad2deg(Rotation.from_matrix(M@R.T).magnitude())))


def process(c,aperture):
    source=TRACK if aperture=='point' else HERE/'matched-aperture'
    dest=DST/aperture/(c+'.json')
    if dest.exists():return
    with np.load(TRACK/'observations'/(c+'.npz')) as z:
        ids,depth,pos,rot=(z[k] for k in ('frame_ids','depth','xyz','world_R_camera'))
    with np.load(source/'observations'/(c+'.npz')) as z:
        bank={k:z[k] for k in ('sharp','raw','noisy')}
    with np.load(source/'outputs'/(c+'.npz')) as z:
        output_ids=z['frame_ids']
        processed={k:z[k] for k in ('clean_c','clean_s4','photon','noisy_c')}
    rows=[]
    for start in (24,69,114):
        ix=np.arange(np.flatnonzero(ids==start)[0],np.flatnonzero(ids==start)[0]+12)
        jx=np.arange(np.flatnonzero(output_ids==start)[0],np.flatnonzero(output_ids==start)[0]+12)
        hw=rot[ix[-1]].T
        R=FLU_TO_CV@hw@rot[ix[0]]@FLU_TO_CV.T
        t=FLU_TO_CV@hw@(pos[ix[0]]-pos[ix[-1]])
        images={k:[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in a[ix]] for k,a in bank.items()}
        images.update({k:[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in a[jx]] for k,a in processed.items()})
        ref=detect(images['sharp'][0])
        xyz=xyz0(ref,depth[ix[0]])
        uv=cv2.projectPoints(xyz,cv2.Rodrigues(R)[0],t,K,None)[0][:,0]
        sanity=compare(pnp(xyz,uv),R,t)
        assert sanity['success'] and sanity['position_error_cm']<.001 and sanity['rotation_error_deg']<.001
        cases={}
        for arm,ims in images.items():
            by={}
            for base,points in [('native',detect(ims[0])),('common',ref)]:
                xy,valid=follow(ims,points)
                x=xyz0(points,depth[ix[0]])
                out=compare(pnp(x[valid],xy[valid]),R,t)
                out.update(detected=len(points),live=int(valid.sum()))
                by[base]=out
            cases[arm]=by
        rows.append(dict(start=start,methods=cases,oracle=sanity,true_displacement_cm=float(np.linalg.norm(t)*100),
                         true_rotation_deg=float(np.rad2deg(Rotation.from_matrix(R).magnitude()))))
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    print('pose',c,aperture,flush=True)


if __name__=='__main__':
    for spec in json.loads((RGB/'design.json').read_text())['clips']:
        if len(sys.argv)<=2 or spec['clip_id'] in sys.argv[2:]:
            process(spec['clip_id'],sys.argv[1])
