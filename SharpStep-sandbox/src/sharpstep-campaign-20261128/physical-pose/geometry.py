"""Stereo landmark initialization, geometric track gates and angular reference."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ORB=cv2.ORB_create(nfeatures=1400)
MATCH=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)
LK=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))


def triangulate(uv,other,p):
    h=cv2.triangulatePoints(p[0],p[1],uv.T.astype("f8"),other.T.astype("f8")).T
    xyz=h[:,:3]/h[:,3:]
    valid=np.isfinite(xyz).all(1) & (xyz[:,2]>.5) & (xyz[:,2]<80)
    xyzh=np.column_stack([xyz,np.ones(len(xyz))])
    for projection,seen in zip(p,(uv,other)):
        est=xyzh@projection.T
        valid&=(est[:,2]>0) & (np.linalg.norm(est[:,:2]/est[:,2:]-seen,axis=1)<=1.5)
    return xyz[valid],uv[valid]


def landmarks(left,right,rig):
    al,dl=ORB.detectAndCompute(left,None); ar,dr=ORB.detectAndCompute(right,None)
    if dl is None or dr is None:
        return np.empty((0,3)),np.empty((0,2),"f4")
    matches=[m for m in MATCH.match(dl,dr) if m.distance<=60]
    x=np.array([al[m.queryIdx].pt for m in matches],"f4").reshape(-1,2)
    y=np.array([ar[m.trainIdx].pt for m in matches],"f4").reshape(-1,2)
    disp=(x[:,0]-y[:,0])*rig["sign"]
    valid=(disp>=1.5)&(disp<=160)&(np.abs(x[:,1]-y[:,1])<=2.)
    x,y=x[valid],y[valid]
    if not len(x):
        return np.empty((0,3)),x
    refined,ok,_=cv2.calcOpticalFlowPyrLK(left,right,x[:,None],y[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**LK)
    refined=refined[:,0]
    disp=(x[:,0]-refined[:,0])*rig["sign"]
    use=ok[:,0].astype(bool)&(np.linalg.norm(refined-y,axis=1)<=3)&(np.abs(x[:,1]-refined[:,1])<=1.5)
    use&=(disp>=1.5)&(disp<=160)
    if not use.any():
        return np.empty((0,3)),x[:0]
    return triangulate(x[use],refined[use],rig["P"])


def pnp(xyz,uv,k,size):
    n=len(xyz)
    out=dict(ok=False,reason="few_tracks",tracks=n,inliers=0,occupancy=0,median_reproj=None,orientation=None)
    if n<12:
        return out
    cv2.setRNGSeed(7123)
    ok,r,v,idx=cv2.solvePnPRansac(xyz,uv.astype("f8"),k,None,iterationsCount=150,
                                  reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or idx is None:
        out["reason"]="ransac";return out
    ii=idx.ravel()
    out["inliers"]=len(ii)
    if len(ii)<10 or len(ii)<.4*n:
        out["reason"]="few_inliers";return out
    cells=np.floor(3*uv[ii]/size).astype(int).clip(0,2)
    out["occupancy"]=len(np.unique(cells,axis=0))
    if out["occupancy"]<3:
        out["reason"]="coverage";return out
    r,v=cv2.solvePnPRefineLM(xyz[ii],uv[ii].astype("f8"),k,None,r,v)
    rotation=Rotation.from_rotvec(r.ravel())
    placed=rotation.apply(xyz[ii])+v.ravel()
    reproj,_=cv2.projectPoints(xyz[ii],r,v,k,None)
    out["median_reproj"]=float(np.median(np.linalg.norm(reproj[:,0]-uv[ii],axis=1)))
    if np.mean(placed[:,2]>0)<=.90 or out["median_reproj"]>1.5:
        out["reason"]="refinement";return out
    out.update(ok=True,reason="valid",orientation=rotation.inv().as_rotvec().tolist())
    return out


def solve_window(left,right,rig):
    xyz,uv=landmarks(left[0],right,rig)
    initial=len(xyz);progress=[]
    for x,y in zip(left,left[1:]):
        if len(uv):
            current,ok,_=cv2.calcOpticalFlowPyrLK(x,y,uv[:,None],None,**LK)
            back,bok,_=cv2.calcOpticalFlowPyrLK(y,x,current,None,**LK)
            mask=ok[:,0].astype(bool)&bok[:,0].astype(bool)&(np.linalg.norm(uv-back[:,0],axis=1)<=1)
            v=current[:,0]
            mask&=np.all((v>=3)&(v<np.asarray(rig["size"])-3),axis=1)
            xyz,uv=xyz[mask],v[mask]
        progress.append(len(uv))
    return dict(initial=initial,track_counts=progress,**pnp(xyz,uv,rig["K"][0],rig["size"]))


def integral(data,start,end,axes):
    t=data["imu_t"]
    ix0=np.searchsorted(t,start,"right")
    ix1=np.searchsorted(t,end,"left")
    assert ix0>0 and ix1<len(t)
    grid=np.r_[start,t[ix0:ix1],end]
    assert np.all(np.diff(grid)>0) and np.max(np.diff(grid))<.0051
    omega=np.column_stack([np.interp(grid,t,col) for col in data["gyro"].T])@axes.T
    # Right increments express rates in the instantaneous camera frame.
    inc=Rotation.from_rotvec(.5*(omega[:-1]+omega[1:])*np.diff(grid)[:,None]).as_matrix()
    R=np.eye(3)
    for dr in inc:
        R=R@dr
    return Rotation.from_matrix(R)


def references(data,times,axes):
    t0,t1=times[0],times[-1]
    result={}
    for delay in (-.020,-.010,-.005,0,.005,.010,.020,1.):
        label="nominal" if delay==0 else ("wrong_time" if delay==1 else f"lag{delay*1000:+.0f}")
        R=integral(data,t0+delay,t1+delay,axes)
        result[label]=R.as_rotvec().tolist()
    nominal=Rotation.from_rotvec(result["nominal"])
    result["inverse"]=nominal.inv().as_rotvec().tolist()
    for j,a in enumerate("xyz"):
        for deg in (-2,2):
            adj=Rotation.from_rotvec(np.eye(3)[j]*np.deg2rad(deg))
            result[f"axis{a}{deg:+}"]=(adj*nominal*adj.inv()).as_rotvec().tolist()
    return result
