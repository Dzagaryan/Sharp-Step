"""Stereo identity and geometric checks on donors spatially separate from tested landmarks."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ORB=cv2.ORB_create(nfeatures=1600,nlevels=7,fastThreshold=12)
BF=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)
LK=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,25,.01))


def features(image):
    kp,d=ORB.detectAndCompute(image,None)
    uv=np.array([k.pt for k in kp],"f4").reshape(-1,2)
    if len(uv):
        corners=uv.reshape(-1,1,2).copy(order="C")
        sub=cv2.cornerSubPix(image,corners,(3,3),(-1,-1),(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,20,.01))[:,0]
        ok=np.linalg.norm(uv-sub,axis=1)<=1.5
        uv[ok]=sub[ok]
    return uv,d


def matches(a,b):
    return [(m.queryIdx,m.trainIdx,m.distance) for m in BF.match(a,b) if m.distance<=52] if a is not None and b is not None else []


def project(k,xyz):
    y=xyz@k.T
    return y[:,:2]/np.maximum(y[:,2:],.01)


def stereo(images,rig):
    x,dx=features(images[0]);y,dy=features(images[1])
    m=matches(dx,dy)
    if not m:
        return dict(x=x,y=y,dx=dx,dy=dy,lookup={},xyz={},quality={})
    a,b,q=np.array(m).T
    a,b=a.astype(int),b.astype(int)
    xx,yy=x[a],y[b]
    disp=rig["sign"]*(xx[:,0]-yy[:,0])
    keep=(disp>=2)&(disp<=128)&(abs(xx[:,1]-yy[:,1])<=1.5)
    a,b,q,xx,yy=[v[keep] for v in (a,b,q,xx,yy)]
    if len(a):
        h=cv2.triangulatePoints(*rig["P"],xx.T.astype("f8"),yy.T.astype("f8")).T
        with np.errstate(divide="ignore",invalid="ignore"):
            xyz=h[:,:3]/h[:,3:]
        good=np.isfinite(xyz).all(1)&(xyz[:,2]>=.5)&(xyz[:,2]<=60)
        X=np.c_[xyz,np.ones(len(xyz))]
        for p,obs in zip(rig["P"],(xx,yy)):
            z=X@p.T
            good&=(z[:,2]>0)&(np.linalg.norm(z[:,:2]/np.maximum(z[:,2:],.01)-obs,axis=1)<=1.)
        a,b,q,xyz=[v[good] for v in (a,b,q,xyz)]
    else:
        xyz=np.empty((0,3))
    return dict(x=x,y=y,dx=dx,dy=dy,lookup=dict(zip(a,b)),xyz=dict(zip(a,xyz)),quality=dict(zip(a,q)))


def group(uv):
    g=np.floor(uv/60).astype(int)
    return (int(g[0]),int(g[1]))


def choose(now):
    probes=[];donors=[];cells={}
    for i in sorted(now["xyz"],key=lambda i:(now["quality"][i],i)):
        c=group(now["x"][i])
        if sum(c)%2:
            donors.append(i)
        elif cells.get(c,0)<3:
            # Avoid representing the same pixel more than once through ORB scale levels.
            if any(np.linalg.norm(now["x"][i]-now["x"][j])<4 for j in probes):
                continue
            probes.append(i);cells[c]=1+cells.get(c,0)
    return np.array(probes,dtype=int),np.array(donors,dtype=int)


def cycle(a,b):
    left={i:j for i,j,_ in matches(a["dx"],b["dx"])}
    right={i:j for i,j,_ in matches(a["dy"],b["dy"])}
    return {i:left[i] for i,ri in a["lookup"].items()
            if i in left and left[i] in b["lookup"] and ri in right and right[ri]==b["lookup"][left[i]]}


def rigid(a,b,links,donors,k):
    ids=[i for i in donors if i in links]
    if len(ids)<10:
        return None
    X=np.array([a["xyz"][i] for i in ids],"f8")
    uv=np.array([b["x"][links[i]] for i in ids],"f8")
    cv2.setRNGSeed(21619)
    ok,rv,tv,idx=cv2.solvePnPRansac(X,uv,k,None,iterationsCount=160,reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or idx is None or len(idx)<10 or len(idx)<.4*len(ids):
        return None
    sel=idx[:,0]
    if len(set(group(point) for point in uv[sel]))<3:
        return None
    rv,tv=cv2.solvePnPRefineLM(X[sel],uv[sel],k,None,rv,tv)
    r=Rotation.from_rotvec(rv.ravel());t=tv.ravel()
    moved=r.apply(X[sel])+t
    err=np.linalg.norm(project(k,moved)-uv[sel],axis=1)
    if np.median(err)>1 or np.mean(moved[:,2]>0)<.90:
        return None
    return r,t


def backward(img_now,img_before,uv):
    if not len(uv):
        return uv.copy(),np.empty(0,bool)
    p=uv.astype("f4")[:,None]
    q,ok,_=cv2.calcOpticalFlowPyrLK(img_now,img_before,p,None,**LK)
    back,check,_=cv2.calcOpticalFlowPyrLK(img_before,img_now,q,None,**LK)
    good=ok[:,0].astype(bool)&check[:,0].astype(bool)&(np.linalg.norm(back[:,0]-uv,axis=1)<=1)
    return q[:,0].astype("f8"),good

