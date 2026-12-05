import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from modules import geo

def orb_stereo(left,right,r):
    a,d=geo.ORB.detectAndCompute(left,None);b,e=geo.ORB.detectAndCompute(right,None)
    if d is None or e is None:return np.empty((0,3)),np.empty((0,2),'f4')
    mm=[v for v in geo.MATCH.match(d,e) if v.distance<=60]
    u=np.asarray([a[m.queryIdx].pt for m in mm],'f4').reshape(-1,2)
    v=np.asarray([b[m.trainIdx].pt for m in mm],'f4').reshape(-1,2)
    dp=(u[:,0]-v[:,0])*r['sign'];use=(dp>=1.5)&(dp<=160)&(abs(u[:,1]-v[:,1])<=2)
    return geo.triangulate(u[use],v[use],r['P']) if use.any() else (np.empty((0,3)),u[:0])

def follow(images,p):
    ids=np.arange(len(p));v=p.copy()
    for a,b in zip(images,images[1:]):
        if not len(v):break
        q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,v[:,None],None,**geo.LK)
        back,chk,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**geo.LK)
        keep=ok[:,0].astype(bool)&chk[:,0].astype(bool)&(np.linalg.norm(back[:,0]-v,axis=1)<=1)
        keep&=np.all((q[:,0]>=3)&(q[:,0]<np.array([384,216])-3),axis=1)
        ids=ids[keep];v=q[keep,0]
    return ids,v

def compact(z,ref):
    est=Rotation.identity() if not z['ok'] else Rotation.from_rotvec(z['orientation'])
    return dict(ok=z['ok'],n=z['tracks'],inliers=z['inliers'],orientation=z['orientation'],
                errors={k:float(np.rad2deg((v.inv()*est).magnitude())) for k,v in ref.items()})

def estimate(images,right,r,raw_init,ref):
    X,p=geo.landmarks(images[0],right,r);ids,q=follow(images,p)
    first=geo.pnp(X[ids],q,r['K'][0],r['size']);backup=None
    if not first['ok']:
        bx,bp=orb_stereo(images[0],right,r);bi,bq=follow(images,bp)
        backup=geo.pnp(bx[bi],bq,r['K'][0],r['size'])
    sx,su=raw_init
    same,sq=follow(images,su)
    same_sol=geo.pnp(sx[same],sq,r['K'][0],r['size'])
    return dict(first=compact(first,ref),strong=compact(backup or first,ref),same_init=compact(same_sol,ref),
                initial=len(p),used_backup=backup is not None),same,sq
