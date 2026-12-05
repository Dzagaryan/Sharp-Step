import cv2,numpy as np
from scipy.spatial.transform import Rotation
from register import HERE
from modules import geo
from physical_network_pnp import orb_stereo,follow
from anymal_pose import observed,vis

ORB20=geo.ORB
ORB7=cv2.ORB_create(nfeatures=1800,fastThreshold=7)
def angular(m):
    p=m['pose'] if 'pose' in m else m['orientation']
    return None if p is None else Rotation.from_rotvec(p)

def half_endpoint(a,b,K):
    aa=cv2.resize(a,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA);bb=cv2.resize(b,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    mask=np.zeros(aa.shape,'u1');mask[27:81]=255
    u=cv2.goodFeaturesToTrack(aa,600,.01,3,mask=mask)
    if u is None:return None
    q,o,_=cv2.calcOpticalFlowPyrLK(aa,bb,u,None,**geo.LK)
    r,o2,_=cv2.calcOpticalFlowPyrLK(bb,aa,q,None,**geo.LK)
    keep=o[:,0].astype(bool)&o2[:,0].astype(bool)&(np.linalg.norm(r[:,0]-u[:,0],axis=1)<.75)
    p=2*u[keep,0]+.5;v=2*q[keep,0]+.5
    keep=(v[:,1]>=54)&(v[:,1]<162)&(v[:,0]>=3)&(v[:,0]<381)
    return angular(vis.orientation(p[keep],v[keep],K,None))

def probe(images,start,end,fast=False):
    win=images.win
    L=images.get_left()[start:end+1]
    if win['rig'] is None:
        p=observed(L[0]);idx,u=follow(L,p)
        ok=(u[:,1]>=54)&(u[:,1]<162)
        sol=angular(vis.orientation(p[idx[ok]],u[ok],win['K'][0],None))
        if sol is not None:return sol,'mono'
        return half_endpoint(L[0],L[-1],win['K'][0]),'mono-half'
    R=images.get_right(start);rig=win['rig']
    geo.ORB=ORB7 if fast else ORB20
    try:
        for k,select in [('stereo',geo.landmarks),('orb',orb_stereo)]:
            X,p=select(L[0],R,rig);idx,q=follow(L,p)
            sol=angular(geo.pnp(X[idx],q,win['K'][0],rig['size']))
            if sol is not None:return sol,k
        return None,'fail'
    finally:
        geo.ORB=ORB20

def chain(images):
    rotations=[];labels=[];c=images.win['cuts']
    for a,b in zip(c,c[1:]):
        so,label=probe(images,int(a),int(b),True);labels.append(label)
        if so is None:return None,labels
        rotations.append(so)
    return rotations[0]*rotations[1]*rotations[2],labels
