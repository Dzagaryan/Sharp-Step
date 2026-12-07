"""Common time axis and calibrated camera transforms. Time in milliseconds."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parent
W,H,F=192,108,138.
CENTRE=np.array([(W-1)/2,(H-1)/2])
TAU=np.linspace(-.5,.5,9)
LEADS=(1000,20,8,4,1,-1)
def times(r):
    return np.arange(50,6950,50)+r['phase']
def subset(r,cent):
    return ((cent//50)%8==0)|(abs(cent-r['onset'])<=80)|(abs(cent-2250)<=25)
def pose(data,t):
    t=np.asarray(t,dtype=float)
    a=np.floor(t).astype(int).clip(1,len(data));b=np.minimum(a+1,len(data))
    u=np.clip(t-a,0,1)[...,None]
    p=(1-u)*data[a-1,:3]+u*data[b-1,:3]
    q0=data[a-1,3:7];q1=data[b-1,3:7]
    q1=np.where((q0*q1).sum(-1,keepdims=True)<0,-q1,q1)
    # Normalized shortest-arc linear interpolation across at most one 1-ms step.
    q=(1-u)*q0+u*q1
    R=Rotation.from_quat(q.reshape(-1,4)[:,[1,2,3,0]]).as_matrix().reshape(t.shape+(3,3))
    return p,R
def relpose(data,c,offset):
    n=len(c); p,r=pose(data,c[:,None]+offset); p0,r0=pose(data,c)
    tr=np.einsum('nji,nkj->nki',r0,p-p0[:,None])
    angles=Rotation.from_matrix((np.swapaxes(r0,1,2)[:,None]@r).reshape(-1,3,3)).as_rotvec().reshape(n,-1,3)
    return np.concatenate((tr,angles),axis=-1).astype('f4')
def group_masks(data,c,exp,r):
    ends=relpose(data,c,exp*np.array([-.5,.5]))
    d=1000*np.linalg.norm(np.diff(ends[:,:,:3],axis=1)[:,0],axis=1)/exp
    rotations=Rotation.from_rotvec(ends[:,0,3:]).inv()*Rotation.from_rotvec(ends[:,1,3:])
    w=1000*rotations.magnitude()/exp
    ts=c[:,None]+np.arange(-int(exp//2),int(exp//2)+1)
    contact=data[ts-1,37:41]
    old=data[ts-2,37:41]
    change=((contact>=12)!=(old>=12)).any((1,2))
    peak=np.maximum.reduce([data[ts+j-1,37:41] for j in range(11)])
    impact=((contact>=12)&(old<12)&(peak>45)).any((1,2))
    fork=(c>=r['onset']-60)&(c<=r['onset']+180)
    return np.column_stack((np.ones(len(c),bool),(w<=.5)&(d<=.22),w>=1.30,(d>=.3)&(w<.8),(w>=.8)&(d>=.3),(c>=2150)&(c<=2450),fork&(r['branch']=='stop'),fork&(r['branch']=='reverse'),change,impact,fork&(r['branch']=='push'),(c>=r['onset']-60)&(c<=r['onset']+120)))
GROUPS=('all','quiet','rotation','translation','combined','onset','stop','reverse','stance','strike','push','fork')
