"""Two causal CPU command-only predictors. Ground truth is not imported by this module."""
import importlib.util
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
sys.path.insert(0,str(RUNS/'four-stage-sensor-streams-v1'))
from streams import CORPUS,TOL,predict_received_batch


def command_source(route):
    """Open only the issued command, received clock and commanded value fields."""
    with np.load(CORPUS/f'{route:02d}.npz') as z:
        return {k:(z[stamp+'_issued_s'],z[stamp+'_available_s'],z[value].reshape(-1,dim))
                for k,stamp,value,dim in [('body','body_command','body_command_m_s_rad_s',3),
                        ('target','joint_target','joint_target_issued_rad',12)]}


def history(src,key,cut,c,dim):
    t,h,v=src[key]
    if not len(t):
        return np.zeros((len(c),16,dim)),np.full(len(c),.2),np.zeros(len(c)),np.zeros(len(c))
    last=np.searchsorted(h,cut+TOL,side='right')-1
    ix=np.maximum(last[:,None]-np.arange(16)[None,:],0)
    x=v[ix].astype('f8');x[last<0]=0
    dt=np.where(last>=0,c-t[ix[:,0]],.2).clip(-.05,.2)
    return x,dt,(last>=0).astype('f8'),np.clip(last+1,0,16)/16


def features(source,cut,center,kind):
    q,dt,have,depth=history(source,'target',cut,center,12)
    body,b_dt,bhave,bdepth=history(source,'body',cut,center,3)
    dq=q[:,0]-q[:,1];coarse=q[:,1]-q[:,4]
    base=[body[:,(0,1,4,8,15)].reshape(len(cut),-1),dt,b_dt,have,bhave,depth,bdepth]
    if kind=='mlp':
        return np.column_stack([*base,q.reshape(len(cut),-1),dq,coarse])
    # Fixed trigonometric projections of observed joint targets over the preceding 320 ms.
    freq=np.asarray([2.,4.,8.])
    theta=2*np.pi*np.arange(16)[:,None]*.02*freq[None,:]
    modes=np.concatenate([np.sin(theta),np.cos(theta)],axis=1)
    harmonic=np.einsum('ntj,tf->nfj',q-q.mean(axis=1,keepdims=True),modes)/16
    short=q[:,(0,1,2,3,4,6,8,12,15)].reshape(len(cut),-1)
    horizon=dt[:,None]/.04
    return np.column_stack([*base,short,dq,coarse,dq*dq,dq*coarse,dq*q[:,0],harmonic.reshape(len(cut),-1),
                            dq*horizon,coarse*horizon,short*horizon,body[:,0]*horizon])


def silu(x):
    return x/(1+np.exp(np.clip(-x,-70,70)))


class CommandModel:
    def __init__(self,name):
        self.name=name
        if name!='old':
            path=HERE/(name+'.npz')
            with np.load(path) as z:self.w={k:z[k] for k in z}
    def batch(self,source,cut,center):
        if self.name=='old':return predict_received_batch('A',cut,center,source)
        ridge=self.name=='ridge'
        x=features(source,cut,center,'ridge' if ridge else 'mlp')
        w=self.w
        z=(x-w['x_mean'])/w['x_std']
        if ridge:return z@w['beta']+w['y_mean']
        z=z.astype('f4')
        z=silu(z@w['w0']+w['b0'])
        z=silu(z@w['w1']+w['b1'])
        return (z@w['w2']+w['b2'])*w['y_std']+w['y_mean']


def reference(route,epochs):
    # Kept out of the estimator. Labels use the same local camera frame as the original scorer.
    from scipy.spatial.transform import Rotation
    with np.load(CORPUS/f'{int(route):02d}.npz') as z:
        t=z['time_s'];p=z['camera_position_m'].astype('f8')
        r=Rotation.from_quat(z['camera_orientation_wxyz'][:,[1,2,3,0]])
    dt=np.diff(t);mid=(t[1:]+t[:-1])*.5
    dr=(r[:-1].inv()*r[1:]).as_rotvec()
    rot=r[:-1]*Rotation.from_rotvec(dr*.5)
    y=np.column_stack([rot.inv().apply(np.diff(p,axis=0))/dt[:,None],dr/dt[:,None]])
    return np.column_stack([np.interp(epochs,mid,v) for v in y.T])


OFFSETS={'pre':-1/30,'post8':.008,'post20':.014}
