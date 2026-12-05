"""Fit local camera motion on simulation TRAIN 01..40 only."""
import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from streams import HERE,CORPUS,StreamPredictor,Profile,command_features,sensor_features,wait_until,apply_fit

def reference(route,epoch):
    with np.load(CORPUS/f'{int(route):02d}.npz') as z:
        t=z['time_s']
        p=z['camera_position_m'].astype('f8')
        r=Rotation.from_quat(z['camera_orientation_wxyz'][:,[1,2,3,0]])
    dt=np.diff(t);mid=(t[1:]+t[:-1])*.5
    dr=(r[:-1].inv()*r[1:]).as_rotvec()
    rot=r[:-1]*Rotation.from_rotvec(dr*.5)
    y=np.column_stack([rot.inv().apply(np.diff(p,axis=0))/dt[:,None],dr/dt[:,None]])
    return np.column_stack([np.interp(epoch,mid,v) for v in y.T])

def fit(x,y,name):
    center=x.mean(0);scale=np.maximum(x.std(0),1.e-5)
    z=(x-center)/scale; mean=y.mean(0)
    # Scale-invariant ridge fixed before evaluating holdouts.
    alpha=.003*len(x)
    beta=np.linalg.solve(z.T@z+alpha*np.eye(z.shape[1]),z.T@(y-mean))
    return {name+'_center':center,name+'_beta':beta/scale[:,None],name+'_mean':mean}

def train(dest):
    X=[];M=[];Y=[]
    config=(Profile(),Profile(10,50,200,20,1),Profile(50,200,10,5,0),
            Profile(200,20,50,20,1),Profile(10,20,10,20,0),Profile(50,50,50,5,1))
    for rid in range(1,41):
        p=StreamPredictor(rid)
        centers=(np.arange(150)+.5)/30
        truth=reference(rid,centers)
        for i,conf in enumerate(config):
            src=p.source(conf)
            for d in (-.020,.012):
                cutoff=centers+d
                for ready in ([cutoff] if d<0 else [cutoff,wait_until(src,cutoff)[0]]):
                    X.append(command_features(src,ready,centers));M.append(sensor_features(src,ready,centers));Y.append(truth)
    x=np.concatenate(X);m=np.concatenate(M);y=np.concatenate(Y)
    weights=fit(x,y,'command');weights.update(fit(m,y-apply_fit(x,weights,'command'),'sensor'))
    np.savez(dest,**weights)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--output',type=Path,default=HERE/'weights.npz')
    train(a.parse_args().output)
