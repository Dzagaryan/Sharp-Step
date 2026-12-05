"""Descriptive reproduction of the previously identified 184-inlier window (not fresh)."""
import os
import cv2
import numpy as np
import torch
from rigstudy import HERE,SOURCE,read,write,neural,K,initialize
from rigstudy import module
make=module('stereo_observation_capture',HERE/'acquire.py').make
from frontend import track,solve,grid,combine
def counted(x,end):
    u,ok=end;points=x[ok];uv=u[ok];check=solve(x,end)
    hist=np.zeros((3,3),int)
    if len(points)>=12:
        cv2.setRNGSeed(7123)
        good,r,t,idx=cv2.solvePnPRansac(points,uv.astype('f8'),K,None,iterationsCount=150,reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        if good and idx is not None:
            cell=np.floor(uv[idx.ravel()]/[128.,72.]).astype(int).clip(0,2)
            np.add.at(hist,(cell[:,1],cell[:,0]),1)
    return dict(accepted=check['ok'],reason=check['reason'],initial=len(x),tracked=int(ok.sum()),inliers_hist_yx=hist.tolist())
def run():
    os.sched_setaffinity(0,{10});torch.set_num_threads(1);cv2.setNumThreads(1)
    SOURCE['opened']=SOURCE['fresh'];s=read(SOURCE['opened']/'design.json')['clips'][22];assert s['clip_id']=='0023'
    make('opened',s,neural.weights(841135,['video','motion']))
    data={}
    with np.load(HERE/'observations/opened/0023/98.npz') as z:
        for im in ('20-motion','20-bm3d_four','20-single'):
            a=z[im];r=z[im+'_right'];base=initialize(a[0],r[0]);seq={}
            for name,seed in [('orb',base),('grid',grid(a[0],r[0],base))]:
                x,u=seed;h,_=track(a,u,'lk');seq[name]=counted(x,h[-1])
            data[im]=seq
    v=data['20-motion']['orb'];assert np.sum(v['inliers_hist_yx'])==184 and np.count_nonzero(v['inliers_hist_yx'])==2
    write(HERE/'opened-0023.json',data)
if __name__=='__main__':run()
