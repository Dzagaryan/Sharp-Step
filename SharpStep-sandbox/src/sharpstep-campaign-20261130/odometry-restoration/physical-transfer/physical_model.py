"""Frozen temporal fusion with calibrated physical rays and units; no clean target, LiDAR or future images."""
from physical_io import P,PROJECT,OPT_TO_FLU,crop_rig
from physical_prior import Sensor
from pathlib import Path
import sys,time
sys.path.insert(0,str(P.parent/'local-residual'))
from analyze_geometry import nn,photo,produce,dis,normalized,GRID,warp,inside,byte
from geometry_estimator import plane_complete
import cv2,numpy as np,torch
def sg(a,b,num,padded=True):
    pad=num if padded else 0
    def border(im):return cv2.copyMakeBorder(im,0,0,pad,0,cv2.BORDER_REPLICATE) if pad else im
    st=cv2.StereoSGBM_create(0,num,5,200,800,1,31,8,35 if pad else 40,2,cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d=st.compute(border(a),border(b))[:,pad:].astype('f4')/16.
    valid=(d>1)&(GRID[...,0]>=d)
    return d,valid
class Camera:
    def __init__(self,k,fb):
        self.k=k;self.fx,self.fy,self.cx,self.cy=k[0,0],k[1,1],k[0,2],k[1,2];self.fb=fb
        self.ray=np.stack(((GRID[...,0]-self.cx)/self.fx,(GRID[...,1]-self.cy)/self.fy,np.ones(GRID.shape[:2],'f4')),axis=2).astype('f4')
        self.scale=fb/27.6;self.d64=min(368,16*int(np.ceil(64*self.scale/16)));self.d96=min(368,16*int(np.ceil(96*self.scale/16)))
    def stereo(self,L,R,advanced=True,clean=False):
        a,b=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (L,R)]
        d,valid=sg(a,b,self.d96 if advanced else self.d64,padded=advanced)
        if not advanced:return np.where(valid,self.fb/np.maximum(d,1.),4.).astype('f4'),valid
        e,ok=sg(cv2.flip(b,1),cv2.flip(a,1),self.d96);e=cv2.flip(e,1);ok=cv2.flip(ok.astype('u1'),1).astype(bool)
        xx=np.rint(GRID[...,0]-d).astype(int).clip(0,383);y=np.arange(216)[:,None]
        # LR check is measured in image pixels; conditional transfer makes no noise-unit assumptions on it.
        mask=valid&ok[y,xx]&(abs(e[y,xx]-d)<1.3)
        if clean:return np.where(mask,self.fb/np.maximum(d,1.),np.nan).astype('f4'),mask
        fill,conf=plane_complete(d/self.scale,mask,a)
        return 27.6/fill,conf,mask
    def transform(self,r,t,depth):
        xyz=cv2.transform(self.ray,r.astype('f4'))+np.asarray(t,dtype='f4')/np.asarray(depth,dtype='f4')[...,None]
        zz=xyz[...,2];z=np.maximum(zz,.0001)
        m=np.stack((self.fx*xyz[...,0]/z+self.cx,self.fy*xyz[...,1]/z+self.cy),axis=-1).astype('f4');m[zz<=0]=-1e4
        return m
    def map(self,pose,j,k,d,rot_only=False):
        p,r=pose
        return self.transform(r[k].T@r[j],np.zeros(3) if rot_only else r[k].T@(p[j]-p[k]),d)
    def refine(self,gray,depth,confidence,pose):
        # Same robust 3-coordinate solve, converted from forward/left/up rays to optical right/down/forward rays.
        p,r=pose;pc=np.zeros_like(p)
        for j in range(1,len(gray)):
            rel=r[j-1].T@r[j];prior=r[j-1].T@(p[j]-p[j-1]);t=prior.copy()
            q=cv2.goodFeaturesToTrack(gray[j],650,.007,4,mask=(confidence[j]>.4).astype('u1')*255,blockSize=5)
            if q is not None and len(q)>=12:
                cfg=dict(winSize=(17,17),maxLevel=2,criteria=(3,24,.01))
                xy,st,_=cv2.calcOpticalFlowPyrLK(gray[j],gray[j-1],q,None,**cfg)
                bk,bs,_=cv2.calcOpticalFlowPyrLK(gray[j-1],gray[j],xy,None,**cfg)
                keep=st[:,0].astype(bool)&bs[:,0].astype(bool)&(np.linalg.norm(bk[:,0]-q[:,0],axis=1)<.45)
                q=q[:,0][keep];xy=xy[:,0][keep];ix=np.rint(q).astype(int);z=depth[j][ix[:,1],ix[:,0]]
                X=(np.stack(((q[:,0]-self.cx)/self.fx,(q[:,1]-self.cy)/self.fy,np.ones(len(q))),1)*z[:,None])@rel.T
                a=(xy[:,0]-self.cx)/self.fx;b=(xy[:,1]-self.cy)/self.fy
                A=np.zeros((len(a),2,3));A[:,0,2]=-a;A[:,1,2]=-b;A[:,0,0]=A[:,1,1]=1.
                B=np.stack((a*X[:,2]-X[:,0],b*X[:,2]-X[:,1]),axis=1)
                gain=np.array([self.fx,self.fy])[None,:]/np.maximum(.25,X[:,2,None]);A*=gain[...,None];B*=gain
                for _ in range(4):
                    res=np.linalg.norm(np.einsum('nij,j->ni',A,t)-B,axis=1)
                    w=np.minimum(1,.50/np.maximum(res,.0001))**2
                    if (w>.3).sum()<12:break
                    av=(A*np.sqrt(w)[:,None,None]).reshape(-1,3);bv=(B*np.sqrt(w)[:,None]).ravel()
                    reg=(.5/.003)**2;t=np.linalg.solve(av.T@av+reg*np.eye(3),av.T@bv+reg*prior)
                delta=t-prior;size=np.linalg.norm(delta)
                if size>.008:t=prior+delta*(.008/size)
            pc[j]=pc[j-1]+r[j-1]@t
        return pc,r
def noisy(x,seed):
    rng=np.random.default_rng(seed);v=rng.poisson(200*x.astype('f4')/255.)+rng.normal(0,3,size=x.shape)
    return np.rint(np.clip(v*(255./200),0,255)).astype('u1')
def histories(cam,p,g,pose,d0,d,conf):
    base={}
    def dense(j,k):return dis(g[j],g[k],None)
    base['network']=np.array(produce(p,200,dense)[0])
    def gyro(j,k):return dis(g[j],g[k],cam.map(pose,j,k,4.,True))
    base['g']=np.array(produce(p,200,gyro)[0])
    def stock(j,k):return dis(g[j],g[k],cam.map(pose,j,k,d0[j]))
    base['s']=np.array(produce(p,200,stock)[0])
    for key,prior in [('select',pose),('select_zero',(np.zeros_like(pose[0]),pose[1]))]:
        fitted=cam.refine(g,d,conf,prior)
        if key=='select':
            def fit_dis(j,k):return dis(g[j],g[k],cam.map(fitted,j,k,d[j]))
            base['zt_dis']=np.array(produce(p,200,fit_dis)[0])
        arr=[p[0]]
        for j in range(1,len(p)):
            total=p[j].astype('f4');weight=np.ones(total.shape[:2],'f4')
            for k in range(j-1,max(-1,j-4),-1):
                m=cam.map(fitted,j,k,d[j]);back=cam.map(fitted,k,j,d[k])
                e=np.linalg.norm(m+warp(back-GRID,m)-GRID,axis=2)
                rec=np.exp(-.5*(e/1.25)**2)*inside(m)
                sample,w=normalized(p[j],p[k],m,rec,200);total+=sample*w[...,None];weight+=w
            direct=byte(total/weight[...,None]);quality=(weight-1.)/min(j,3)
            choose=conf[j]*np.clip((quality-.2)/.48,0,1)
            h=base['g'][j].astype('f4');arr.append(byte(h+(direct.astype('f4')-h)*choose[...,None]))
        base[key]=np.array(arr)
    return base
def reconstruct(L,R,ts,d,rig,cam,prior,bank,seed):
    # L/R are extracted images to which the dose is added; no original photograph enters the working methods thereafter.
    raw=noisy(L,seed);right=noisy(R,seed+987651);p=photo(raw,200,8);pr=photo(right,200,8)
    g=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in p]
    sensor=Sensor(d,rig,ts,prior);pose=sensor.query(ts);_,ra=sensor.query(ts-.008);_,rb=pose
    guide=np.stack([np.rint(np.clip(128+12*(cam.transform(a.T@b,[0,0,0],4.)-GRID),0,255)).astype('u1') for a,b in zip(ra,rb)])
    d0=np.stack([cam.stereo(a,b,False)[0] for a,b in zip(p,pr)]);zs,conf,valid=map(np.stack,zip(*(cam.stereo(a,b) for a,b in zip(p,pr))))
    h=histories(cam,p,g,pose,d0,zs,conf)
    cv={'raw':raw,'photon':np.array(p)}
    for arm,m in h.items():
        obs=np.concatenate((raw,np.array(p),m,guide),axis=3)
        cv[arm]=nn.output(bank,obs,200,8)['motion']
    return cv,(d0,zs,valid),dict(raw_zero=float((raw==0).mean()),raw_255=float((raw==255).mean()))
