"""Stereo SE(3) odometry with a persistent world map; image-only unless gyro measurements are supplied."""
import cv2,numpy as np,time
from scipy.spatial import cKDTree
LK=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.01))
def inv(T):
    out=np.eye(4);out[:3,:3]=T[:3,:3].T;out[:3,3]=-out[:3,:3]@T[:3,3];return out
def transform(T,p):return p@T[:3,:3].T+T[:3,3]
def gray(rgb):return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
def triangulated(points,d,K,B):
    depth=K[0,0]*B/d;rays=np.c_[points,np.ones(len(points))]@np.linalg.inv(K).T
    return rays*depth[:,None]
def grid_corners(im):
    h,w=im.shape;pool=[]
    for y0,y1 in zip(np.linspace(0,h,7,dtype=int)[:-1],np.linspace(0,h,7,dtype=int)[1:]):
        for x0,x1 in zip(np.linspace(0,w,9,dtype=int)[:-1],np.linspace(0,w,9,dtype=int)[1:]):
            uv=cv2.goodFeaturesToTrack(im[y0:y1,x0:x1],maxCorners=18,qualityLevel=.012,minDistance=5,blockSize=5)
            if uv is not None:pool.append(uv[:,0]+np.array([x0,y0],'f4'))
    return np.vstack(pool) if pool else np.empty((0,2),'f4')
class StereoVO:
    def __init__(self,K,baseline,refresh_s=.2):
        self.K=np.asarray(K);self.B=float(baseline);self.refresh=float(refresh_s)
        self.matcher=cv2.StereoSGBM_create(0,128,3,72,288,1,31,8,30,2,cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.last=None;self.last_t=None;self.T=np.eye(4);self.seed_t=-1e9;self.world=np.empty((0,3));self.uv=np.empty((0,2),'f4')
    def stereo(self,l,r):
        uv=grid_corners(l)
        if not len(uv):return np.empty((0,3)),uv
        def disp(a,b):
            a=cv2.copyMakeBorder(a,0,0,128,0,cv2.BORDER_REPLICATE);b=cv2.copyMakeBorder(b,0,0,128,0,cv2.BORDER_REPLICATE)
            return self.matcher.compute(a,b)[:,128:].astype('f4')/16
        dl=disp(l,r);dr=disp(np.fliplr(r),np.fliplr(l))[:,::-1]
        x,y=np.rint(uv).astype(int).T;d=dl[y,x];xr=np.rint(x-d).astype(int).clip(0,l.shape[1]-1)
        ok=(d>=1.5)&(d<=127)&(abs(dr[y,xr]-d)<=1.)&(x-d>=3)
        uv,d=uv[ok],d[ok]
        if not len(uv):return np.empty((0,3)),uv
        init=uv.copy();init[:,0]-=d
        dst,ok,_=cv2.calcOpticalFlowPyrLK(l,r,uv[:,None],init[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**LK)
        back,bok,_=cv2.calcOpticalFlowPyrLK(r,l,dst,uv[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**LK)
        v=dst[:,0];d=uv[:,0]-v[:,0];yes=ok[:,0].astype(bool)&bok[:,0].astype(bool)
        yes&=(np.linalg.norm(back[:,0]-uv,axis=1)<=.8)&(np.linalg.norm(v-init,axis=1)<=2.)
        yes&=(abs(uv[:,1]-v[:,1])<=1.)&(d>=1.5)&(d<=127)
        uv,d=uv[yes],d[yes];return triangulated(uv,d,self.K,self.B),uv
    def track(self,im,grot):
        uv=self.uv
        if not len(uv):return np.empty((0,3)),uv
        init=None
        if grot is not None:
            v=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(self.K).T@grot@self.K.T
            init=np.ascontiguousarray((v[:,:2]/v[:,2:]).reshape(-1,1,2),dtype='f4')
        target,ok,_=cv2.calcOpticalFlowPyrLK(self.last,im,uv[:,None],init,flags=cv2.OPTFLOW_USE_INITIAL_FLOW if init is not None else 0,**LK)
        prev,bok,_=cv2.calcOpticalFlowPyrLK(im,self.last,target,uv[:,None].copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**LK)
        v=target[:,0];use=ok[:,0].astype(bool)&bok[:,0].astype(bool)
        use&=(np.linalg.norm(prev[:,0]-uv,axis=1)<=1.)&np.all((v>=3)&(v<np.asarray(im.shape[::-1])-3),axis=1)
        return self.world[use],v[use]
    def pose(self,world,uv,im,dt):
        if len(uv)<12:return None,None,'few_tracks'
        # Solve in the previous local frame to keep the numerical conditioning of long trajectories.
        xyz=transform(inv(self.T),world);cv2.setRNGSeed(7123)
        ok,r,t,idx=cv2.solvePnPRansac(xyz,uv.astype('f8'),self.K,None,iterationsCount=120,reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        if not ok or idx is None or len(idx)<10 or len(idx)<.4*len(uv):return None,None,'few_inliers'
        ii=idx.ravel()
        cells=np.floor(3*uv[ii]/np.array(im.shape[::-1])).astype(int).clip(0,2)
        if len(np.unique(cells,axis=0))<3:return None,None,'coverage'
        r,t=cv2.solvePnPRefineLM(xyz[ii],uv[ii].astype('f8'),self.K,None,r,t);rot=cv2.Rodrigues(r)[0]
        rep=cv2.projectPoints(xyz[ii],r,t,self.K,None)[0][:,0]
        if np.median(np.linalg.norm(rep-uv[ii],axis=1))>1.5 or np.mean(((xyz[ii]@rot.T)+t.ravel())[:,2]>0)<.9:return None,None,'refinement'
        if np.linalg.norm(t)>9.*dt+.1 or np.linalg.norm(r)>np.deg2rad(450*dt+8):return None,None,'increment_limit'
        local=np.eye(4);local[:3,:3]=rot;local[:3,3]=t.ravel()
        return self.T@inv(local),ii,'ok'
    def push(self,left,right,t,stereo_ok=True,grot=None):
        ti=time.perf_counter();count=0;tracked=0;why='initial';added=0
        if self.last is not None:
            dt=t-self.last_t;assert dt>0;w,u=self.track(left,grot);tracked=len(w);T,ii,why=self.pose(w,u,left,dt)
            if T is None:
                self.world=np.empty((0,3));self.uv=np.empty((0,2),'f4')
                if grot is not None:self.T[:3,:3]=self.T[:3,:3]@grot
            else:self.T=T;self.world=w[ii];self.uv=u[ii];count=len(ii)
        if stereo_ok and (self.last is None or len(self.world)<110 or t-self.seed_t>=self.refresh-.002):
            x,u=self.stereo(left,right)
            if len(self.uv) and len(u):
                keep=cKDTree(self.uv).query(u)[0]>=5.;x,u=x[keep],u[keep]
            self.world=np.vstack((self.world,transform(self.T,x)));self.uv=np.vstack((self.uv,u));added=len(x);self.seed_t=t
        self.last=left;self.last_t=t
        return self.T.copy(),dict(reason=why,tracked=tracked,inliers=count,added=added,active=len(self.uv),time_ms=1000*(time.perf_counter()-ti))
