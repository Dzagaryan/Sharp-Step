"""Finite equal-radius NCC matched filter and a conventional forward-backward LK."""
import numpy as np,cv2
PATCH=13
def ncc(a,b,uv,init,r):
    n=len(uv);xy=np.asarray(init,dtype='f8').copy();scores=np.full(n,-2.,'f4')
    margin=PATCH//2+1;h,w=a.shape
    for i,(src,dst) in enumerate(zip(uv,init)):
        if not (margin<=src[0]<w-margin and margin<=src[1]<h-margin and margin+r<=dst[0]<w-margin-r and margin+r<=dst[1]<h-margin-r):continue
        tpl=cv2.getRectSubPix(a,(PATCH,PATCH),tuple(src))
        if cv2.meanStdDev(tpl)[1][0,0]<2:continue
        region=cv2.getRectSubPix(b,(PATCH+2*r,PATCH+2*r),tuple(dst))
        corr=cv2.matchTemplate(region,tpl,cv2.TM_CCOEFF_NORMED)
        _,score,_,(x,y)=cv2.minMaxLoc(corr);scores[i]=score
        sub=np.zeros(2)
        for k,pos in enumerate((x,y)):
            if not (0<pos<2*r):continue
            u,v,t=(corr[y,x-1:x+2] if k==0 else corr[y-1:y+2,x]).astype(float)
            denom=u-2*v+t
            if denom< -1e-5:sub[k]=np.clip(.5*(u-t)/denom,-.5,.5)
        xy[i]=dst+[x-r,y-r]+sub
    return xy,scores

def lk(a,b,uv,init=None):
    if not len(uv):return uv.copy(),np.empty(0,'f4')
    p=np.asarray(uv,'f4').reshape(-1,1,2)
    kw=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,25,.01))
    q,valid,_=cv2.calcOpticalFlowPyrLK(a,b,p,None if init is None else np.asarray(init,'f4').reshape(-1,1,2).copy(),flags=0 if init is None else cv2.OPTFLOW_USE_INITIAL_FLOW,**kw)
    back,ret,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**kw)
    s=valid[:,0].astype(bool)&ret[:,0].astype(bool)&(np.linalg.norm(back[:,0]-p[:,0],axis=1)<=1)
    return q[:,0].astype('f8'),s.astype('f4')

def metrics(xy,score,threshold,ids,y):
    accept=score>=threshold;tol=2.5
    ok=np.linalg.norm(xy[ids]-y,axis=1)<=tol
    known=accept[ids];unknown=np.ones(len(xy),bool);unknown[ids]=False
    return np.array([100*np.mean(known&ok),100*np.mean(known&~ok),100*np.mean(~known),100*np.mean(accept),100*np.mean(accept[unknown]) if unknown.any() else np.nan]) if len(y) else np.full(5,np.nan)
