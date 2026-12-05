"""Address selection consumes predictions only. Matchers receive only explicit captured pixel rectangles."""
import cv2
import numpy as np
cv2.setNumThreads(1)
NATIVE=(384,216)
def rect(xy,w,h):
    # Integer center sample is conventionally floor/nearest; all rectangles have the same fixed dimensions at boundaries.
    x=int(np.clip(np.rint(xy[0]-(w-1)/2),0,384-w));y=int(np.clip(np.rint(xy[1]-(h-1)/2),0,216-h))
    return x,y,w,h
def addresses(kind,xy,hyp):
    if kind=='strip':return [rect(xy,16,216)]
    if kind=='box':return [rect(xy,48,72)]
    if kind in ('static_strip','static_box'):
        w,h=(16,216) if kind=='static_strip' else (48,72)
        centers=np.array([175,191,207]) if kind=='static_strip' else np.array([167,191,215])
        return [rect((centers[np.argmin(abs(centers-xy[0]))],107),w,h)]
    if kind=='three':return [rect(p,24,48) for p in hyp]
    if kind=='full':return [(0,0,384,216)]
    raise ValueError(kind)
def grab(frame,rr):
    return [(x,y,np.array(frame[y:y+h,x:x+w],copy=True,order='C')) for x,y,w,h in rr]
def fit_match(previous,point,target,roi,late,shape=(7,13)):
    """A shared late motion estimate bounds search for every already captured view, independently of the chosen addresses."""
    if not np.isfinite(point).all():return dict(uv=None,ncc=-1.,margin=0.,texture=0.)
    pw,ph=shape;patch=cv2.getRectSubPix(previous,shape,tuple(map(float,point)))
    texture=float(patch.std());candidates=[]
    for x,y,data in target:
        x0=max(0,int(np.floor(late[0]-36))-pw//2-x);x1=min(data.shape[1],int(np.ceil(late[0]+36))+pw//2+1-x)
        y0=max(0,int(np.floor(late[1]-24))-ph//2-y);y1=min(data.shape[0],int(np.ceil(late[1]+24))+ph//2+1-y)
        if x1-x0<pw or y1-y0<ph:continue
        cc=cv2.matchTemplate(data[y0:y1,x0:x1],patch,cv2.TM_CCOEFF_NORMED)
        co=np.indices(cc.shape)[::-1].transpose(1,2,0)+np.array([x+x0+pw//2,y+y0+ph//2])
        # A weak identical late spatial preference resolves repeated texture in loud synthetic imagery.
        score=cc-.00035*np.minimum(75.,np.linalg.norm(co-late,axis=2))
        for _ in range(3):
            iy,ix=np.unravel_index(np.argmax(score),score.shape);val=float(score[iy,ix]);pt=co[iy,ix];raw=float(cc[iy,ix])
            if val<-1.: break
            candidates.append((val,raw,pt))
            score[(np.square(co-pt).sum(axis=2)<=16)]=-3.
    if not candidates:return dict(uv=None,ncc=-1.,margin=0.,texture=texture)
    candidates.sort(key=lambda v:-v[0]);first=candidates[0]
    alternate=next((v for v in candidates[1:] if np.linalg.norm(v[2]-first[2])>4.),None)
    return dict(uv=first[2].tolist(),ncc=first[1],margin=first[0]-alternate[0] if alternate is not None else 2.,texture=texture)
def full_lk(prev,cur,point,init):
    args=dict(winSize=(15,15),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.005))
    a=np.asarray(point,dtype='f4').reshape(1,1,2);u=np.asarray(init,dtype='f4').reshape(1,1,2)
    v,s,_=cv2.calcOpticalFlowPyrLK(prev,cur,a,u.copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**args)
    back,ss,_=cv2.calcOpticalFlowPyrLK(cur,prev,v,a.copy(),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,**args)
    return dict(uv=v[0,0].astype(float).tolist() if s[0,0] and ss[0,0] and np.linalg.norm(back[0]-a[0])<=1.5 else None)
def outcome(hit,truth,visible,good,conf,margin):
    seen=bool(good and hit['uv'] is not None and hit.get('ncc',1.)>=conf and hit.get('margin',2.)>=margin and hit.get('texture',20.)>=2.)
    err=float(np.linalg.norm(np.array(hit['uv'])-truth)) if seen and visible else 1.e5
    return dict(correct=int(err<=3),wrong=int(seen and err>3),missing=int(not seen),error=float(min(2.,err/2)))
