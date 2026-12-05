"""Independent offline labels. No execution process imports this module."""
import json
import os
import sys
import tarfile
from functools import lru_cache
import cv2
import numpy as np
from common import HERE,ANY_CACHE,CACHE,go,meta,write,yaw


def graygo(cap,rig,side):
    ok,image=cap.read()
    if not ok:raise EOFError
    small=cv2.resize(image,rig['size'],interpolation=cv2.INTER_AREA)
    return cv2.remap(cv2.cvtColor(small,cv2.COLOR_BGR2GRAY),*rig['maps'][side],cv2.INTER_LINEAR)


def gather(tag,lo,hi):
    imgs={}
    if tag=='go':
        _,rig,_=go()
        for side,label in enumerate(['left','right']):
            cap=cv2.VideoCapture(str(CACHE/'short'/('img_'+label+'.mp4')),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
            cap.set(cv2.CAP_PROP_POS_FRAMES,lo)
            for j in range(lo,hi+1):
                imgs[(j,side)]=graygo(cap,rig,side)
            cap.release()
    else:
        with tarfile.open(ANY_CACHE/tag/'hdr_frames.tar') as t:
            for j in range(lo,hi+1):
                buf=t.extractfile(f'hdr_front/{j:06d}.jpeg').read()
                imgs[(j,0)]=cv2.imdecode(np.frombuffer(buf,'u1'),cv2.IMREAD_REDUCED_GRAYSCALE_4)
    return imgs


def temporal(a,b,p):
    pt=np.array(p,'f4').reshape(1,1,2)
    kw=dict(winSize=(23,23),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,pt,None,**kw)
    back,chk,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**kw)
    if not(ok[0,0] and chk[0,0] and np.linalg.norm(back-pt)<=.8):return None
    if np.any(q.ravel()<8) or np.any(q.ravel()>np.array(a.shape[::-1])-8):return None
    return q.ravel().astype(float)


def stereo_one(a,b,p,sign):
    x,y=map(float,p);radius=5;n=129
    if not (radius<x<a.shape[1]-radius and radius<y<a.shape[0]-radius):return None
    # Candidate column for index k is x-sign*(k+1). Keep true center even for subpixel probes.
    hi=min(n,int(x-radius-1) if sign>0 else int(a.shape[1]-radius-2-x))
    if hi<5:return None
    start=min(x-sign,x-sign*hi)
    templ=cv2.getRectSubPix(a,(11,11),(x,y))
    strip=cv2.getRectSubPix(b,(hi+10,11),(start+(hi-1)/2,y))
    if np.std(templ)<3:return None
    scores=cv2.matchTemplate(strip,templ,cv2.TM_CCOEFF_NORMED)[0]
    i=int(np.argmax(scores));peak=scores[i]
    far=np.abs(np.arange(len(scores))-i)>2
    if i==0 or i==len(scores)-1 or peak<.85 or peak-np.max(scores[far])<.035:return None
    l,c,r=scores[i-1:i+2]
    f=.5*(l-r)/min(float(l-2*c+r),-1e-6)
    return np.array([start+i+np.clip(f,-.5,.5),y])


def stereo(a,b,p,sign):
    q=stereo_one(a,b,p,sign)
    if q is None:return None
    back=stereo_one(b,a,q,-sign)
    return q if back is not None and np.linalg.norm(back-p)<=1.2 else None


def evaluate(folder):
    cv2.setNumThreads(1)
    f=json.loads((folder/'frontend.json').read_text())
    recv=json.loads((folder/'received.json').read_text())
    tag=f['tag'];m=meta(tag);ts=m['cam'];frames={int(x[0]):x for x in f['frames'] if x[2]>=0}
    tmin=min(f['ticks']);tmax=max(f['ticks'])
    js=[r[4] for r in recv]; imgs=gather(tag,min(js),max(max(js)+3,int(np.searchsorted(ts,tmax))+2))
    if tag=='go': _,rig,lidar=go()
    def selected(j):return np.array(frames[j][3],float)
    @lru_cache(None)
    def current(j):
        if tag!='go':return None
        p=selected(j)
        q=stereo(imgs[j,0],imgs[j,1],p,rig['sign'])
        if q is None:return None
        X=cv2.triangulatePoints(*rig['P'],p.reshape(2,1),q.reshape(2,1)).ravel()
        X=X[:3]/X[3]
        return (X,q) if .5<=X[2]<=60 else None
    @lru_cache(None)
    def direct(j,k):
        if k<=j or (k,0) not in imgs:return None
        p=selected(j);obs=temporal(imgs[j,0],imgs[k,0],p)
        if obs is None:return None
        if tag=='go':
            s=current(j)
            if s is None:return None
            q=stereo(imgs[k,0],imgs[k,1],obs,rig['sign'])
            if q is None:return None
            q2=temporal(imgs[j,1],imgs[k,1],s[1])
            if q2 is None or np.linalg.norm(q-q2)>1.5:return None
        else:
            # Independent temporal path j→k+1→k verifies the direct j→k track.
            tail=temporal(imgs[j,0],imgs[k+1,0],p)
            if tail is None:return None
            back=temporal(imgs[k+1,0],imgs[k,0],tail)
            if back is None or np.linalg.norm(back-obs)>1.:return None
            # Raw centered patch agreement is independent of the gyro and operational LK.
            a=cv2.getRectSubPix(imgs[j,0],(11,11),tuple(p))
            b=cv2.getRectSubPix(imgs[k,0],(11,11),tuple(obs))
            if min(a.std(),b.std())<3 or cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED)[0,0]<.85:return None
        return obs
    @lru_cache(None)
    def reference(j,tick):
        T=f['ticks'][tick]
        i=np.searchsorted(ts,T)
        k=min([i-1,i],key=lambda h:abs(ts[h]-T))
        y=None if abs(ts[k]-T)>.001 else direct(j,k)
        out={}
        if y is not None:
            time_row=ts[k]+m['row']*(y[1]-m['center'])
            out['center']=[*y];out['row_ms']=(time_row-T)*1000
            if abs(time_row-T)<=.001:out['direct']=[*y]
        if tag=='go' and current(j) is not None and direct(j,j+1) is not None:
            v=lidar.project(ts[j],T,current(j)[0][None],m['K'])
            if v is not None:out['lidar']=v[0].tolist()
        return out
    # One copy of each score per (real source ID, real tick). Methods retain their own observed outcomes.
    labels={f'{j}/{i}':reference(j,i) for i,j in sorted({(r[0],r[4]) for r in recv})}
    write(folder/'labels.json',labels)
    print(folder.name,len(labels),flush=True)

if __name__=='__main__':
    for folder in sorted((HERE/sys.argv[1]).iterdir()):
        if not (folder/'labels.json').exists():
            evaluate(folder)
