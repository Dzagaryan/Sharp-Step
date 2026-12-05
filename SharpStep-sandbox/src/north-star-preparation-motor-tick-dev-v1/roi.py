"""Полоса Photon, её действительные байты и ограниченная причинная подготовка."""
import sys
from pathlib import Path
import cv2,numpy as np
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H.parent/'north-star-readout-bench-v1'),str(H.parent/'north-star-moving-target-anticipation-dev-v1')]
from optimized import filter_image,filter_rgb_exact
from policy import marker
F=220.8;W=384;WIDTH=56
def band(raw,white,l,r):
    lo=max(0,l-2);hi=min(W,r+2)
    z=filter_image(np.ascontiguousarray(raw[:,lo:hi]),white,8,'columns_exact')
    return np.ascontiguousarray(z[:,l-lo:r-lo])
def detect(rgb,left):
    r,g,b=cv2.split(rgb)
    mask=(r>=90)&(cv2.subtract(r,g)>=36)&(cv2.subtract(g,b)>=25)
    mask=cv2.morphologyEx(mask.astype('u1'),cv2.MORPH_CLOSE,np.ones((5,5),'u1'))
    n,_,stats,centers=cv2.connectedComponentsWithStats(mask,connectivity=8)
    if n<=1:return None
    k=1+int(np.argmax(stats[1:,4]));x,y,w,h,area=map(int,stats[k]);right=left+rgb.shape[1]
    if area<80 or (left>0 and x<4) or (right<W and x+w>rgb.shape[1]-4):return None
    return [float(centers[k,0]+left),float(centers[k,1]),area]
def ff(packets,t):
    eligible=[v for v in packets if v['apply']<=t+1e-10 and t<v['end']-1e-10]
    return eligible[-1]['yaw'] if eligible else 0.
def predict(i,lock,mode,positions,sensors,packets):
    center=(i+.5)/30
    if not positions:return dict(left=164,right=220,source_ids=[],predicted=191.5,gyro_used=0,packets=[])
    latest=positions[-1];x=latest[1];src=(latest[0]+.5)/30
    prev=positions[-2] if len(positions)>1 else None
    dt=(latest[0]-prev[0])/30 if prev else 0.
    vel=float(np.clip((x-prev[1])/dt,-400,400)) if dt else 0.
    times=np.array([z[0] for z in sensors]);rates=np.array([z[1] for z in sensors])
    def rate(t):
        k=int(np.searchsorted(times,t+1e-10,side='right'))-1
        return 0. if k<0 else rates[k]
    def integrate(lo,hi,fn):
        if hi<=lo:return 0.
        ts=np.unique(np.r_[lo,np.arange(np.ceil((lo+1e-9)*200),np.ceil((hi-1e-10)*200))/200,hi])
        return sum(fn((a+b)/2)*(b-a) for a,b in zip(ts[:-1],ts[1:]))
    sens=mode in ('S','P');usep=mode in ('C','P')
    angular=lambda t:ff(packets,t) if not sens else rate(t)
    oldrate=integrate(src-dt,src,angular)/dt if dt else angular(src)
    residual=vel-F*oldrate if dt else 0.
    angle=integrate(src,center,angular)
    if mode=='P':angle+=integrate(max(src,lock),center,lambda t:ff(packets,t)-ff(packets,lock))
    pred=x+residual*(center-src)+F*angle
    left=int(np.clip(round(pred)-WIDTH//2,0,W-WIDTH))
    return dict(left=left,right=left+WIDTH,predicted=float(pred),source_ids=([prev[0]] if prev else [])+[latest[0]],gyro_used=len(sensors) if sens else 0,packets=[v['seq'] for v in packets] if usep else [])
