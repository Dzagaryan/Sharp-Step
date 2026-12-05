"""Four immutable observable descriptors, including a fixed-grid RGB-only LK."""
from pathlib import Path
import hashlib
import numpy as np
import cv2
HERE=Path(__file__).resolve().parent
RUNS=HERE.parent;STAND=RUNS.parent
RGB_NAMES=('mean_gray_0_1','mean_gradient','median_flow_px','reliable_flow_fraction')
cv2.setNumThreads(1)

def digest(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()

def measures(a,b):
    i,j=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in (a,b)]
    smooth=cv2.GaussianBlur(j.astype('f4')/255.,(3,3),.8)
    gx=cv2.Sobel(smooth,cv2.CV_32F,1,0,ksize=3,scale=.125)
    gy=cv2.Sobel(smooth,cv2.CV_32F,0,1,ksize=3,scale=.125)
    y,x=np.mgrid[8:j.shape[0]:16,8:j.shape[1]:16]
    src=np.stack((x.ravel(),y.ravel()),axis=1).astype('f4')[:,None]
    args=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.002))
    xy,ok,_=cv2.calcOpticalFlowPyrLK(i,j,src,None,**args)
    back,valid,_=cv2.calcOpticalFlowPyrLK(j,i,xy,None,**args)
    pt=xy[:,0]
    usable=(ok[:,0]!=0)&(valid[:,0]!=0)&(np.linalg.norm((back-src)[:,0],axis=1)<=2)&(pt[:,0]>=0)&(pt[:,0]<j.shape[1])&(pt[:,1]>=0)&(pt[:,1]<j.shape[0])
    flow=np.linalg.norm((xy-src)[usable,0],axis=1)
    return [float(j.mean()/255.),float(np.mean(np.hypot(gx,gy))),float(np.median(flow)) if flow.size else 0.,float(usable.mean())]

def latest_pair(before,ready,lock):
    for j in range(before-1,0,-1):
        if max(ready[j],ready[j-1])<=lock+1e-10:return [j-1,j]
    return []

def native_times(before,ms=8):
    return np.ceil((((np.arange(before)+.5)/30+ms/2000)*200)-1.e-8)/200

def audit_pair(raw,ids,ready,lock,ms):
    if not ids:return dict(vector=None,ids=[],available_s=[],slack_ms=None,ms=[],raw_sha=[])
    assert ids[1]==ids[0]+1 and max(ready[i] for i in ids)<=lock+1e-10
    return dict(vector=measures(raw[ids[0]],raw[ids[1]]),ids=ids,available_s=[float(ready[i]) for i in ids],
        slack_ms=1000*(lock-max(ready[i] for i in ids)),ms=[int(ms[i]) for i in ids],raw_sha=[digest(raw[i]) for i in ids])
