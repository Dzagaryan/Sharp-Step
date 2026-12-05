"""Known printed planar fiducial, unknown location in the acquired noisy image."""
import cv2,numpy as np
from time import perf_counter_ns
def localize(img,template):
    start=perf_counter_ns()
    corr=cv2.matchTemplate(np.ascontiguousarray(img,dtype=np.float32),template,cv2.TM_CCOEFF_NORMED)
    _,best,_,loc=cv2.minMaxLoc(corr);x,y=loc
    v=[]
    for p,d,n,axis in [(x,0,corr.shape[1],0),(y,0,corr.shape[0],1)]:
        if p<=0 or p>=n-1:v.append(0.);continue
        before=corr[y,x-1] if axis==0 else corr[y-1,x];after=corr[y,x+1] if axis==0 else corr[y+1,x]
        curve=before-2*best+after
        v.append(float(np.clip(.5*(before-after)/curve,-.5,.5)) if curve<-.00001 else 0.)
    corr[max(0,y-6):y+7,max(0,x-6):x+7]=-1
    second=float(corr.max());xy=np.array([x+7.5+v[0],y+7.5+v[1]])
    return (best>=.45 and best-second>=.07),xy,best,second,(perf_counter_ns()-start)*1e-6
