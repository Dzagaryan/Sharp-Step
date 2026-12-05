"""Causal pixel recovery on native-rate stereo; the second eye is accessible only to the scorer."""
import os
import sys
import time
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from source import H,load,calibration,write
cv2.setNumThreads(1)
DETECT=cv2.ORB_create(nfeatures=1400)
HG=cv2.ORB_create(nfeatures=600,scaleFactor=1.2,nlevels=8,edgeThreshold=16,patchSize=31,fastThreshold=12)
MATCH=cv2.BFMatcher(cv2.NORM_HAMMING,crossCheck=True)
RATIO=cv2.BFMatcher(cv2.NORM_HAMMING)
TERMS=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.002)
WINS={}
ARMS=['cv','homography','phase','gyro']
def detect(img,detector=DETECT):
    k,d=detector.detectAndCompute(img,None)
    return np.float32([x.pt for x in k]).reshape(-1,2),d,k
def match(a,b):
    if a is None or b is None:return {}
    return {m.queryIdx:m.trainIdx for m in MATCH.match(a,b) if m.distance<=60}
def stereo(aa,bb,sign):
    out={}
    for i,j in match(aa[1],bb[1]).items():
        x,y=aa[0][i]-bb[0][j]
        if abs(y)<=2 and 1.5<=x*sign<=160:out[i]=j
    return out
def truth(a,r,b,s,ids,sign):
    ar=stereo(a,r,sign); bs=stereo(b,s,sign)
    ab=match(a[1],b[1]);rs=match(r[1],s[1])
    xy=np.full((len(ids),2),np.nan,'f4')
    for k,i in enumerate(ids):
        if i in ab and i in ar and ab[i] in bs and ar[i] in rs and bs[ab[i]]==rs[ar[i]]:
            xy[k]=b[0][ab[i]]
    return xy
def klt(a,b,xy,g,wide):
    if len(xy)==0:return xy.copy(),np.zeros(0,bool)
    x=np.ascontiguousarray(xy[:,None,:],dtype='f4'); guess=np.ascontiguousarray(g[:,None,:],dtype='f4').copy()
    opts=dict(winSize=(21,21) if wide else (15,15),maxLevel=4 if wide else 2,criteria=TERMS,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    f,ok,_=cv2.calcOpticalFlowPyrLK(a,b,x,guess,**opts)
    rev,back,_=cv2.calcOpticalFlowPyrLK(b,a,f,x.copy(),**opts)
    q=f[:,0]
    good=ok[:,0].astype(bool)&back[:,0].astype(bool)&(np.linalg.norm(rev[:,0]-xy,axis=1)<=1)
    good&=np.all((q>=3)&(q<np.array(a.shape[::-1])-3),axis=1)
    return q,good
def shift(a,b):
    shape=a.shape[::-1]
    if shape not in WINS:WINS[shape]=cv2.createHanningWindow(shape,cv2.CV_32F)
    d,_=cv2.phaseCorrelate(a.astype('f4'),b.astype('f4'),WINS[shape])
    return np.array(d) if np.isfinite(d).all() else np.zeros(2)
def homography(a,b,x):
    axy,da,_=detect(a,HG);bxy,db,_=detect(b,HG)
    good=[] if da is None or db is None or len(db)<2 else [m for pair in RATIO.knnMatch(da,db,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.78*n.distance]
    if len(good)>=8:
        cv2.setRNGSeed(301105)
        h,mask=cv2.findHomography(axy[[m.queryIdx for m in good]],bxy[[m.trainIdx for m in good]],cv2.RANSAC,3.,maxIters=1000,confidence=.995)
        if h is not None and mask.sum()>=8:
            y=np.c_[x,np.ones(len(x))]@h.T
            if (np.abs(y[:,2])>1e-5).all():return y[:,:2]/y[:,2:]
    return x+shift(a,b)
def rotate(x,ta,tb,data,rig):
    t=data['imu_t']
    first=t.searchsorted(ta,'right')-1;last=t.searchsorted(tb,'right')-1
    if first<0 or last<first or ta-t[first]>.0051 or tb-t[last]>.0051:return None
    knots=np.r_[ta,t[first+1:last+1],tb];dt=np.diff(knots)
    if dt.max()>.0051:return None
    omega=data['gyro'][first:last+1]@rig['axes'][0].T
    r=np.eye(3)
    for inc in Rotation.from_rotvec(omega*dt[:,None]).as_matrix():r=r@inc
    k=rig['K'][0]
    y=np.c_[x,np.ones(len(x))]@(k@r.T@np.linalg.inv(k)).T
    return y[:,:2]/y[:,2:]
def recover(arm,prev,a,b,t,x,past,hist,data,rig):
    if arm=='cv':return x+(x-past)*((t[2]-t[1])/(t[1]-t[0]))
    if arm=='phase':return x+shift(a,b)
    if arm=='homography':return homography(a,b,x)
    q=rotate(x,t[1],t[2],data,rig);old=rotate(past,t[0],t[1],data,rig)
    if q is None or old is None:return None
    q[hist]+=(x[hist]-old[hist])*((t[2]-t[1])/(t[1]-t[0]))
    return q
def assay(ride):
    assert os.sched_getaffinity(0)=={2}
    data,_,_=load(ride);rig=calibration(data,ride);points={};rows=[]
    with np.load(H/(ride+'.npz')) as bank:
        windows=sorted(k[:-5] for k in bank.files if k.endswith('_left'))
        for wi,name in enumerate(windows):
            left,right,lt,rt,ids=[bank[name+'_'+s] for s in ('left','right','left_t','right_t','left_id')]
            leftfeat=[detect(v) for v in left];rightfeat=[detect(v) for v in right]
            for j in range(2,len(lt)):
                old,cur=leftfeat[j-1:j+1];orig=np.array(sorted(range(len(old[2])),key=lambda i:(-old[2][i].response,*old[2][i].pt,old[2][i].octave))[:96],dtype=int)
                x=old[0][orig]
                ref=truth(old,rightfeat[j-1],cur,rightfeat[j],orig,rig['sign']) if max(abs(rt[j-1:j+1]-lt[j-1:j+1]))<=.002 else np.full_like(x,np.nan)
                past,history=klt(left[j-1],left[j-2],x,x,False);past[~history]=x[~history]
                key=f'{name}_{int(ids[j])}'
                points[key+'_from']=x;points[key+'_ref']=ref
                rec={}
                offset=(j+wi)%4
                for arm in ARMS[offset:]+ARMS[:offset]:
                    wall=time.perf_counter_ns();cpu=time.thread_time_ns()
                    f,ok=klt(left[j-1],left[j],x,x,False)
                    first=(time.perf_counter_ns()-wall)/1e6
                    result=f.copy();keep=ok.copy()
                    if (~ok).any():
                        q=recover(arm,*left[j-2:j+1],lt[j-2:j+1],x[~ok],past[~ok],history[~ok],data,rig)
                        if q is not None:
                            y,g=klt(left[j-1],left[j],x[~ok],q,True);result[~ok]=y;keep[~ok]=g
                    elapsed=(time.perf_counter_ns()-wall)/1e6;ct=(time.thread_time_ns()-cpu)/1e6
                    result[~keep]=np.nan;points[key+'_'+arm]=result
                    rec[arm]=dict(first=first,total=elapsed,cpu=ct)
                    if arm==ARMS[offset]:points[key+'_base_ok']=ok
                    else:assert np.array_equal(ok,points[key+'_base_ok'])
                rows.append(dict(key=key,name=name,ids=ids[j-2:j+1].tolist(),t=lt[j-2:j+1].tolist(),right_diff_ms=(1000*(rt[j-1:j+1]-lt[j-1:j+1])).tolist(),time=rec))
    np.savez_compressed(H/(ride+'-points.npz'),**points)
    write(ride+'-timing.json',rows)
if __name__=='__main__':assay(sys.argv[1])
