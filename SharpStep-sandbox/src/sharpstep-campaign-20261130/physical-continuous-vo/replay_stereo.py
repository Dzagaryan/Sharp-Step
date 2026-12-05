"""Portable unmodified-ISP or CLAHE stereo VO. Inputs are two time-indexed videos and camera calibration only."""
import argparse,csv,time
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation
from stereo_track import StereoVO
def nearest(t,v):
    i=np.searchsorted(t,v).clip(1,len(t)-1);return np.where(abs(t[i]-v)<abs(t[i-1]-v),i,i-1)
def calibrate(z):
    size=(480,364);scale=np.diag([*np.divide(size,z['resolution']),1.])
    K=[scale@z[s+'_intrinsics'] for s in ('left','right')];dist=[z[s+'_dist'] for s in ('left','right')]
    T=np.linalg.inv(z['right_to_left']);r1,r2,p0,p1,*_=cv2.stereoRectify(K[0],dist[0],K[1],dist[1],size,T[:3,:3],T[:3,3],alpha=0)
    assert abs(p0[0,2]-p1[0,2])<1e-8 and p1[0,3]<0
    maps=[cv2.initUndistortRectifyMap(k,d,r,p,size,cv2.CV_16SC2) for k,d,r,p in zip(K,dist,(r1,r2),(p0,p1))]
    return p0[:,:3],-p1[0,3]/p1[0,0],maps
class Video:
    def __init__(self,path,first):
        self.cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]);assert self.cap.isOpened() and self.cap.set(cv2.CAP_PROP_POS_FRAMES,int(first));self.next=int(first)
    def get(self,n):
        n=int(n);assert n>=self.next
        while self.next<n:assert self.cap.grab();self.next+=1
        ok,bgr=self.cap.read();assert ok and int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))==n+1;self.next=n+1
        rgb=cv2.cvtColor(cv2.resize(bgr,(480,364),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB);return cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    def close(self):self.cap.release()
def replay(left,right,calibration,start,end,method='raw'):
    with np.load(calibration) as z:
        lt=z['left_t'];rt=z['right_t'];k,b,maps=calibrate(z)
    slots=np.arange(start,end+.00001,.05);assert slots[0]>=lt[0] and slots[-1]<=lt[-1]
    li=nearest(lt,slots);ri=nearest(rt,lt[li]);sources=[Video(left,li[0]),Video(right,ri[0])]
    vo=StereoVO(k,b,.2);contrast=cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8))
    try:
        for i,j in zip(li,ri):
            t0=time.perf_counter();raw=[src.get(idx) for src,idx in zip(sources,(i,j))]
            pre=[v if method=='raw' else contrast.apply(v) for v in raw];im=[cv2.remap(v,*m,cv2.INTER_LINEAR) for v,m in zip(pre,maps)]
            T,status=vo.push(*im,lt[i],abs(rt[j]-lt[i])<=.002001)
            yield dict(left_id=int(i),right_id=int(j),t=float(lt[i]),x=T[0,3],y=T[1,3],z=T[2,3],**dict(zip(('qx','qy','qz','qw'),Rotation.from_matrix(T[:3,:3]).as_quat())),
               **status,decode_and_update_ms=1000*(time.perf_counter()-t0))
    finally:
        for src in sources:src.close()
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--left',required=True);a.add_argument('--right',required=True);a.add_argument('--calibration',required=True);a.add_argument('--start',type=float,required=True);a.add_argument('--end',type=float,required=True);a.add_argument('--method',choices=['raw','clahe'],default='raw');a.add_argument('--output',type=Path,required=True);q=a.parse_args();cv2.setNumThreads(1)
    with q.output.open('w',newline='') as f:
        writer=None
        for row in replay(q.left,q.right,q.calibration,q.start,q.end,q.method):
            if writer is None:writer=csv.DictWriter(f,fieldnames=row);writer.writeheader()
            writer.writerow(row)
