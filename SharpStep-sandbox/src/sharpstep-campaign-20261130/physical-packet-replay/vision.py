import os
import tarfile
import time
import cv2
import numpy as np
from common import CACHE,ANY_CACHE


def pause_until(ns):
    remaining=ns-time.monotonic_ns()
    if remaining>250000:
        time.sleep((remaining-175000)*1e-9)
    while time.monotonic_ns()<ns:
        pass


def flow(a,b,p):
    if not len(p):
        return p,np.zeros(0,bool)
    kw=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,16,.02))
    v,ok,_=cv2.calcOpticalFlowPyrLK(a,b,p.astype('f4')[:,None],None,**kw)
    back,ok2,_=cv2.calcOpticalFlowPyrLK(b,a,v,None,**kw)
    return v[:,0],ok[:,0].astype(bool)&ok2[:,0].astype(bool)&(np.linalg.norm(back[:,0]-p,axis=1)<.85)


class Track:
    def __init__(self,sz):
        self.w,self.h=sz
        self.roi=(self.w//8,self.h//4,self.w-self.w//8,self.h-self.h//4)
        self.p=np.empty((0,2),dtype='f4');self.ids=np.empty(0,int)
        self.next=0;self.selected=None;self.prev=None;self.t=None

    def __call__(self,gray,t,row):
        off=np.array(self.roi[:2],dtype='f4')
        a,b,c,d=self.roi
        im=np.ascontiguousarray(gray[b:d,a:c])
        p=self.p;ids=self.ids
        if len(p):
            q,ok=flow(self.prev,im,p)
            ok&=(q[:,0]>5)&(q[:,0]<im.shape[1]-5)&(q[:,1]>5)&(q[:,1]<im.shape[0]-5)
            v=(q[ok]-p[ok])/(t-self.t+row*(q[ok,1]-p[ok,1]))[:,None]
            p=q[ok];ids=ids[ok]
        else:
            v=np.empty((0,2),dtype='f4')
        if len(p)<28:
            mask=np.full(im.shape,255,'u1')
            for xy in p:
                cv2.circle(mask,tuple(np.int32(xy)),9,0,-1)
            more=cv2.goodFeaturesToTrack(im,40-len(p),.012,10,mask=mask,blockSize=5)
            if more is not None:
                more=more[:,0];n=len(more)
                p=np.concatenate([p,more]);v=np.concatenate([v,np.zeros((n,2),'f4')])
                ids=np.r_[ids,np.arange(self.next,self.next+n)];self.next+=n
        self.p,self.ids,self.prev,self.t=p,ids,im,t
        if not len(ids):
            self.selected=None
            return -1,None,None,0
        if self.selected is None or self.selected not in ids:
            center=np.array([self.w/2,self.h/2])
            self.selected=int(ids[np.argmin(np.linalg.norm(p+off-center,axis=1))])
        k=np.flatnonzero(ids==self.selected)[0]
        return self.selected,(p[k]+off).tolist(),v[k].tolist(),len(p)


def frontend(conn,tag,mode,j,meta,stop):
    if mode in ("actualQueue","replay50Queue"):
        from pipeline_camera import streaming
        return streaming(conn,j,meta,stop,Track,pause_until)
    if mode=="norm30causal":
        from norm_camera import norm_frontend
        return norm_frontend(conn,j,meta,stop,Track,pause_until)
    os.sched_setaffinity(0,{24,25})
    cv2.setNumThreads(1)
    ts=meta['cam'];track=Track(meta['size'])
    if tag=='go':
        cap=cv2.VideoCapture(str(CACHE/'short/img_left.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
        if mode in ('actualLuma','replay50Luma','singleROI'):
            assert cap.set(cv2.CAP_PROP_CONVERT_RGB,0)
        assert cap.isOpened() and cap.set(cv2.CAP_PROP_POS_FRAMES,j-1)
        assert cap.grab()
        assert int(cap.get(cv2.CAP_PROP_POS_FRAMES))==j
    else:
        tar=tarfile.open(ANY_CACHE/tag/'hdr_frames.tar')
        tar.getmembers()
    if mode=='singleROI':
        mapx,mapy=cv2.convertMaps(*meta['maps'],cv2.CV_32FC1)
        a,b,c,d=track.roi
        fused=cv2.convertMaps(4*mapx[b:d,a:c]+1.5,4*mapy[b:d,a:c]+1.5,cv2.CV_16SC2)
        canvas=np.zeros((meta['size'][1],meta['size'][0]),dtype='u1')
    conn.send(('ready',))
    zero=conn.recv()
    t0=ts[j];idx=j;slot=0
    while ts[idx]-t0<stop+.001:
        t=ts[idx]
        due=zero+round((t-t0)*1e9)
        pause_until(due+(21475000 if mode=="jpeg10readout" else 0))
        start=time.monotonic_ns()
        if tag=='go':
            ok,image=cap.read()
            assert ok and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==idx+1
        else:
            blob=tar.extractfile(f'hdr_front/{idx:06d}.jpeg').read()
            image=cv2.imdecode(np.frombuffer(blob,'u1'),cv2.IMREAD_REDUCED_GRAYSCALE_4)
        dec=time.monotonic_ns()
        if mode=='norm30':
            next_t=t0+(slot+1)/30
            if idx>j and ts[idx+1]<next_t:
                conn.send(('skip',idx,(dec-start)*1e-6,(dec-due)*1e-6));idx+=1;continue
            if idx>j:slot+=1
        if mode=='singleROI':
            cv2.remap(image,*fused,cv2.INTER_LINEAR,dst=canvas[b:d,a:c])
            gray=canvas
        elif tag=='go':
            sm=cv2.resize(image,meta['size'],interpolation=cv2.INTER_AREA)
            lum=sm if sm.ndim==2 else cv2.cvtColor(sm,cv2.COLOR_BGR2GRAY)
            gray=cv2.remap(lum,*meta['maps'],cv2.INTER_LINEAR)
        else:
            gray=image
        prep=time.monotonic_ns()
        ident,xy,v,n=track(gray,t,meta['row'])
        finish=time.monotonic_ns()
        conn.send(('frame',idx,float(t),ident,xy,v,n,(dec-start)*1e-6,(prep-dec)*1e-6,(finish-prep)*1e-6,
                    (finish-due)*1e-6))
        idx+=1
    if tag=='go':cap.release()
    else:tar.close()
    conn.send(('done',))
