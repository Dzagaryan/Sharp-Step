"""Common fixed decoder and complete RGB for physically integrated RAW12 input."""
from collections import deque
from pathlib import Path
import json,sys,os,time
import cv2,numpy as np,torch
HERE=Path(__file__).resolve().parent
FID=HERE.parent
sys.path.insert(0,str(FID))
from paths import read,write
from matched import Revalidate
from metrics import evaluate,ratios
sys.path.insert(0,str(FID.parent/'cfa-restoration'))
from raw_camera.runtime import RawCamera
from raw_camera.history import History
from raw_camera.mosaic import mhc,filter_planes,to8
from inputs import previous
from filters import GRID,byte,inside,normalized,warp,build
LEVELS=((50,20),(200,12),(1000,8))
ARMS=('bilinear','spatial','prehead','detail','cfa')
class Detail:
    def __init__(self):
        self.past=deque(maxlen=3);self.maps=[];self.conf=[];self.gray=None
    def step(self,im,dose):
        gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
        if self.gray is None:out=im
        else:
            dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
            back=dis.calc(gray,self.gray,None);positions=GRID+back
            forward=dis.calc(self.gray,gray,None)
            distance=np.linalg.norm(back+warp(forward,positions),axis=2)
            reliability=np.exp(-.5*(distance/1.25)**2)*inside(positions)
            maps=[positions]+[positions+warp(m-GRID,positions) for m in self.maps[:2]]
            conf=[reliability]+[reliability*warp(c,positions) for c in self.conf[:2]]
            a=im.astype('f4');total=a.copy();weight=np.ones(gray.shape,'f4')
            for past,m,c in zip(self.past,maps,conf):
                aligned,w=normalized(im,past,m,c,dose)
                total+=w[...,None]*aligned;weight+=w
            hi=a-cv2.GaussianBlur(a,(0,0),.85)
            out=byte(total/weight[...,None]+.3*(1-1/weight[...,None])*hi)
            self.maps,self.conf=maps,conf
        self.past.appendleft(im);self.gray=gray
        return previous.restore_color(out)

class Front:
    def __init__(self,mode):
        self.mode=mode
        self.state=RawCamera() if mode=='cfa' else History() if mode=='prehead' else Detail() if mode=='detail' else None
    def process(self,raw,center,l,ms):
        if self.mode=='cfa':return self.state.process(raw,center,l,ms)
        y=to8((raw.astype('f4')-128)*(255./3840))
        if self.mode=='bilinear':return cv2.cvtColor(y,cv2.COLOR_BayerRGGB2RGB)
        v=to8(mhc(filter_planes(y,l,ms)))
        if self.mode=='spatial':return v
        if self.mode=='prehead':return self.state.update(v,l*ms/8)
        return self.state.step(v,l*ms/8)

def branch(frames,clock,l,ms,mode,gt,ref):
    det=Revalidate();op=None if mode in ('sharp','integrated') else Front(mode)
    events=[];timing=[];mse=[]
    for im,t,sharp in zip(frames,clock,ref):
        a=time.perf_counter_ns();rgb=op.process(im,float(t),l,ms) if op else im
        b=time.perf_counter_ns();events.append(det.step(rgb));c=time.perf_counter_ns()
        timing.append([(b-a)/1e6,(c-b)/1e6]);mse.append(float(np.mean((rgb.astype('f4')-sharp)**2,dtype=np.float64)))
    counts,slices,observed=evaluate(gt,events)
    return dict(counts=counts.tolist(),slices={k:v.tolist() for k,v in slices.items()},ms=timing,mse=mse,events=observed)

def one(d):
    dest=HERE/'scores'/d.parent.name/(d.name+'.json')
    if dest.exists():return
    if not read(d/'complete.json')['available']:write(dest,dict(available=False));return
    gt=read(d/'truth.json');rows={}
    with np.load(d/'obs.npz') as z:
        ts=z['centers'];sharp=z['sharp']
        for l,ms in LEVELS:
            raw=z[f'raw{l}'];intg=z[f'integrated{l}']
            rows[l]={m:branch(intg if m=='integrated' else sharp if m=='sharp' else raw,ts,l,ms,m,gt,sharp)
                     for m in (*ARMS,'sharp','integrated')}
            if d.parent.name=='dev' and d.name=='0001':
                filt=Front('spatial');v=[filt.process(im,t,l,ms) for im,t in zip(raw,ts)]
                control=np.stack([previous.restore_color(q) for q in build(v,l*ms/8)['four_detail']])
                det=Front('detail');a=np.stack([det.process(im,t,l,ms) for im,t in zip(raw,ts)])
                np.testing.assert_array_equal(a,control)
                net=RawCamera();h=net.history.update;pre=[]
                def save(im,dose):
                    out=h(im,dose);pre.append(out.copy());return out
                net.history.update=save
                for im,t in zip(raw,ts):net.process(im,t,l,ms)
                det=Front('prehead');base=np.stack([det.process(im,t,l,ms) for im,t in zip(raw,ts)])
                np.testing.assert_array_equal(pre,base)
    write(dest,dict(available=True,rows=rows));print('score',d.parent.name,d.name,flush=True)
def summary(phase):
    rows={p.stem:read(p)['rows'] for p in (HERE/'scores'/phase).glob('*.json') if read(p)['available']}
    out={}
    for l,_ in LEVELS:
        st={}
        for m in (*ARMS,'sharp','integrated'):
            fields=[(k,d[str(l)][m]) for k,d in rows.items()]
            ind={k:v['counts'] for k,v in fields};tot=np.sum(list(ind.values()),0)
            tm=np.concatenate([v['ms'] for _,v in fields]);mse=np.array([v['mse'] for _,v in fields])
            byworld=[v[1]/v[0] for v in ind.values() if v[0]];sz={}
            for name in fields[0][1]['slices']:
                n,ok=np.sum([v['slices'][name] for _,v in fields],0);sz[name]=[int(n),int(ok)]
            st[m]=dict(macro=float(np.mean(byworld)),pooled=ratios(tot),counts=tot.tolist(),byworld=ind,slices=sz,
                       psnr=float(10*np.log10(255**2/mse.mean())) if mse.mean()>0 else None,raw_to_id_p50_p95=np.quantile(tm.sum(1),[.5,.95]).tolist())
        best=max([m for m in ARMS if m!='cfa' and st[m]['pooled']['false_frames']<=.01],key=lambda m:st[m]['macro'])
        out[l]=dict(methods=st,best=best,headroom_pp=100*(st['sharp']['macro']-st[best]['macro']),gain_pp=100*(st['cfa']['macro']-st[best]['macro']))
    write(HERE/(phase+'-data.json'),out)
if __name__=='__main__':
    phase=sys.argv[1]; cv2.setNumThreads(1);torch.set_num_threads(2)
    for d in sorted((HERE/'captures'/phase).glob('*')):
        while not (d/'complete.json').exists():time.sleep(.4)
        one(d)
    summary(phase)
