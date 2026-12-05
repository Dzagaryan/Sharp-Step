"""Existing progressive six-strip camera; native adaptive shutter and timestamped frozen fusion."""
import sys,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
sys.path.append(str(H.parent/'four-stage-row-ready-live-v1'))
from row_camera import Camera as Rows
from live_camera import Camera as Live,ROW_PHASE,CHANNELS,DIMS
from predictor import Predictor,NAMES
class Camera(Rows):
    def __init__(self,d,route,arm,out):
        self.arm_label=arm
        self.frozen=Predictor(arm)
        self.records={k:[] for k in DIMS}
        super().__init__(d,route,'B-rows',out)
        self.mode=arm[0]
        if self.mode=='A':del self.telemetry

    def prepare(self,i,lock):
        # Native shutter policy, including the actual prior image's brightness receipt.
        Live.prepare(self,i,lock)
        a=self.P[-1];ends=a['c']+ROW_PHASE*self.readout+a['ms']*.0005
        a.update(tile_ends=[float(ends[hi-1]) for _,hi in self.noise.ranges],futures=[],marks=[])

    def issued(self,t,cmd,target):
        super().issued(t,cmd,target)
        for k in NAMES:self.records[k].append(self.buffers[k][-1])

    def receive(self,t,gyro,acc,q,dq,contacts):
        super().receive(t,gyro,acc,q,dq,contacts)
        for k in CHANNELS:
            if self.buffers[k] and self.buffers[k][-1][0]==t:self.records[k].append(self.buffers[k][-1])

    def delay_s(self,key):
        return self.delays[CHANNELS.index(key)]*.001 if key in CHANNELS else 0.

    def snapshot(self,ready,epoch):
        keys=NAMES if self.mode=='A' else DIMS.keys()
        with self.guard:rows={k:list(self.buffers[k])[-95:] for k in keys}
        src={};last={}
        for k,v in rows.items():
            if v:
                ts,hs,items=zip(*v)
                t=np.asarray(ts);h=np.maximum(np.asarray(hs)-self.epoch,t)+self.delay_s(k)
                n=np.searchsorted(h,ready,side='right')
                if n:
                    src[k]=(t[:n],h[:n],np.asarray(items[:n]))
                    last[k]=[float(t[n-1]),float(h[n-1])]
                    continue
            src[k]=(np.empty(0),np.empty(0),np.empty((0,DIMS[k])))
        return self.frozen(ready,epoch,src),last

    def finish(self):
        super().finish()
        out={}
        for k,rows in self.records.items():
            if rows:
                t,callback,value=zip(*rows);t=np.asarray(t);cb=np.asarray(callback)-self.epoch
                out[k+'_t']=t;out[k+'_callback']=cb;out[k+'_h']=np.maximum(t,cb)+self.delay_s(k);out[k+'_v']=np.asarray(value)
        np.savez(self.out/'received.npz',**out)
