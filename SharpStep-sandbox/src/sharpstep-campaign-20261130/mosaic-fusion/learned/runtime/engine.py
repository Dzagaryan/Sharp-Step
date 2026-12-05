"""Incremental, reference-weight CPU runner for the four-frame RGB head."""
from pathlib import Path
import sys,ctypes,time,os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
HERE=Path(__file__).resolve().parent
LEARN=HERE.parent
COMMON=LEARN.parent/'runtime'
sys.path.insert(0,str(LEARN))
from scorer import Residual,estimate as visual
from fast_simple import Detail
sys.path.insert(0,str(COMMON))
import camera as ca
import cv2,numpy as np,torch
from torch import nn
import torch.nn.functional as F

LIB=ctypes.CDLL(str(HERE/'feature.so'));P=ctypes.c_void_p
for name,args in {'seven':[P]*5,'pack':[P]*7+[ctypes.c_int,P],'emit':[P]*3,'fused_field':[P]*10,'finish_field':[P]*4}.items():
    method=getattr(LIB,name);method.argtypes=args;method.restype=None
H,W=ca.H,ca.W
LUT=np.arange(256,dtype='f4')/255.-.5
LEVELS={50:20,200:12,1000:8}

class Head(nn.Module):
    def __init__(self,source,light,short):
        super().__init__()
        n=(7 if short else 28)*4
        self.entry=nn.Conv2d(n,24,1)
        w=source.entry.weight.detach().flatten(1)
        level=torch.tensor([np.log2(light/200)/3,(LEVELS[light]-12)/8],dtype=torch.float32)
        with torch.no_grad():
            self.entry.weight.copy_(source.entry.weight[:,:n])
            self.entry.bias.copy_(source.entry.bias+w[:,112:]@level+(-.5)*w[:,n:112].sum(1))
        self.local=source.local;self.output=source.output
    def forward(self,x):
        h=F.leaky_relu(self.entry(x),.1)
        return self.output(h+self.local(h))

def field(entry,pair,guide,inv):
    forward,back,qf,qb=pair
    out=np.empty((H,W,7),'u1')
    diff=np.empty((H,W),'f4');fb2=np.empty_like(diff);disp=back-ca.GRID
    LIB.fused_field(*ca.ptr(*qf,entry.direct,entry.guide,guide,disp,forward,diff,fb2,out))
    smooth=cv2.blur(diff,(5,5))
    LIB.finish_field(*ca.ptr(smooth,fb2,inv,out))
    return out

@dataclass
class Entry:
    direct: np.ndarray
    guide: np.ndarray
    gray: np.ndarray
    pairs: list

class Engine:
    def __init__(self,arm='rgb',threads=2,workers=4,pin=False,cores=None):
        if arm not in ('base','base_refit','rgb','detail_planes'):raise ValueError(arm)
        self.arm=arm
        if pin:
            ids=list(cores);compute=ids[:threads];geo=ids[threads:] or ids
            for tid in Path('/proc/self/task').iterdir():
                try:os.sched_setaffinity(int(tid.name),compute)
                except ProcessLookupError:pass
            self.pool=ThreadPoolExecutor(workers,initializer=lambda:os.sched_setaffinity(0,geo))
        else:self.pool=ThreadPoolExecutor(workers)
        torch.set_num_threads(threads);cv2.setNumThreads(1)
        self.base=torch.jit.load(str(ca.CFA/'raw_camera/weights.pt'),map_location='cpu').eval()
        self.heads={};self.levels={l:torch.tensor([[np.log2(l/200)/3,(ms-12)/8]],dtype=torch.float32) for l,ms in LEVELS.items()}
        if arm in ('rgb','base_refit'):
            m=Residual().eval();m.load_state_dict(torch.load(LEARN/'models'/(arm+'.pt'),weights_only=True,map_location='cpu'))
            for light in LEVELS:
                self.heads[light]=Head(m,light,arm=='base_refit').eval().to(memory_format=torch.channels_last)
        self.reset()
    def close(self):self.pool.shutdown(wait=True)
    def reset(self):
        self.prev=deque(maxlen=3);self.history=ca.History();self.simple=Detail();self.setting=None;self.frame=None
    def geometry(self,guide,gray,dose):
        old=self.prev[0]
        fwd=self.pool.submit(visual,gray,old.gray,None)
        back=visual(old.gray,gray,None)
        pairs=ca.compose(old,fwd.result(),back,3)
        inv=np.empty((H,W),'f4');ca.LIB.tolerance(guide.ctypes.data,dose,inv.ctypes.data)
        fields=[self.pool.submit(field,entry,pair,guide,inv) for entry,pair in zip(self.prev,pairs)]
        return pairs,[t.result() for t in fields]
    @torch.inference_mode()
    def process(self,payload,frame,light,ms,publish,fmt='u16le'):
        if (light,ms) not in ca.SETTINGS:raise ValueError('unsupported light or shutter')
        if self.setting and self.setting!=(light,ms):raise ValueError('reset on exposure setting change')
        if self.frame is not None:
            if frame<=self.frame:raise ValueError('frame IDs must increase')
            if frame!=self.frame+1:self.reset()
        self.setting=(light,ms);self.frame=frame
        t0=time.perf_counter_ns();raw=ca.unpack(payload,fmt,128,3968)
        if self.arm=='detail_planes':
            out=self.simple.update(raw,light,ms);publish(frame,'base',out);return {}
        guide=ca.to8(ca.mhc(ca.filter_planes(raw,light,ms)));gray=cv2.cvtColor(guide,cv2.COLOR_RGB2GRAY)
        tic=time.perf_counter_ns();geometry=self.pool.submit(self.geometry,guide,gray,light*ms/8) if self.prev and self.arm=='rgb' else None
        direct=ca.to8(ca.mhc(raw));prior=self.history.update(guide,light*ms/8)
        x=torch.from_numpy(np.concatenate((direct,guide,prior),2)).permute(2,0,1)[None].to(torch.float32,memory_format=torch.channels_last)
        y=self.base(x,x[:,6:9],self.levels[light])[0];base=y.mul(255).round().clamp(0,255).byte().permute(1,2,0).contiguous().numpy()
        bready=time.perf_counter_ns()
        if self.arm in ('base','rgb'):publish(frame,'base',base)
        if self.arm=='base':return {}
        pairs,past=geometry.result() if geometry else ([],[])
        gready=time.perf_counter_ns();nchan=7 if self.arm=='base_refit' else 28
        packed=np.empty((H//2,W//2,nchan*4),'f4')
        args=[a.ctypes.data for a in past]+[None]*(3-len(past))
        LIB.pack(*ca.ptr(base,raw,direct),*args,LUT.ctypes.data,nchan,packed.ctypes.data)
        inp=torch.from_numpy(packed).permute(2,0,1)[None]
        hstart=time.perf_counter_ns();out=self.heads[light](inp)[0].permute(1,2,0).contiguous().numpy()
        ready=time.perf_counter_ns();final=np.empty_like(base);LIB.emit(*ca.ptr(base,out,final))
        publish(frame,'candidate' if self.arm=='rgb' else 'base',final)
        if self.arm=='rgb':self.prev.appendleft(Entry(direct,guide,gray,pairs))
        t=time.perf_counter_ns()
        return dict(prepare_to_guide_ms=(tic-t0)/1e6,base_ms=(bready-tic)/1e6,afterbase_wait_and_publish_ms=(gready-bready)/1e6,pack_ms=(hstart-gready)/1e6,head_ms=(ready-hstart)/1e6,emit_and_publish_ms=(t-ready)/1e6)
