"""Real-time causal replay of six row/ADC tiles on an equal four-core budget."""
import argparse
import ctypes
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp

HERE=Path(__file__).resolve().parent
LIVE=HERE.parent/"four-stage-rates-live-v1"
INSTRUMENT=HERE.parent/"north-star-wide-adc-servo-integration-dev-v1"
sys.path.insert(0,str(INSTRUMENT))
import camera as optics
from adc import converter,display

H,W,S=216,384,8
ROUTES=[f"rates{i:02d}" for i in range(1,5)]
ARMS=("A","B-fast")
IDS=list(range(6,67,6))
METHODS=("legacy","barrier","row_ready")
D=json.loads((LIVE/"design.json").read_text())
KERNEL=ctypes.CDLL(str(LIVE/"row.so")).rows
KERNEL.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*7
KERNEL.restype=None
CLOCK=time.monotonic_ns


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()


def wait_until(ns):
    d=ns-CLOCK()
    if d>0:time.sleep(d/1e9)


class Recording:
    def __init__(self,route,arm):
        self.name=f'{route}-{arm}'
        path=LIVE/'cases'/self.name
        spec=next(c for c in D['clips'] if c['clip_id']==route)
        self.view=optics.make_view(D,spec['scene_seed'])
        self.view.lens[:2]=D['wide_fx_px']
        self.noise=optics.ADC(spec['scene_seed'],1000.,'serial',pin=False)
        self.half=np.array(D['size'])/2.
        with np.load(path/'physics/trajectory.npz') as z:
            self.t=z['time_s']; self.p=z['camera_position_m'][0];self.q=z['camera_orientation_wxyz'][0][:,[1,2,3,0]]
        with np.load(path/'physical-target.npz') as z:
            np.testing.assert_array_equal(self.t,z['time_s']);self.obj=z['measured_xyz']
        self.ev=json.loads((path/'events.json').read_text())['frames']
        with np.load(path/'vision/frames.npz') as z:
            self.raw=z['raw'];self.ts=z['subframe_s'];self.ms=z['ms']
        self.adc=np.load(path/'vision/adc14.npy',mmap_mode='r')
        with np.load(path/'wall-clock.npz') as z:
            np.testing.assert_array_equal(self.t,z['time_s'])
            self.host=z['host_s']-float(z['epoch'])

    def interpolated(self,visible_tick,stamps):
        # Deliberately expose only the array prefix physically delivered at this event.
        lo=max(0,visible_tick-15);sl=slice(lo,visible_tick+1)
        t=self.t[sl]
        assert stamps.min()>=t[0]-1e-10 and stamps.max()<=t[-1]+1e-10
        u=np.clip(stamps,t[0],t[-1])
        p=np.column_stack([np.interp(u,t,v) for v in self.p[sl].T])
        r=Slerp(t,Rotation.from_quat(self.q[sl]))(u).as_matrix()
        xyz=np.column_stack([np.interp(u,t,v) for v in self.obj[sl].T])
        boxes=np.broadcast_to(self.view.boxes,(len(u),3,6)).copy()
        boxes[:,0,:3]=xyz-self.half;boxes[:,0,3:]=xyz+self.half
        return p,r,boxes


class Frame:
    def __init__(self,rec,k,pool,method,clock):
        self.rec,self.k,self.pool,self.method=rec,k,pool,method
        self.src=rec.ts[k];self.ev=rec.ev[k];self.ms=int(rec.ms[k])
        self.linear=np.zeros((H,W,3),'f8');self.adc=np.empty((H,W,3),'u2')
        self.p=np.empty((H*S,3),'f8');self.r=np.empty((H*S,3,3),'f8');self.boxes=np.empty((H*S,3,6),'f8')
        self.launch=[];self.finish=[None]*6;self.adc_done=[None]*6;self.fallback=[None]*6
        self.py_interp_ns=[0]*6
        self.end=self.ev['last_row_end_s'];self.lock=self.ev['lock_s']
        self.dose=1000.*self.ms/8.
        # Center time of the final quadrature point plus half an integration step.
        row_ends=self.src[:,-1]+self.ms/1000/(2*S)
        assert abs(row_ends[-1]-self.end)<1.e-12
        self.ends=[float(row_ends[hi-1]) for _,hi in rec.noise.ranges]
        self.latest=[int(np.searchsorted(rec.t,e-1.e-11)) for e in self.ends]
        if method!='row_ready':self.latest=[self.latest[-1]]*6
        self.gates=[float(rec.t[n]) for n in self.latest]
        if clock=='recorded_guard':
            # Wall snapshot at t is recorded before target read. Its next callback provides a conservative bound.
            self.gates=[max(g,float(rec.host[n+1])) for n,g in zip(self.latest,self.gates)]
        self.origin=None

    def populate(self,n,lo,hi,tick):
        beg=CLOCK();sl=slice(lo*S,hi*S)
        p,r,b=self.rec.interpolated(tick,self.src[lo:hi].ravel())
        self.p[sl]=p;self.r[sl]=r;self.boxes[sl]=b
        self.py_interp_ns[n]+=CLOCK()-beg

    def render(self,n):
        lo,hi=self.rec.noise.ranges[n];v=self.rec.view
        params=(v.lens,self.p,self.r,v.bounds,self.boxes,v.atlas,self.linear)
        KERNEL(lo,hi,H,W,S,v.atlas.shape[1],*(a.ctypes.data for a in params))
        self.linear[lo:hi]/=S
        self.finish[n]=CLOCK()

    def consume(self,n):
        lo,hi=self.rec.noise.ranges[n];rnd,draws=self.rngdata[n]
        linear=self.linear[lo:hi];adc=self.adc[lo:hi]
        f,gamma,fac=converter()
        k=f(linear.ctypes.data,rnd.ctypes.data,draws.ctypes.data,rnd.size,draws.size,
            self.dose,fac.ctypes.data,fac.size,gamma,adc.ctypes.data,None)
        if k<0:
            counts=self.rec.noise.rng(self.k,n,self.ms,1).poisson(self.dose*linear)
            adc[:]=np.rint(np.clip(np.minimum(counts,16383)+rnd,0,16383)).astype('u2')
        self.fallback[n]=int(k<0)
        self.adc_done[n]=CLOCK()

    def whole_tile(self,n):
        self.populate(n,*self.rec.noise.ranges[n],self.latest[n])
        self.render(n);self.consume(n)

    def run(self,start_wall,cpu0):
        self.origin=start_wall
        wall=lambda sim:self.origin+round((sim-self.lock)*1e9)
        rng0=CLOCK();self.rngdata,*_=self.rec.noise.read(self.k,self.ms);rng1=CLOCK()
        if self.method=='legacy':
            wait_until(wall(self.gates[-1]));self.launch.append(CLOCK())
            self.populate(0,0,H,self.latest[-1])
            work=[self.pool.submit(self.render,n) for n in range(6)]
            for w in work:w.result()
            work=[self.pool.submit(self.consume,n) for n in range(6)]
        else:
            work=[]
            for n,g in enumerate(self.gates):
                wait_until(wall(g));now=CLOCK()
                assert now+1>=wall(g)
                self.launch.append(now)
                work.append(self.pool.submit(self.whole_tile,n))
        for w in work:w.result()
        raw,white=display(self.adc);end=CLOCK();cpu=time.process_time_ns()-cpu0
        assert digest(self.linear)==self.ev['linear_sha'],(self.method,self.rec.name,self.k,'linear')
        np.testing.assert_array_equal(self.rec.adc[self.k],self.adc)
        np.testing.assert_array_equal(self.rec.raw[self.k],raw)
        assert white==self.ev['white']
        elapsed=lambda a,b:(a-b)*1e-6
        return dict(frame=self.k,exposure_ms=self.ms,method=self.method,real_wall_after_row_ms=elapsed(end,wall(self.end)),
                    real_wall_after_final_release_ms=elapsed(end,wall(self.gates[-1])),
                    prep_to_raw_ms=elapsed(end,self.origin),total_cpu_ms=cpu/1e6,noise_wall_ms=elapsed(rng1,rng0),
                    row_to_final_release_ms=1000*(self.gates[-1]-self.end),render_done_by_close=sum(x<=wall(self.end) for x in self.finish),
                    adc_done_by_close=sum(x<=wall(self.end) for x in self.adc_done),fallback=sum(self.fallback),
                    gate_relative_close_ms=[1000*(g-self.end) for g in self.gates],start_relative_close_ms=[elapsed(u,wall(self.end)) for u in self.launch],
                    tile_adc_relative_close_ms=[elapsed(u,wall(self.end)) for u in self.adc_done],
                    linear_sha=self.ev['linear_sha'],adc_sha=digest(self.adc),raw_sha=digest(raw))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--clock',choices=['native','recorded_guard'],default='native')
    args=parser.parse_args()
    os.sched_setaffinity(0,{24});cv2.setNumThreads(1)
    pool=optics.bind_pool([25,26,27]);converter()
    for route in ROUTES[:1] if args.smoke else ROUTES:
        for arm in ARMS[:1] if args.smoke else ARMS:
            rec=Recording(route,arm)
            orders=list(itertools.permutations(METHODS));rng=np.random.default_rng(1671+int(route[-1]))
            rows=[]
            for rep in range(1 if args.smoke else 3):
                for idx,k in enumerate(rng.permutation(IDS[:1] if args.smoke else IDS)):
                    order=orders[(idx+2*rep+int(route[-1])+(arm=='A'))%6]
                    for method in order:
                        start_cpu=time.process_time_ns();start_wall=CLOCK()
                        f=Frame(rec,int(k),pool,method,args.clock)
                        setup_cpu=(time.process_time_ns()-start_cpu)/1e6;setup_wall=(CLOCK()-start_wall)/1e6
                        obs=f.run(start_wall,start_cpu);obs['setup_cpu_ms']=setup_cpu;obs['setup_wall_ms']=setup_wall;obs['repeat']=rep
                        rows.append(obs)
            rec.noise.close()
            folder=HERE/('smoke' if args.smoke else args.clock);folder.mkdir(exist_ok=True)
            (folder/(rec.name+'.json')).write_text(json.dumps(rows,separators=(',',':'))+'\n')
            print(rec.name,len(rows),flush=True)
    pool.shutdown()

if __name__=='__main__':main()
