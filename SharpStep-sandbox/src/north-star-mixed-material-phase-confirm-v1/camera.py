"""Streaming physical camera and motor-facing marker loop for the merged instrument."""
import ctypes
import hashlib
import json
from collections import deque
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent
for name in ('moving-target-deadline','moving-target-anticipation','shot-readout','adc14-native','readout-bench','observed-light-pre'):
    sys.path.insert(0,str(RUNS/f'north-star-{name}-dev-v1' if name!='observed-light-pre' else RUNS/'north-star-observed-light-pre-v1'))
sys.path.insert(0,str(RUNS/'north-star-readout-bench-v1'))
from adc import ADC
from optimized import filter_rgb_exact
from tile_noise import bind_pool
from world import World,make_view
from policy import History,marker,probability
from light_policy import choose,observe
sys.path.insert(0,str(RUNS/'north-star-wide-material-freshness-dev-v1'))
from event_override import detect_event,EventOverride
sys.path.insert(0,str(RUNS/'north-star-mixed-material-rgb-dev-v1'))
from mixed import Detector as MixedDetector

from material import MaterialWorld
now=time.monotonic
PHASES=(np.arange(24)+.5)/24-.5
def digest(x):
    return hashlib.sha256(x).hexdigest()
def write(path,data):
    path.write_text(json.dumps(data,separators=(',',':'))+'\n')
class Camera:
    def __init__(self,d,route,arm,out):
        self.d,self.route,self.arm,self.out=d,route,arm,out
        self.phase=d['phases_s'][arm[-1]];self.override=EventOverride();self.pre_roll=None
        self.mixed=MixedDetector(json.loads((RUNS/'north-star-mixed-material-rgb-dev-v1/calibration.json').read_text())['thresholds']) if arm=='M0' else None
        self.noise=ADC(route['scene_seed'],1000,'parallel')
        self.pool=bind_pool([0,2,4,6,12,14]);self.finisher=bind_pool([10])
        self.kernel=ctypes.CDLL(str(RUNS/'north-star-wide-adc-servo-integration-dev-v1/moving.so')).add_group
        self.kernel.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9;self.kernel.restype=None
        self.trained=json.loads((RUNS/'north-star-observed-light-pre-v1/model.json').read_text())
        self.hist=History(commands=arm.startswith('C'));self.telemetry=self.hist.telemetry
        self.model=None
        if arm!='base8':
            key='C' if arm.startswith('C') else 'S'
            with np.load(RUNS/f'north-star-moving-target-anticipation-dev-v1/weights-{key}.npz') as z:self.model={k:z[k] for k in z}
        self.poses=deque(maxlen=16);self.P=[];self.groups=[];self.jobs={};self.observed={}
        self.motor=[];self.act=[];self.cmd=[];self.joint=[];self.rgb=[];self.current=None;self.pending={}
        self.tick=[];self.clock=[];self.world=None;self.epoch=None;self.captured=0
        self.published=0;self.latest=-1;self.yaw=0.;self.last_start=-1000
        self.prepare(0,float(np.floor((.5/30+self.phase-.020)*200+1e-8)/200))
    def prepare(self,i,lock):
        host=now();src=self.observed.get(i-2)
        src=src if src is not None and src['ack_native_s']<=lock+1e-10 and src['available_host']<=host else None
        if self.arm.startswith('L'):
            ms=20 if src is None else choose(self.trained['L'][int(np.searchsorted(self.trained['edges'],src['log_estimate']))])
        else:ms=8
        c=(i+.5)/30+self.phase
        times=c+PHASES*ms/1000
        self.noise.prepare(i,ms)
        self.P.append(dict(i=i,c=c,lock=lock,choose_host=host,ms=ms,times=times,source=None if not self.arm.startswith('L') else src,
                           sum=np.zeros((216,384,3),'f8'),futures=[None]*6,partial=0,levels=[]))
    def strip(self,prior,lo,hi,p,r,boxes,material,buf):
        if prior:prior.result()
        view=self.view;arrays=(view.lens,p,r,view.bounds,boxes,view.atlas,self.changed_atlas,material,buf)
        self.kernel(lo,hi,216,384,len(material),view.atlas.shape[1],*(v.ctypes.data for v in arrays))
    def dispatch(self,a,ts,t):
        ticks=np.array([z[0] for z in self.poses]);pp=np.stack([z[1] for z in self.poses]);qq=np.stack([z[2] for z in self.poses])[:,[1,2,3,0]]
        assert min(ts)>=ticks[0]-1e-10 and max(ts)<=ticks[-1]+1e-10
        u=np.clip(ts,ticks[0],ticks[-1])
        p=np.ascontiguousarray(np.column_stack([np.interp(u,ticks,v) for v in pp.T]))
        r=np.ascontiguousarray(Slerp(ticks,Rotation.from_quat(qq))(u).as_matrix())
        xyz=self.world.positions(ts)
        boxes=np.broadcast_to(self.view.boxes,(len(ts),3,6)).copy()
        boxes[:,0,:3]=xyz-self.half;boxes[:,0,3:]=xyz+self.half
        levels=np.where(ts<self.route['switch_s'],self.route['before'],self.route['after']).tolist()
        a['levels'].extend(levels);first=a['levels'][0];material=np.array([2 if x>first else 4 if x<first else 0 for x in levels],'u1')
        if self.world.change is not None:
            material|=(ts>=self.world.change['native_s']-1e-12).astype('u1')
        start=now();a['futures']=[self.pool.submit(self.strip,f,j*36,(j+1)*36,p,r,boxes,material,a['sum']) for j,f in enumerate(a['futures'])]
        self.groups.append(dict(i=a['i'],first=a['partial'],n=len(ts),native_s=t,host_s=start,first_s=float(ts[0]),last_s=float(ts[-1])))
    def complete(self,a,t):
        for f in a['futures']:f.result()
        rendered=now();levels=a['levels'];ms=a['ms'];i=a['i']
        if min(levels)!=max(levels):a['sum']/=sum(levels)/(24*levels[0])
        linear=a.pop('sum');linear/=24.
        dose=sum(levels)/24*ms/8
        raw=self.noise.capture(linear,i,ms,dose);start=now();white=self.noise.whites[i]
        estimate,green=observe(raw,ms);observed=now()
        rgb=filter_rgb_exact(raw,white*8/ms,ms);filtered=now()
        packet=rgb.tobytes()
        receipt=now()
        return dict(raw=raw,packet=packet,linear=linear,frame=i,center_s=a['c'],exposure_ms=ms,closed_native_s=t,lock_s=a['lock'],
                    choose_host=a['choose_host'],source=a['source'],levels=levels,rendered_host=rendered,post_started=start,
                    observe_host=observed,filter_host=filtered,ready_host=receipt,log_estimate=estimate,green=green,white=white)
    def sample(self,t,pos,q,gyro):
        if self.world is None:
            self.world=MaterialWorld(self.env,self.d,self.route,self.arm);self.view=make_view(self.d,self.route['scene_seed'])
            self.view.lens[:2]=self.d['wide_fx_px'];self.view.atlas[2]=self.world.color
            assert np.array_equal(self.view.basis,np.eye(3)) and np.array_equal(self.view.origin,np.zeros(3))
            self.changed_atlas=self.view.atlas;self.half=np.array(self.d['size'])/2;self.epoch=now()-t
        delay=self.epoch+t-now()
        if delay>0:time.sleep(delay)
        self.tick.append(t);self.clock.append(now());self.world.read_and_advance(t);self.poses.append((t,pos,q))
        if t<0:self.pre_roll=(t,pos.copy(),q.copy())
        if self.world.change is not None and self.changed_atlas is self.view.atlas:
            self.changed_atlas=self.view.atlas.copy();self.changed_atlas[2]=self.world.change['after_rgb']
        i=len(self.P)
        if i<self.d['frames']:
            lock=np.floor(((i+.5)/30+self.phase-.020)*200+1e-8)/200
            if t>=lock-1e-10:self.prepare(i,float(lock))
        i=self.captured
        if i>=self.d['frames'] or i>=len(self.P):return
        a=self.P[i];ts=a['times'];old=a['partial'];n=int(np.searchsorted(ts,t+1e-10))
        if n>old:self.dispatch(a,ts[old:n],t);a['partial']=n
        if n==24 and t>=a['c']+a['ms']/2000-1e-10:
            self.jobs[i]=self.finisher.submit(self.complete,a,t);self.captured+=1
    def steer(self,t,default):
        k=round(t*50);call=now();ready=[]
        while (self.published in self.jobs and self.jobs[self.published].done()
               and t>=(self.published+.5)/30-1e-10 and call>=self.epoch+(self.published+.5)/30):
            self.jobs[self.published].result()
            ready.append(self.published);self.published+=1
        i=ready[-1] if ready else None;target=None;feat=None;risk=None;trigger=False;copied=None
        if i is not None:
            packet=self.jobs[i].result()
            copied=np.frombuffer(packet['packet'],'u1').reshape(216,384,3).copy()
            target=marker(copied)
            if target is not None:
                self.yaw=float(np.clip(-2.4*((target[0]-self.d['cx_px'])/self.d['wide_fx_px']-self.d['angular_reference_tangent']),-.7,.7))
            if self.model is not None:
                fv=self.hist.features(t,target)
                if fv is not None:
                    feat=fv[1 if self.arm.startswith('C') else 0];risk=probability(self.model,feat)
                    if risk>=.5 and k>=self.last_start+30:self.last_start=k;trigger=True
        active=k<self.last_start+15
        yaw=.25*self.yaw-.525 if active else self.yaw
        base_yaw=yaw
        sign_start=now()
        signal=None if copied is None else self.mixed.read(i,copied)['sign'] if self.mixed is not None else detect_event(copied)
        sign_end=now()
        yaw,signal_active=self.override.step(k,i,signal,base_yaw)
        self.pending[k]=(dict(sign_start_host=sign_start,sign_end_host=sign_end,signal_sign=signal,signal_active=signal_active,base_yaw=base_yaw,tick=k,sim=t,poll_host=call,selected=i,released=ready,marker=target,ordinary=self.yaw,yaw=yaw,risk=risk,trigger=trigger,
                          active=active,features=None if feat is None else feat.tolist()),copied)
        return yaw
    def issued(self,t,cmd,target):
        self.current=(now(),cmd.copy(),target.copy())
    def applied(self,t,yaw,raw):
        stamp=now();k=round(t*50);entry,rgb=self.pending[k];issued,body,joint=self.current
        assert abs(yaw-entry['yaw'])<1e-7
        self.hist.issued(t,body,joint)
        self.motor.append(dict(entry,issued_host=issued,applied_host=stamp))
        self.act.append(raw.copy());self.cmd.append(body);self.joint.append(joint)
        if rgb is not None:
            i=entry['selected'];packet=self.jobs[i].result()
            self.rgb.append((i,rgb));self.observed[i]=dict(source=i,ack_native_s=t,ack_host_s=stamp,available_host=now(),log_estimate=packet['log_estimate'],ms=packet['exposure_ms'])
    def finish(self):
        self.finisher.shutdown();self.pool.shutdown();self.noise.close()
        self.world.finish(self.out)
        write(self.out/'material-witness.json',self.world.change)
        pt,pp,pq=self.pre_roll
        np.savez(self.out/'pre-roll.npz',time_s=[pt],camera_position_m=pp[None],camera_orientation_wxyz=pq[None])
        v=self.out/'vision';v.mkdir(exist_ok=True)
        assert len(self.jobs)==72 and len(self.motor)==124
        frames=[self.jobs[i].result() for i in range(72)]
        raw=np.stack([x.pop('raw') for x in frames]);enh=np.stack([np.frombuffer(x.pop('packet'),'u1').reshape(216,384,3) for x in frames])
        for x in frames:x['linear_sha']=digest(x.pop('linear'));x['noise']=self.noise.records[x['frame']]
        np.save(v/'adc14.npy',np.stack([self.noise.adc_cache[i] for i in range(72)]))
        np.savez(v/'frames.npz',raw=raw,enhanced=enh,ms=[a['ms'] for a in self.P],subframe_s=np.stack([a['times'] for a in self.P]),centers_s=[a['c'] for a in self.P],common_centers_s=(np.arange(72)+.5)/30)
        np.savez(v/'motor-rgb.npz',frame_id=[i for i,x in self.rgb],rgb=np.stack([x for i,x in self.rgb]))
        np.savez(self.out/'actors.npz',time_s=[e['sim'] for e in self.motor],raw_actor=np.stack(self.act),joint_target=np.stack(self.joint),body_request=np.stack(self.cmd))
        np.savez(self.out/'wall-clock.npz',time_s=self.tick,host_s=self.clock,epoch=self.epoch)
        write(self.out/'events.json',dict(frames=frames,acts=self.motor,groups=self.groups))
