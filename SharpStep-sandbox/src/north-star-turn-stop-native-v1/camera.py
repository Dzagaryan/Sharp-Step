"""Timestamped optical acquisition with precommitted shutters, real tile photon noise, and RGB-only classifier."""
from pathlib import Path
import json
import sys,time
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'north-star-visual-stop-dev-v1'),str(ROOT.parent/'north-star-visual-stop-mixture-v1')]
from optical import StopCamera,FRACTIONS,digest,write,to_uint8
from mixture import MixtureDetector
from photon_restore import filter_rgb


class Shutter:
    """Only the C observer receives a scheduled command."""
    def __init__(self,arm,receiver):
        assert (arm=='C')==(receiver is not None)
        self.arm=arm;self.receiver=receiver;self.packet=None;self.commit=None

    def update(self,t):
        if self.receiver is not None and self.packet is None:self.packet=self.receiver(t)
        if self.commit is None and abs(t-1.195)<1e-9:
            if self.arm=='C':
                assert self.packet is not None
                ms=2 if self.packet['yaw_rad_s']!=0 else 8
            else:ms=2 if self.arm=='S2' else 8
            self.commit=dict(kind='shutter_choice',frame_id=36,sim_s=t,host_monotonic_s=time.monotonic(),exposure_ms=ms,
                             observer_packet=self.packet,precedes_yaw_sim=True)
    def ms(self,i):
        if i!=36:return 8
        if self.commit is None:return None
        return self.commit['exposure_ms']


class TurnCamera(StopCamera):
    def __init__(self,seed,event,out,shutter):
        super().__init__(seed,'stop',event,out)
        self.shutter=shutter
        self.detector=MixtureDetector()

    def sample(self,t,p,q,gyro):
        t=float(t);self.shutter.update(t)
        if self._finished or t<=self._last:raise ValueError('Time reversed')
        self._last=t;self.poses.append((t,np.asarray(p,dtype='f8').copy(),np.asarray(q,dtype='f8').copy()))
        i=len(self.frames)
        if i>=102:return
        ms=self.shutter.ms(i);c=(i+.5)/30
        if ms is None or t<c+ms/2000-1e-10:return
        if i==36:assert self.shutter.commit['sim_s']<1.2 and self.shutter.commit['sim_s']<c-ms/2000
        tt=c+FRACTIONS*ms/1000
        stamps,pos,quat=map(np.asarray,zip(*self.poses))
        assert stamps[0]<=tt[0] and tt[-1]<=stamps[-1]
        pp=np.stack([np.interp(tt,stamps,ax) for ax in pos.T],axis=1)
        rr=Slerp(stamps,Rotation.from_quat(quat[:,[1,2,3,0]]))(tt).as_matrix()
        self.noise.prepare(i,ms)
        linear,flags,area=self._world.acquire(tt,pp,rr)
        raw=self.noise.acquire(linear,i,ms);raw_wall=time.monotonic()
        out=filter_rgb(raw,1000,ms);out_wall=time.monotonic()
        result=self.detector(out);ready=time.monotonic()
        row=dict(frame_id=i,center_s=c,exposure_ms=ms,open_s=c-ms/2000,close_s=c+ms/2000,complete_native_s=t,raw_sha=digest(raw),enhanced_sha=digest(out),
            raw_ready_wall_monotonic_s=raw_wall,enhanced_ready_wall_monotonic_s=out_wall,decision_wall_monotonic_s=ready,**result)
        if self.first_stop is None and row['decision']=='stop':
            keys=('frame_id','center_s','complete_native_s','raw_ready_wall_monotonic_s','enhanced_ready_wall_monotonic_s','decision_wall_monotonic_s')
            self.first_stop={k:row[k] for k in keys}
        self._raw.append(raw);self._enhanced.append(out);self.frames.append(row)
        self._witness.append(dict(frame_id=i,exposure_ms=ms,subframe_s=tt.tolist(),stop_subframes=flags,stop_sample_count=sum(flags),panel_pixels=area,
             visible_stop_subframes=sum(f and n>=64 for f,n in zip(flags,area)),stop_pixel_time_fraction=sum(n for n,f in zip(area,flags) if f)/sum(area) if sum(area) else 0.,
             clean_sha256=digest(to_uint8(linear))))

    def finish(self):
        super().finish()
        path=self.output/'camera.json';v=json.loads(path.read_text());v['exposure_ms_by_frame']=[r['exposure_ms'] for r in self.frames]
        v['exposure_ms']=None;v['hero_shutter']=self.shutter.commit;v['rgb_detector']='mixture';write(path,v)
