"""Full immutable image release and native motor selection, with separately timestamped work."""
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/'north-star-point-time-native-confirm-v1'
sys.path.insert(0,str(PREVIOUS))
spec = importlib.util.spec_from_file_location('time_camera', PREVIOUS/'native.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
source = old.m.m.base.source
now = source.now
bands = ctypes.CDLL(str(HERE/'native_bands.so')).camera_bands
bands.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_float,ctypes.c_float]
bands.restype = ctypes.c_int


class Camera(old.Camera):
    def __init__(self, design, route, arm, out):
        filtering, schedule, mode = arm.split('-')
        super().__init__(design,route,'ready-'+mode,out)
        self.filtering = filtering
        self.schedule = schedule
        self.images = {}
        self.point_ready = {}
        self.completed_work = {}

    def locate(self, i, packet):
        read_start=now()
        copied=np.frombuffer(packet,'u1').reshape(216,384,3).copy()
        start=now()
        point=self.point.eat(i,copied)
        end=now()
        worker=dict(read_start=read_start,start=start,end=end,published=now(),point=point)
        return copied,worker

    def complete(self, exposure, t):
        for f in exposure['futures']:
            f.result()
        rendered=now()
        i,ms,levels=exposure['i'],exposure['ms'],exposure['levels']
        linear=exposure.pop('sum')
        if min(levels)!=max(levels):
            linear/=sum(levels)/(24*levels[0])
        linear/=24.
        dose=sum(levels)/24*ms/8
        raw=self.noise.capture(linear,i,ms,dose)
        start=now()
        white=self.noise.whites[i]
        if self.filtering=='serial':
            estimate,green=source.observe(raw,ms)
            observed=now()
            rgb=source.filter_rgb_exact(raw,white*8/ms,ms)
        else:
            rgb=np.empty_like(raw)
            shot=255./white
            assert bands(raw.ctypes.data,rgb.ctypes.data,shot,9.*shot**2)==0
        filtered=now()
        packet=rgb.tobytes()
        meta=dict(raw=raw,packet=packet,linear=linear,frame=i,center_s=exposure['c'],
                  exposure_ms=ms,closed_native_s=t,lock_s=exposure['lock'],choose_host=exposure['choose_host'],
                  source=exposure['source'],levels=levels,rendered_host=rendered,post_started=start,
                  filter_host=filtered,white=white,worker=None)
        # Dict insertion publishes the actual immutable bytes before any consumer may use them.
        self.images[i]=(now(),meta)
        meta['ready_host']=self.images[i][0]
        if self.schedule=='ready':
            copied,worker=self.locate(i,packet)
            meta['worker']=worker
            self.point_ready[i]=(worker['published'],copied,worker)
        if self.filtering=='band':
            estimate,green=source.observe(raw,ms)
            observed=now()
        meta.update(log_estimate=estimate,green=green,observe_host=observed)
        self.completed_work[i]=(observed,estimate)
        return meta

    def steer(self,t,default):
        k=round(t*50)
        cutoff=now()
        available=self.images if self.schedule=='poll' else self.point_ready
        released=[]
        while self.published in available and available[self.published][0]<=cutoff:
            released.append(self.published)
            self.published+=1
        i=released[-1] if released else None
        copied=worker=raw_xy=control=None
        last_sensor=last_cmd=None
        if i is not None:
            image_time,meta=self.images[i]
            if self.schedule=='poll':
                copied,worker=self.locate(i,meta['packet'])
                meta['worker']=worker
            else:
                _,copied,worker=self.point_ready[i]
            raw_xy=worker['point']['xy']
        start=now()
        if i is not None:
            if raw_xy is None:
                self.yaw=0.
            else:
                prior=self.previous_xy if self.previous_id+1==i else None
                c=(i+.5)/30
                if self.mode=='GI':
                    control=old.measured('GI',raw_xy,prior,c,t,self.sensor_fifo,(),cutoff)
                    last_sensor=next((s[0] for s in reversed(self.sensor_fifo) if s[0]<=t+1e-12 and s[1]<=cutoff),None)
                else:
                    assert self.mode=='C'
                    control=old.command_only(raw_xy,c,t,self.command_fifo,cutoff)
                    last_cmd=next((s[0] for s in reversed(self.command_fifo) if s[0]<=t+1e-12 and s[1]<cutoff),None)
                self.yaw=float(np.clip(-2.4*((control[0]-self.d['cx_px'])/self.d['wide_fx_px']-self.d['angular_reference_tangent']),-.7,.7))
            self.previous_id,self.previous_xy=i,raw_xy
        end=now()
        act=dict(tick=k,sim=t,poll_host=cutoff,control_start=cutoff,control_end=end,
                 predict_start=start,predict_end=end,selected=i,released=released,retired=released[:-1],
                 point=None if worker is None else worker['point'],point_start=None if worker is None else worker['start'],
                 point_end=None if worker is None else worker['end'],point_publish=None if worker is None else worker['published'],
                 image_publish=None if i is None else self.images[i][0],last_sensor_native=last_sensor,
                 last_command_native=last_cmd,control_xy=control,ordinary=self.yaw,yaw=self.yaw,
                 marker=None,features=None,risk=None,trigger=False,active=False)
        self.pending[k]=act,copied
        return self.yaw

    def applied(self,t,yaw,raw):
        stamp=now()
        k=round(t*50)
        entry,rgb=self.pending[k]
        issued,body,joint=self.current
        assert abs(yaw-entry['yaw'])<1e-7
        self.hist.issued(t,body,joint)
        self.motor.append(dict(entry,issued_host=issued,applied_host=stamp))
        self.act.append(raw.copy())
        self.cmd.append(body)
        self.joint.append(joint)
        self.command_log.append((t,now(),body.copy()))
        self.command_fifo.append(self.command_log[-1])
        if rgb is not None:
            i=entry['selected']
            self.rgb.append((i,rgb))
            # Fixed GS8 uses no light observation to select its exposure.
            if i in self.completed_work:
                when,estimate=self.completed_work[i]
                self.observed[i]=dict(source=i,ack_native_s=t,ack_host_s=stamp,
                                      available_host=max(now(),when),log_estimate=estimate,ms=8)


if __name__=='__main__':
    try:
        with patch.object(old.m.m.base.ex,'ROOT',HERE),patch.object(old.m.m.base.ex,'Camera',Camera):
            old.m.m.base.ex.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
