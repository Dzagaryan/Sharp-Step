"""Одна и та же задача на двух моментах обработки в одной физической камере."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch
import numpy as np

H=Path(__file__).resolve().parent
PRIOR=H.parent/'north-star-affine-native-point-dev-v1'
sys.path.insert(0,str(PRIOR))
spec=importlib.util.spec_from_file_location('original_motor_point',PRIOR/'native.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
now=base.source.now

class Camera(base.Camera):
    def __init__(self,d,route,arm,out):
        self.schedule,tracker=arm.split('-')
        super().__init__(d,route,tracker,out)
        self.tracked={}

    def complete(self,exposure,t):
        packet=super().complete(exposure,t)
        if self.schedule=='ready':
            i=packet['frame']
            read_start=now()
            rgb=np.frombuffer(packet['packet'],'u1').reshape(216,384,3).copy()
            start=now()
            point=self.point.eat(i,rgb)
            end=now()
            assert os.sched_getaffinity(0)=={10}
            publish=now()
            self.tracked[i]=(rgb,point,start,end,publish)
            packet['worker']=dict(read_start=read_start,start=start,end=end,published=publish,point=point)
        return packet

    def steer(self,t,default):
        if self.schedule=='poll':
            return super().steer(t,default)
        tick=round(t*50);poll=now();released=[]
        while self.published in self.jobs and self.jobs[self.published].done():
            # Completed future is the synchronization barrier for the immutable observation.
            self.jobs[self.published].result()
            if self.tracked[self.published][4]>poll:break
            released.append(self.published);self.published+=1
        selected=released[-1] if released else None
        rgb=point=start=end=publish=None
        if selected is not None:
            rgb,point,start,end,publish=self.tracked[selected]
            self.yaw=0. if point['xy'] is None else float(np.clip(-2.4*((point['xy'][0]-self.d['cx_px'])/self.d['wide_fx_px']-self.d['angular_reference_tangent']),-.7,.7))
        self.pending[tick]=(dict(tick=tick,sim=t,poll_host=poll,control_start=poll,control_end=now(),selected=selected,released=released,retired=released[:-1],point=point,point_start=start,point_end=end,point_publish=publish,ordinary=self.yaw,yaw=self.yaw,marker=None,features=None,risk=None,trigger=False,active=False),rgb)
        return self.yaw

if __name__=='__main__':
    try:
        with patch.object(base.ex,'ROOT',H),patch.object(base.ex,'Camera',Camera):base.ex.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
