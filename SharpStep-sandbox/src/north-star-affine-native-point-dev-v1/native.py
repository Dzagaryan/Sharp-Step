"""Реальный потребитель RGB изменяет команду на 50-Гц опросе привода."""
import importlib.util,json,os,sys,traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
from point import Consumer
H=Path(__file__).resolve().parent
BASE=H.parent/'north-star-wide-adc-servo-integration-dev-v1'
sys.path.insert(0,str(BASE))
import camera as source
spec=importlib.util.spec_from_file_location('frozen_native_acquisition',BASE/'native.py')
ex=importlib.util.module_from_spec(spec);spec.loader.exec_module(ex)
class Camera(source.Camera):
    def __init__(self,d,route,arm,out):
        super().__init__(d,route,'base8',out)
        self.point=Consumer(arm=='affine');self.output_arm=arm;self.rail_rays=[]
    def sample(self,t,pos,q,gyro):
        super().sample(t,pos,q,gyro)
        if not self.rail_rays:
            # Independent material witness, queried by the world/recorder only; no information passed to Consumer.
            for x in (1.,2.):
                hit=self.world.query.raycast_closest((x,0.,.22),(0.,-1.,0.),.8)
                self.rail_rays.append(dict(x=x,hit=bool(hit['hit']),path=str(hit.get('collision','')),distance=float(hit['distance']) if hit['hit'] else None))
    def steer(self,t,default):
        k=round(t*50);poll=source.now();ready=[]
        while self.published in self.jobs and self.jobs[self.published].done():
            self.jobs[self.published].result();ready.append(self.published);self.published+=1
        i=ready[-1] if ready else None;point=None;copied=None;started=None;ended=None
        if i is not None:
            packet=self.jobs[i].result()
            copied=np.frombuffer(packet['packet'],'u1').reshape(216,384,3).copy()
            started=source.now();point=self.point.eat(i,copied);ended=source.now()
            if point['xy'] is None:self.yaw=0.
            else:self.yaw=float(np.clip(-2.4*((point['xy'][0]-self.d['cx_px'])/self.d['wide_fx_px']-self.d['angular_reference_tangent']),-.7,.7))
        self.pending[k]=(dict(tick=k,sim=t,poll_host=poll,control_start=poll,control_end=source.now(),selected=i,released=ready,retired=[v for v in ready if v!=i],point=point,point_start=started,point_end=ended,ordinary=self.yaw,yaw=self.yaw,marker=None,features=None,risk=None,trigger=False,active=False),copied)
        return self.yaw
    def finish(self):
        super().finish();(self.out/'static-rail-witness.json').write_text(json.dumps(self.rail_rays,indent=2)+'\n')
if __name__=='__main__':
    try:
        with patch.object(ex,'ROOT',H),patch.object(ex,'Camera',Camera):ex.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
