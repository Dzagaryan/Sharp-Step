"""Replay measured admission slots, changing only one assigned observation; photons and actuation stay live."""
from pathlib import Path
import importlib.util,json,os,sys,traceback
from unittest.mock import patch
import numpy as np
H=Path(__file__).resolve().parent;SOURCE=H.parent/'north-star-ready-point-prospective-v1'
spec=importlib.util.spec_from_file_location('prospective_acquisition',SOURCE/'native.py');prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
now=prior.m.base.source.now
class Camera(prior.Camera):
    def __init__(self,d,route,arm,out):
        super().__init__(d,route,'ready-affine',out);self.latest_consumer=-1
        events=json.loads((SOURCE/'cases'/(route['clip_id']+'-ready-affine')/'events.json').read_text())
        self.admissions={r['tick']:list(r['released']) for r in events['acts']}
        if arm!='baseline':
            name,dose=arm.split('-');fid=int(name[1:]);ticks=[t for t,fs in self.admissions.items() if fid in fs]
            if ticks:
                assert len(ticks)==1;at=ticks[0];self.admissions[at].remove(fid)
                if dose!='skip':self.admissions.setdefault(at+int(dose[1:]),[]).append(fid)
        for fs in self.admissions.values():fs.sort()
    def steer(self,t,default):
        tick=round(50*t);start=now();released=self.admissions.get(tick,[])
        for f in released:
            assert f in self.jobs and self.P[f]['c']+self.P[f]['ms']/2000<=t+1e-8
            self.jobs[f].result()
        poll=now();i=max((f for f in released if f>self.latest_consumer),default=None)
        rgb=point=begin=end=publish=None
        if i is not None:
            self.latest_consumer=i;rgb,point,begin,end,publish=self.tracked[i];assert publish<=poll
            self.yaw=0. if point['xy'] is None else float(np.clip(-2.4*((point['xy'][0]-self.d['cx_px'])/self.d['wide_fx_px']-self.d['angular_reference_tangent']),-.7,.7))
        self.pending[tick]=(dict(tick=tick,sim=t,poll_host=poll,slot_enter=start,control_start=poll,control_end=now(),selected=i,released=released,retired=[f for f in released if f!=i],point=point,point_start=begin,point_end=end,point_publish=publish,ordinary=self.yaw,yaw=self.yaw,marker=None,features=None,risk=None,trigger=False,active=False),rgb)
        return self.yaw
if __name__=='__main__':
    try:
        with patch.object(prior.m.base.ex,'ROOT',H),patch.object(prior.m.base.ex,'Camera',Camera):prior.m.base.ex.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
