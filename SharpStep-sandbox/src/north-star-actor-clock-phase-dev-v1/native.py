"""Move all physical camera events and the corresponding observer clock relative to unchanged PhysX/actor."""
import importlib.util,sys,os,traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'north-star-actor-time-marker-native-dev-v1'
sys.path.insert(0,str(OLD))
spec=importlib.util.spec_from_file_location('base_marker_velocity',OLD/'native.py')
marker=importlib.util.module_from_spec(spec);spec.loader.exec_module(marker)
source=marker.strong.source
class Camera(marker.Camera):
    def __init__(self,d,route,arm,out):
        self.phase=d['phase_seconds'][arm[-1]]
        super().__init__(d,route,arm[:-1],out)
    def center(self,i):
        return (i+.5)/30+self.phase
    def lock(self,i):
        return np.floor((self.center(i)-.020)*200+1e-8)/200
    def prepare(self,i,lock):
        # For a delayed first frame, its real preparation callback comes inside physics.
        if i==0 and lock<self.lock(0)-1e-10:return
        super().prepare(i,lock)
        plan=self.P[-1];assert plan['ms']==8 and abs(plan['lock']-self.lock(i))<1e-10
        plan['c']=self.center(i);plan['times']=plan['c']+source.PHASES*plan['ms']/1000
    def sample(self,t,pos,q,gyro):
        if self.world is None:
            self.world=source.World(self.env,self.d,self.route,self.arm)
            self.view=source.make_view(self.d,self.route['scene_seed']);self.view.lens[:2]=self.d['wide_fx_px'];self.view.atlas[2]=self.world.color
            assert np.array_equal(self.view.basis,np.eye(3)) and np.array_equal(self.view.origin,np.zeros(3))
            self.half=np.array(self.d['size'])/2;self.epoch=source.now()-t
        delay=self.epoch+t-source.now()
        if delay>0:source.time.sleep(delay)
        self.tick.append(t);self.clock.append(source.now());self.world.read_and_advance(t);self.poses.append((t,pos,q))
        i=len(self.P)
        if i<self.d['frames'] and t>=self.lock(i)-1e-10:self.prepare(i,float(self.lock(i)))
        i=self.captured
        if i>=self.d['frames'] or i>=len(self.P):return
        a=self.P[i];ts=a['times'];old=a['partial'];n=int(np.searchsorted(ts,t+1e-10))
        if n>old:self.dispatch(a,ts[old:n],t);a['partial']=n
        if n==24 and t>=a['c']+a['ms']/2000-1e-10:
            self.jobs[i]=self.finisher.submit(self.complete,a,t);self.captured+=1
if __name__=='__main__':
    try:
        with patch.object(marker.strong.native,'ROOT',HERE),patch.object(marker.strong.native,'Camera',Camera):
            marker.strong.native.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
