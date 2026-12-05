"""Новая физическая развилка над полными сенсорами и одной собственной кинематической политикой."""
from bisect import bisect_left
import importlib.util,os,sys,traceback
from unittest.mock import patch
import numpy as np
from common_clock import ROOT,SOURCE,PRIOR,read,src
sys.path.insert(0,str(SOURCE.parent/'north-star-actor-time-marker-native-dev-v1'))
from centroid import CentroidVelocity
spec=importlib.util.spec_from_file_location('frozen_single_rgb_fork',PRIOR/'native.py')
fork=importlib.util.module_from_spec(spec);spec.loader.exec_module(fork)
class Camera(fork.ForkCamera):
    def __init__(self,d,route,arm,out):
        super().__init__(d,route,arm,out)
        self.policy,self.branch=arm.split('-')
        baseline=src(route['clip_id'],self.policy)
        self.reference_poll=[r['poll_host'] for r in read(baseline/'events.json')['acts']]
        with np.load(baseline/'wall-clock.npz') as w:
            self.reference_t=w['time_s'].tolist();self.reference_host=w['host_s'].tolist()
        self.estimator=CentroidVelocity()
    def center_time(self,c):
        j=bisect_left(self.reference_t,c)
        left,right=self.reference_t[j-1:j+1];a,b=self.reference_host[j-1:j+1]
        return a+(c-left)/(right-left)*(b-a)
    def steer(self,t,default):
        yaw=super().steer(t,default)
        k=round(t*50);row,_=self.pending[k];i=row['selected']
        row.update(source_ordinary=self.yaw,source_yaw=yaw,centroid=None,control_uv=None)
        if i is not None:
            est=self.estimator.step(i,row['marker'],self.center_time(self.P[i]['c']),self.reference_poll[k])
            row['centroid']=est
            assert self.policy=='half'
            half=None if est['raw'] is None else [v+.5*x for v,x in zip(est['raw'],est['correction'],strict=True)]
            if est['correction'][0]!=0.:
                u=half[0]
                self.yaw=float(np.clip(-2.4*((u-self.d['cx_px'])/self.d['wide_fx_px']-self.d['angular_reference_tangent']),-.7,.7))
                yaw=.25*self.yaw-.525 if row['active'] and not row['suppressed'] else self.yaw
            row['control_uv']=half
        row['half_uv']=row['control_uv']
        row.update(ordinary=self.yaw,yaw=yaw,control_end=fork.engine.now())
        return yaw
if __name__=='__main__':
    try:
        with patch.object(fork.strong.native,'ROOT',ROOT),patch.object(fork.strong.native,'Camera',Camera):
            fork.strong.native.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
