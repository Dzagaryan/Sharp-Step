"""Run the frozen RSfull and change only the ordinary feedback coordinate."""
import importlib.util
import os
import sys
import traceback
from bisect import bisect_left
from pathlib import Path
from unittest.mock import patch
import numpy as np
from centroid import CentroidVelocity
H=Path(__file__).resolve().parent
F=H.parent/'north-star-native-full-proprioception-dev-v1'
sys.path.insert(0,str(F))
spec=importlib.util.spec_from_file_location('strong_rsfull_native',F/'native.py')
strong=importlib.util.module_from_spec(spec)
spec.loader.exec_module(strong)

class Camera(strong.Camera):
    def __init__(self,d,route,arm,out):
        super().__init__(d,route,'RSfull',out)
        self.branch=arm
        self.velocity=CentroidVelocity()

    def observed_center(self,c):
        high=bisect_left(self.tick,c)
        if high==0 or high==len(self.tick):return None
        l,r=self.tick[high-1],self.tick[high]
        return self.clock[high-1]+(c-l)/(r-l)*(self.clock[high]-self.clock[high-1])

    def steer(self,t,default):
        yaw=super().steer(t,default)
        k=round(t*50)
        row,_=self.pending[k]
        i=row['selected']
        row['source_ordinary']=self.yaw
        row['source_yaw']=yaw
        if i is not None:
            center=self.observed_center(self.P[i]['c'])
            est=self.velocity.step(i,row['marker'],center,row['poll_host'])
            row['centroid']=est
            if self.branch=='linear' and est['correction'][0]!=0.:
                u=est['predicted'][0]
                self.yaw=float(np.clip(-2.4*((u-self.d['cx_px'])/self.d['wide_fx_px']-self.d['angular_reference_tangent']),-.7,.7))
                yaw=.25*self.yaw-.525 if row['active'] else self.yaw
            selected=est['predicted'] if self.branch=='linear' else est['raw']
            row['control_uv']=selected
        else:
            row['centroid']=None
            row['control_uv']=None
        row.update(ordinary=self.yaw,yaw=yaw,control_end=strong.source.now())
        return yaw

if __name__=='__main__':
    try:
        with patch.object(strong.native,'ROOT',H),patch.object(strong.native,'Camera',Camera):
            strong.native.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
