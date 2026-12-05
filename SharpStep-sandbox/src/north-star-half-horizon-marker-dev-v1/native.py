"""Половинная поправка из переданного изображения и собственной естественной отметки времени."""
import importlib.util,os,sys,traceback
from pathlib import Path
from unittest.mock import patch
import numpy as np
H=Path(__file__).resolve().parent
SOURCE=H.parent/'north-star-actor-time-marker-native-dev-v1'
sys.path.insert(0,str(SOURCE))
spec=importlib.util.spec_from_file_location('prior_live_marker',SOURCE/'native.py')
source=importlib.util.module_from_spec(spec);spec.loader.exec_module(source)
class Camera(source.Camera):
    def steer(self,t,default):
        yaw=super().steer(t,default)
        k=round(50*t);row,_=self.pending[k];est=row['centroid']
        if est is not None and est['raw'] is not None:
            half=[raw+.5*delta for raw,delta in zip(est['raw'],est['correction'],strict=True)]
            row['half_uv']=half
            if self.branch=='half':
                row['control_uv']=half
                if est['correction'][0]!=0.:
                    self.yaw=float(np.clip(-2.4*((half[0]-self.d['cx_px'])/self.d['wide_fx_px']-self.d['angular_reference_tangent']),-.7,.7))
                    yaw=.25*self.yaw-.525 if row['active'] else self.yaw
        else:row['half_uv']=None
        row.update(ordinary=self.yaw,yaw=yaw,control_end=source.strong.source.now())
        return yaw
if __name__=='__main__':
    try:
        with patch.object(source.strong.native,'ROOT',H),patch.object(source.strong.native,'Camera',Camera):
            source.strong.native.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
