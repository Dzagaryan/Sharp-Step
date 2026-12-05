"""Неизменный живой тракт. После последнего мотора геометрический свидетель для любой грани."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
H=Path(__file__).resolve().parent
prev=H.parent/'north-star-affine-ready-notify-dev-v1'
spec=importlib.util.spec_from_file_location('locked_ready_consumer',prev/'native.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Camera(m.Camera):
    def finish(self):
        super().finish()
        a=next((v for v in self.motor if v['point'] and v['point']['mode']=='assigned'),None)
        doc=dict(measured_after_last_motor=True,assigned=a is not None)
        if a is not None:
            from ray import Ray
            fid=a['selected'];t=(fid+.5)/30;xy=a['point']['xy'];geom=Ray(self.d,self.route,self.out)
            mat=geom.anchor(t,xy);p,r=geom.paint(t)
            u=r@np.array([1.,(self.d['cx_px']-xy[0])/self.d['wide_fx_px'],(self.d['cy_px']-xy[1])/self.d['wide_fx_px']]);u/=np.linalg.norm(u)
            def cast(start,dist):
                hit=self.world.query.raycast_closest(tuple(start),tuple(u),dist);ok=bool(hit['hit'])
                return dict(hit=ok,path=str(hit.get('collision','')),hit_xyz=[float(v) for v in hit['position']] if ok else None,ray_origin=start.tolist(),direction=u.tolist(),distance_m=float(hit['distance']) if ok else None)
            doc.update(frame_id=fid,xy=xy,optical_material=mat['material'],ray=cast(p,30.))
            if mat.get('exact_valid'):doc['local']=cast(np.array(mat['exact_xyz'])-.05*u,.1)
        (self.out/'assigned-ray-witness.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':
    try:
        with patch.object(m.base.ex,'ROOT',H),patch.object(m.base.ex,'Camera',Camera):m.base.ex.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
