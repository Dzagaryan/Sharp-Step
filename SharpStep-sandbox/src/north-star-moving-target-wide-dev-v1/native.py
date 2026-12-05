"""Исходный физический контроллер цели с калиброванной широкой оптикой."""
import json
import os
import sys
import traceback
from pathlib import Path
from importlib import util

import numpy as np

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'north-star-moving-target-deadline-dev-v1'
sys.path.insert(0,str(OLD))
spec=util.spec_from_file_location('moving_world_session',OLD/'native.py')
base=util.module_from_spec(spec)
spec.loader.exec_module(base)
import photon_servo
import visual_servo
import stream_restore_gs
import render

d=json.loads((ROOT/'design.json').read_text())
# Другим экспериментам/процессам эта локальная калибровка недоступна.
f0=d['original_fx_px']
f=d['wide_fx_px']
for m in (render,photon_servo,visual_servo,stream_restore_gs):
    assert m.FX==f0
    m.FX=f


def canonical_yaw(u):
    canonical=d['cx_px']+(u-d['cx_px'])*f0/f
    return float(np.clip(-2.4*(canonical-d['old_reference_u'])/f0,-.7,.7))


base.base.helper.target_yaw=canonical_yaw
base.ROOT=ROOT
old_finish=base.Camera.finish
def finish(self):
    assert np.array_equal(self.view.lens,[f,f,d['cx_px'],d['cy_px']])
    xy=self.photo.decoder.points
    assert np.isclose(xy[0,0,1]/xy[0,0,0],d['cx_px']/f)
    i=list(range(len(self.frames)))
    np.savez(self.out/'optical-state.npz',
             lens=self.view.lens,pose=np.stack([self.photo.plan[j]['pose'] for j in i]),
             exposure_ms=[self.photo.plan[j]['exposure_ms'] for j in i],
             selection=[self.photo.plan[j]['selection'] for j in i])
    old_finish(self)
base.Camera.finish=finish

if __name__=='__main__':
    try:base.main(*sys.argv[1:])
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)
