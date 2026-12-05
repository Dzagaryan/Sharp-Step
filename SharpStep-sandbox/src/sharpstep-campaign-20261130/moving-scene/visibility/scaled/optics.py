"""Only the solver grid changes. Warp, correction and RGB stay at native resolution."""
from pathlib import Path
import importlib.util
import sys
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
VIS = HERE.parent
sys.path.insert(0,str(VIS))
spec = importlib.util.spec_from_file_location('registered_visibility_score',VIS/'score.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
import flow
from fuse import GRID,warp


def scaled(current,older,prior,method):
    reference = warp(older,prior)
    return native_map(current,reference,prior,float(method.split('_')[1]))


def native_map(current,reference,prior,ratio):
    size = (round(current.shape[1]*ratio),round(current.shape[0]*ratio))
    left = cv2.resize(current,size,interpolation=cv2.INTER_AREA)
    right = cv2.resize(reference,size,interpolation=cv2.INTER_AREA)
    f = cv2.calcOpticalFlowFarneback(left,right,None,.5,4,15,3,5,1.2,0)
    full_size = (current.shape[1],current.shape[0])
    f = cv2.resize(f,full_size,interpolation=cv2.INTER_LINEAR)
    f *= np.array([full_size[0]/size[0],full_size[1]/size[1]],dtype='f4')
    coords = GRID+f
    return coords+warp(prior-GRID,coords)


def scored(case,start,source,captures,net,selection):
    with np.load(source/'motion'/f'{case}.npz') as ar:
        sensors = study.main.dev.bank.reference.sensors(ar)
    with np.load(captures/case/f'{start}.npz') as ar:
        clock,pos,rot = ar['centers'],ar['pos'],ar['rot']
        gt,depth,ids = ar['sharp_1'],ar['depth_1'],ar['ids_1']
        panel = ids==5
        tracking = study.main.field_tracks(gt,depth,ids,pos,rot,clock,ar['world_displacement_direction'],ar['rates'][1],True)
        anchors,count,n = tracking
        results = {}
        for light,ms in ((50,20),(1000,8)):
            raw = study.main.to8(study.main.iv.corrected(ar[f'raw_1_{light}']))
            _,aware = study.main.stream(raw,light,ms)
            base = study.main.dev.ev.output(net,aware,light,ms,'video')
            guide,direct = aware[...,3:6].copy(),aware[...,:3].copy()
            methods = {}
            for mode in selection:
                maps,_ = flow.maps_and_risk(guide,clock,sensors,light,ms,mode)
                _,kind,alpha = cfg[str(light)]['primary'].split('/')
                residual = flow.corrections(base,raw,direct,guide,maps,None,light,ms)[kind]
                rgb = flow.to8(base+float(alpha)*residual)
                err = (rgb.astype('i4')-gt)**2
                t = study.main.dev.ev.previous.measure_trajectories([cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in rgb],anchors,n)['standard']['all'] if n else {}
                methods[mode] = dict(full=[int(err.sum()),err.size],moving_object=[int(err[panel].sum()),int(panel.sum())*3],
                                     track=dict(initial=count,visible_all=n,**t))
            results[str(light)] = methods
    return results

import json
cfg = json.loads((study.BASE/'mosaic-fusion/selection.json').read_text())
original_estimate = flow.estimate
def estimate(cur,past,prior,mode):
    if mode.startswith('scaled_'):
        return scaled(cur,past,prior,mode)
    return original_estimate(cur,past,prior,mode)
flow.estimate = estimate
