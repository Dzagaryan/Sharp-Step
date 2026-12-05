"""Execute the frozen independent global-shutter factorial on new physical episodes."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PREVIOUS=HERE.parent/'research-gs-active-exposure-v1'
for line in (HERE/'registration.sha256').read_text().splitlines():
    expected,rel=line.split()
    assert sha256((HERE/rel).read_bytes()).hexdigest()==expected
REG=json.loads((HERE/'registration.json').read_text())
assert sha256((PREVIOUS/'capture-fits.npz').read_bytes()).hexdigest()==REG['capture_weights_sha256']
spec=importlib.util.spec_from_file_location('train_capture_factorial',PREVIOUS/'experiment.py')
ex=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=ex
spec.loader.exec_module(ex)
from validate_clearance import intersect_segments

DESIGNS={r['clip_id']:r for r in json.loads((HERE/'design.json').read_text())['clips']}


def scene(motion, design):
    view=ex.render.Renderer(motion, design['scene_seed'], True)
    poses=(view.position-view.origin)@view.basis
    left,right=min(-.7,poses[:,1].min()-.05),max(.7,poses[:,1].max()+.05)
    view.scene['bounds_min_m'][1]=float(left)
    view.scene['bounds_max_m'][1]=float(right)
    objs=view.scene['objects']
    for i,obj in enumerate(objs):
        lo,hi=np.array(obj['min_m']),np.array(obj['max_m'])
        for delta in (0.,.48,-.48,.96,-.96):
            l,h=lo+[0,delta,0],hi+[0,delta,0]
            if intersect_segments(poses,l-.01,h+.01).any():
                continue
            collision=any(np.all(h>o['min_m']) and np.all(l<o['max_m']) for j,o in enumerate(objs) if i!=j)
            if collision:continue
            obj.update(min_m=l.tolist(),max_m=h.tolist(),clearance_offset_y_m=delta)
            break
        else:
            raise ValueError(f"No preregistered clearance placement for object {i}")
    view.bounds=np.array(view.scene['bounds_min_m']+view.scene['bounds_max_m'],dtype=np.float64)
    view.boxes=np.array([o['min_m']+o['max_m'] for o in objs],dtype=np.float64)
    return view


def compute(key):
    start_wall=perf_counter()
    design=DESIGNS[key];assert design['split']=='confirmation'
    motion=HERE/'motion'/f'{key}.npz'
    view=scene(motion,design)
    observer=ex.old.OBSERVERS['nominal']
    weights=ex.old.pose_models(observer)
    fields={ms:ex.fq.MotionFields(ex.render.H,ex.render.W,ms/1000,0.,trajectory_span_s=.030) for ms in ex.SHUTTERS}
    nets,_=ex.fq.load_models([ex.fq.CHECKPOINT],ex.fq.TRAIN/'models','cpu')
    destination=HERE/'clips'/f'{key}.json'
    results=[]
    with np.load(PREVIOUS/'capture-fits.npz') as fits,torch.inference_mode():
        for start in REG['windows']['start_frames_inclusive']:
            ids=start+np.arange(14)
            row=ex.read_record(motion,view.centers[ids])
            stream=ex.fq.SensorCondition(observer.rate_hz,observer.delay_ms).stream(row['time'],row['imu'],
                        np.load(ex.fq.LIB/'imu_scale.npy'),np.random.default_rng(0))
            sharp,z,linear=ex.render_alternatives(view,ids)
            for light in ex.LIGHTS:
                results.append(ex.eval_light(row,view,design['seed'],ids,sharp,z,linear,light,fits,stream,
                                             weights,nets[ex.fq.CHECKPOINT],fields))
    ex.render.write_json(destination,{'seed':design['seed'],'clip_id':key,'group':design['trajectory_group_id'],
                    'split':'confirmation','surface':design['surface'],'profile':design['profile'],'scene':view.scene,
                    'windows_by_light':results,'motion_sha256':ex.render.digest(motion),'wall_s':perf_counter()-start_wall})
    print(key,'complete',round(perf_counter()-start_wall,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip',choices=DESIGNS,required=True)
    p.add_argument('--threads',type=int,default=2)
    args=p.parse_args()
    cv2.setNumThreads(1);torch.set_num_threads(args.threads)
    compute(args.clip)
