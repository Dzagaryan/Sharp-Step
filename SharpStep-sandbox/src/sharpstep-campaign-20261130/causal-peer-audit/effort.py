"""Descriptive diagnostic after the optimized opening. Uncapped visible ticks determine ideal yaw magnitude."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pointing import HERE, P, read, stats
from action import ARMS

def extract(case, folder):
    official = read(folder/'metrics.json')
    writes = {round(r['apply_s']*50):r for r in read(folder/'vision/pointing.json')['writes']}
    ideal, measured = [], []
    ticks = official['ticks']
    for t in ticks:
        if t['pointing']>=32 or not t['valid']:
            continue
        u = t['pointing']*2
        ideal.append(min(.7,2.4*u/276.))
        measured.append(abs(writes[t['tick']]['yaw_applied']))
    ideal, measured = np.asarray(ideal), np.asarray(measured)
    with np.load(folder/'physics/trajectory.npz') as z:
        t = z['time_s']
        ids = [int(np.argmin(abs(t-s))) for s in (0.,1.2)]
        ori = Rotation.from_quat(z['camera_orientation_wxyz'][0,ids][:,[1,2,3,0]])
        # Stored camera frame is FLU. Heading uses its horizontal forward (+x) projection.
        forward = ori.apply([1.,0.,0.])
        headings = np.arctan2(forward[:,1],forward[:,0])
        turn = np.angle(np.exp(1j*(headings[1]-headings[0])))
    return [len(ideal), np.mean(measured-ideal), measured.dot(ideal)/ideal.dot(ideal),
            ticks[-1]['yaw'], abs(turn)]

def run(phase):
    root=P if phase=='old' else P/'optimized'
    read(root/'results.json')
    design=read(root/'design.json')['clips']
    keys=['valid_uncapped_ticks','mean_excess_abs_yaw_rad_s','through_origin_abs_gain','last_yaw_error_rad_s','absolute_camera_heading_change_rad']
    res={}
    for group in ('nominal','transfer'):
        samples={arm:np.array([extract(spec,root/'runs'/spec['clip_id']/arm) for spec in design if spec['split']==group]) for arm in ARMS}
        res[group]=dict(absolute={m:dict(zip(keys,v.mean(0))) for m,v in samples.items()},
            reductions_vs_classical={m:{name:stats((samples['gyro_visual']-samples[m])[:,i]) for i,name in enumerate(keys)} for m in ARMS[:2]})
    (HERE/('effort-'+phase+'.json')).write_text(json.dumps(res,indent=1)+'\n')

if __name__=='__main__': run(sys.argv[1])
