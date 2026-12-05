"""Описательные дополнительные проверки физической устойчивости и чувствительности к опрокидыванию."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from score import ROOT, summarize
import scene_v2

data = json.loads((ROOT / 'results.json').read_text())
with (ROOT / 'frames.csv').open() as stream:
    raw = list(csv.DictReader(stream))

rows = []
for frame in raw:
    row = {}
    for key, value in frame.items():
        if key in ('route', 'branch'):
            row[key] = value
        elif value in ('True', 'False'):
            row[key] = value == 'True'
        elif key.startswith(('mse_', 'floor_')) or key in ('center', 'lock'):
            row[key] = float(value)
        else:
            row[key] = int(value)
    rows.append(row)

physics = {}
for name in data['cases']:
    case = ROOT / 'cases' / name
    with np.load(case / 'physics/trajectory.npz') as trace:
        t = trace['time_s']
        cam = trace['camera_position_m'][0]
        feet = trace['contacts_n'][0]
    with np.load(case / 'body-truth.npz') as truth:
        body = truth['root_quat_wxyz']
        height = truth['root_pos_w'][:, 2]
        world_up = Rotation.from_quat(body[:, [1, 2, 3, 0]]).as_matrix()[:, 2, 2]
        tilt = np.rad2deg(np.arccos(np.clip(world_up, -1, 1)))
    enter = {}
    for geom in scene_v2.solids():
        inside = ((cam >= geom['min_m']) & (cam <= geom['max_m'])).all(axis=1)
        if inside.any():
            enter[geom['name']] = dict(first_s=float(t[inside][0]), last_s=float(t[inside][-1]), native_samples=int(inside.sum()))
    high = tilt >= 60
    def snapshot(mask):
        if not mask.any():
            return None
        i = int(np.flatnonzero(mask)[0])
        return dict(time_s=float(t[i]), root_z_m=float(height[i]), gravity_tilt_deg=float(tilt[i]),
                    foot_force_norms_N=feet[i].tolist(), camera_position_m=cam[i].tolist())
    physics[name] = dict(peak_gravity_tilt_deg=float(tilt.max()), tilt_at_end_deg=float(tilt[-1]),
                         first_tilt_ge60_s=float(t[high][0]) if high.any() else None,
                         min_root_z_m=float(height.min()), time_min_root_z_s=float(t[height.argmin()]),
                         first_root_z_le_m={str(h):snapshot(height<=h) for h in (.25,.24,.20,.18)},
                         first_deviation_ge_deg={str(h):snapshot(tilt>=h) for h in (30,45,60,90)},
                         first_camera_inside={k:snapshot(t>=v['first_s']) for k,v in enter.items()},
                         camera_inside_scene_solid=enter)

groups = {}
turn = [r for r in rows if r['branch'] in ('A', 'B')]
for name in sorted({r['route'] for r in turn}):
    groups[name] = summarize([r for r in turn if r['route'] == name])
physical_fail = {name for name, value in physics.items() if value['first_tilt_ge60_s'] is not None}
kept = [r for r in turn if f"{r['route']}-{r['branch']}" not in physical_fail]
groups['sensitivity_excluding_all_overturned_cases'] = summarize(kept)
for key, predicate in [('all', lambda r:True),('turn', lambda r:r['branch']!='Z'),('straight',lambda r:r['branch']=='Z')]:
    groups['sensitivity_full_paired_start_02_03_'+key] = summarize([r for r in rows if r['route']!='dense-01' and predicate(r)])

blocks = [b for k, d in data['cases'].items() if not k.endswith('-Z') for b in d['blocks']]
tracking = {}
for sign in (-1, 0, 1):
    block = [b for b in blocks if np.sign(b['setpoint']) == sign]
    gyro = np.array([b['gyro_z_mean'] for b in block])
    tracking[str(sign)] = dict(n=len(gyro), gyro_block_mean_rad_s=float(gyro.mean()),
                             gyro_block_extrema_rad_s=[float(gyro.min()), float(gyro.max())],
                             correct_sign=int((sign*gyro>0).sum()) if sign else None)

out = dict(physics=physics, groups=groups, tracking=tracking,
           note='Всегда сохраняем все 1296 кадров в основной оценке; устойчивые случаи анализируются только дополнительно.')
(ROOT / 'secondary.json').write_text(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
