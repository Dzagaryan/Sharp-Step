"""Reconstruct geometric pointing and ideal yaw on the native 200 Hz pose grid."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from pointing import P, HERE, Renderer, read, stats

ARMS = ('learn_visual', 'learn_gyro', 'gyro_visual')
FEATURES = ('mean_position_px192', 'mean_yaw_error_rad_s', 'last_position_px192')

def route(root, case, arm):
    source = root/'runs'/case['clip_id']/arm
    archive = read(source/'metrics.json')
    writes = {round(50*v['apply_s']): v for v in read(source/'vision/pointing.json')['writes']}
    with np.load(source/'physics/trajectory.npz') as trajectory:
        time = trajectory['time_s']
        position = trajectory['camera_position_m'][0]
        rotation = Rotation.from_quat(trajectory['camera_orientation_wxyz'][0][:, [1, 2, 3, 0]]).as_matrix()
    with np.load(source/'vision/frames.npz') as frames:
        camera = Renderer.from_pose(frames['origin'][0], frames['rotation'][0], case['scene_seed'], True)
    pointing, yaw = [], []
    for tick, reference in zip(range(2, 61), archive['ticks'], strict=True):
        sample = np.argmin(np.abs(time-tick/50))
        np.testing.assert_allclose(time[sample], tick/50, atol=1e-8, rtol=0)
        camera.paint(position[sample], rotation[sample])
        columns = np.where(camera.ids==3)[1]
        pose_error, action_error = 32., 1.4
        if len(columns):
            u = columns.mean()
            pose_error = min(32., abs(u-250.)/2.)
            record = writes.get(tick)
            if record is not None and record['u'] is not None:
                ideal = np.clip(-2.4*(u-250.)/276., -.7, .7)
                action_error = abs(ideal-record['yaw_applied'])
        np.testing.assert_allclose([pose_error, action_error], [reference['pointing'], reference['yaw']], atol=1e-8, rtol=0)
        pointing.append(pose_error)
        yaw.append(action_error)
    return [np.mean(pointing), np.mean(yaw), pointing[-1]]

def lane(index, root, design):
    os.sched_setaffinity(0, {(10,12,14)[index]})
    cv2.setNumThreads(1)
    assignments = [(case, arm) for case in design for arm in ARMS]
    return [(case['split'], case['clip_id'], arm, route(root,case,arm)) for case,arm in assignments[index::3]]

def run(phase):
    root = P if phase=='old' else P/'optimized'
    read(root/'results.json')
    design = read(root/'design.json')['clips']
    assert len(design)==72 and all((root/'runs'/case['clip_id']/arm/'metrics.json').is_file() for case in design for arm in ARMS)
    all_rows = []
    with ProcessPoolExecutor(3) as pool:
        for items in pool.map(lane, range(3), [root]*3, [design]*3):
            all_rows.extend(items)
    report = {}
    for group in ('nominal', 'transfer'):
        cells = {arm:{clip:values for split,clip,a,values in all_rows if split==group and a==arm} for arm in ARMS}
        ordered = sorted(cells[ARMS[0]])
        arr = {arm:np.array([cells[arm][clip] for clip in ordered]) for arm in ARMS}
        delta = {}
        for method, base in ((ARMS[1],ARMS[0]), (ARMS[1],ARMS[2]), (ARMS[0],ARMS[2])):
            gains = arr[base]-arr[method]
            delta[method+'_vs_'+base] = {name:stats(gains[:,j]) for j,name in enumerate(FEATURES)}
        report[group] = dict(absolute={a:dict(zip(FEATURES,data.mean(0))) for a,data in arr.items()}, reductions=delta)
    (HERE/('action-'+phase+'.json')).write_text(json.dumps(report,indent=1)+'\n')

if __name__=='__main__':
    run(sys.argv[1])
