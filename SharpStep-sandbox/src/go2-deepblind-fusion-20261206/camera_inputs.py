"""Replay the actual camera renderer after transplanting every robot channel other than the optical trajectory."""
import hashlib
import inspect
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np

from crossed_exposures import SOURCE,reference
from data import noisy,read
from development_inputs import roles
from selection import digest
from shutter_visibility import rows
from study_data import HERE,save_json,write_rows
import clearance

ROOT=HERE/'camera-input-audit'
OPTICAL=('time_s','camera_position_m','camera_orientation_wxyz')


def geometry(root,route):
    p,t,centers,rotations,view=clearance.imaging.geometry(root,dict(clip_id=route['key'],scene_seed=route['scene']))
    settings=read(SOURCE/'dataset'/route['key']/'complete.json')
    view.bounds[2]-=settings['floor_lowered_m']
    for k in settings['moved_props']:
        box=view.boxes[k]
        box[[1,4]]+=1.2 if clearance.positive_y(box) else -1.2
    view.call=clearance.imaging.fast_sharp()
    return p,t,centers,rotations,view


def transplant(root,route,other):
    folder=root/'physical'/route['key'];(folder/'physics').mkdir(parents=True)
    target=folder/'physics/trajectory.npz'
    with np.load(route['motion']) as own,np.load(other['motion']) as foreign:
        masks=[k for k in own.files if k not in OPTICAL]
        if set(own.files)!=set(foreign.files):raise ValueError('Different schemas')
        changed={k:not np.array_equal(own[k],foreign[k]) for k in masks}
        if sum(changed.values())<5:raise ValueError('Insufficient signal change')
        np.savez(target,**{k:own[k] for k in OPTICAL},**{k:foreign[k] for k in masks})
        only=root/'minimal';sub=only/'physical'/route['key']/'physics';sub.mkdir(parents=True)
        np.savez(sub/'trajectory.npz',**{k:own[k] for k in OPTICAL})
    wire=Path(other['motion']).parents[1]/'wire.json'
    shutil.copyfile(wire,folder/'wire.json')
    original_wire=Path(route['motion']).parents[1]/'wire.json'
    return only,dict(route=route['key'],donor=other['key'],replaced=masks,changed=changed,
                     wire_bytes_differ=digest(original_wire)!=digest(wire))


def replay(arg):
    cv2.setNumThreads(1)
    route,other,frames=arg
    path=ROOT/'routes'/(route['key']+'.csv')
    if path.is_file():return
    raw,target=reference(route)
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        minimal,changes=transplant(root,route,other)
        expected,time,center,rotation,_=geometry(SOURCE,route)
        transplanted,_,pc,rc,view=geometry(root,route)
        optical,_,pm,rm,_=geometry(minimal,route)
        for xyz in (pc,pm):np.testing.assert_array_equal(xyz,center)
        for orient in (rc,rm):np.testing.assert_array_equal(orient,rotation)
        times,_=clearance.imaging.render.quadrature(time,20,48)
        poses,orient=expected(times.ravel())
        for fn in (transplanted,optical):
            p,r=fn(times.ravel());np.testing.assert_array_equal(p,poses);np.testing.assert_array_equal(r,orient)
        poses,orient=transplanted(times.ravel())
        pp=poses.reshape(len(time),48,3);rr=orient.reshape(len(time),48,3,3)
        record=[]
        for j in frames:
            view.paint(pc[j],rc[j]);sharp_linear=view.linear.copy()
            sharp=clearance.imaging.render.to_uint8(sharp_linear)
            exposure=clearance.imaging.kernel(view,pp[j],rr[j])
            recorded=noisy(exposure,route['scene'],j)
            raw_diff=np.abs(raw[j].astype('i2')-recorded)
            sharp_diff=np.abs(target[j].astype('i2')-sharp)
            if max(raw_diff.max(),sharp_diff.max())!=0:raise ValueError((route['key'],j,'Failed native replay after transplant'))
            static=noisy(sharp_linear,route['scene'],j)
            diff=static.astype('f8')-recorded
            record.append(dict(family=route['family'],route=route['key'],frame=j,donor=other['key'],
                               raw_changed_channels=int(np.count_nonzero(raw_diff)),sharp_changed_channels=int(np.count_nonzero(sharp_diff)),
                               static_changed_channels=int(np.count_nonzero(diff)),static_to_moving_input_mse=np.mean(diff**2)))
        save_json(path.with_suffix('.json'),dict(**changes,dense_samples=len(time)*48,three_arrays_sufficed=True))
        write_rows(path,record)
    print(route['key'],len(frames),flush=True)


def main():
    families=roles()['development_validation']
    source=[r for r in read(SOURCE/'routes.json') if r['family'] in families]
    by={(r['family'],r['kind']):r for r in source}
    groups=rows(HERE/'groups/maneuvers-development.csv');jobs=[]
    for route in source:
        alternative='hold' if route['kind']!='hold' else 'alternate'
        other=by[families[(families.index(route['family'])+1)%len(families)],alternative]
        selected=[int(r['frame']) for r in groups if r['route']==route['key'] and int(r['strong'])]
        jobs.append((route,other,selected))
    if sum(len(j[2]) for j in jobs)!=1155:raise ValueError('Frame completeness')
    deps=(HERE/'camera_inputs.py',ROOT/'protocol.txt',Path(inspect.getsourcefile(clearance.imaging.geometry)),Path(inspect.getsourcefile(noisy)))
    lock=dict(files={str(p):digest(p) for p in deps},routes=[(a['key'],b['key'],len(fr)) for a,b,fr in jobs])
    if (ROOT/'registration.json').is_file() and read(ROOT/'registration.json')!=readable(lock):raise ValueError('Registered camera audit changed')
    save_json(ROOT/'registration.json',lock)
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(replay,jobs))
    records=[x for r,_,_ in jobs for x in rows(ROOT/'routes'/(r['key']+'.csv'))]
    info=[read(ROOT/'routes'/(r['key']+'.json')) for r,_,_ in jobs]
    ave=[np.mean([float(r['static_to_moving_input_mse']) for r in records if r['family']==f]) for f in families]
    save_json(ROOT/'summary.json',dict(frames=len(records),routes=len(jobs),families=len(families),
              exposures_with_changed_raw=sum(int(r['raw_changed_channels'])>0 for r in records),
              exposures_with_changed_sharp=sum(int(r['sharp_changed_channels'])>0 for r in records),
              exposures_changed_by_static_control=sum(int(r['static_changed_channels'])>0 for r in records),
              static_control_mse=float(np.mean(ave)),min_changed_robot_arrays=min(sum(x['changed'].values()) for x in info),
              replaced_robot_arrays=len(info[0]['replaced']),changed_wire_logs=sum(x['wire_bytes_differ'] for x in info),
              dense_poses_checked=sum(x['dense_samples'] for x in info)))


def readable(data):
    import json
    return json.loads(json.dumps(data))


if __name__=='__main__':main()
