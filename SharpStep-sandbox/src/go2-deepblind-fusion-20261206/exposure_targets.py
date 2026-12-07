"""Render privileged early and late view targets from the same historical robot exposure."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from choice_cache import ROOT as BANK
from crossed_exposures import SOURCE,setup,reference
from data import read
from selection import digest
from shutter_visibility import rows
from study_data import HERE,write_rows,save_json
import clearance

ROOT=HERE/'latent-exposure'


def route_targets(task):
    route,split,frames=task
    cv2.setNumThreads(1)
    dest=ROOT/split/route['key'];dest.mkdir(parents=True,exist_ok=True)
    file=dest/'frames.csv'
    if file.exists():return rows(file)
    pose,times,centres,rot,view=setup(route)
    _,center_images=reference(route)
    offset=(.5-.5/48)*.020
    t=np.array(times)[frames]
    p,r=pose(np.stack((t-offset,t+offset),1).ravel())
    p=p.reshape(-1,2,3);r=r.reshape(-1,2,3,3)
    output=np.lib.format.open_memmap(dest/'sides.partial.npy',mode='w+',dtype='u1',shape=(len(frames),2,216,384,3))
    records=[]
    for n,j in enumerate(frames):
        view.paint(centres[j],rot[j])
        middle=clearance.imaging.render.to_uint8(view.linear)
        np.testing.assert_array_equal(middle,center_images[j])
        for side in range(2):
            view.paint(p[n,side],r[n,side])
            output[n,side]=clearance.imaging.render.to_uint8(view.linear)
        contrast=output[n,0].astype('f4')-output[n,1]
        records.append(dict(family=route['family'],route=route['key'],frame=j,ordinal=n,early_late_mse=float(np.mean(contrast**2))))
    output.flush();del output
    (dest/'sides.partial.npy').replace(dest/'sides.npy')
    write_rows(file,records)
    return records


def render():
    files=(HERE/'exposure_targets.py',ROOT/'protocol.txt',BANK/'cache/train/frames.csv',BANK/'cache/validation/frames.csv',SOURCE/'routes.json')
    lock={str(p.relative_to(HERE)):digest(p) for p in files}
    existing=ROOT/'targets-registration.json'
    if existing.exists() and read(existing)!=lock:raise ValueError('Exposure supervision changed')
    save_json(existing,lock)
    routes={r['key']:r for r in read(SOURCE/'routes.json')}
    splits={};tasks=[]
    for split,count in [('train',2376),('validation',1155)]:
        records=rows(BANK/'cache'/split/'frames.csv')
        if len(records)!=count:raise ValueError('Changed strong frames')
        ids={r['route'] for r in records}
        splits[split]={routes[k]['family'] for k in ids}
        for key in sorted(ids):
            frames=sorted(int(r['frame']) for r in records if r['route']==key)
            tasks.append((routes[key],split,frames))
    if splits['train']&splits['validation']:raise ValueError('Family leakage')
    with ProcessPoolExecutor(max_workers=3) as pool:
        for record in pool.map(route_targets,tasks):
            print(record[0]['route'],len(record),flush=True)
    for split,expected in [('train',2376),('validation',1155)]:
        records=[r for p in sorted((ROOT/split).glob('*/frames.csv')) for r in rows(p)]
        for p in (ROOT/split).glob('*/frames.csv'):
            target=np.load(p.parent/'sides.npy',mmap_mode='r')
            if target.shape!=(len(rows(p)),2,216,384,3):raise ValueError(p)
        if len({(r['route'],r['frame']) for r in records})!=expected:raise ValueError(split)
        write_rows(ROOT/split/'frames.csv',records)
    save_json(ROOT/'targets.json',dict(train=2376,validation=1155,train_families=12,validation_families=6,
              center_rgb8_replayed=3531,offset_ms=(.5-.5/48)*20))


if __name__=='__main__':render()
