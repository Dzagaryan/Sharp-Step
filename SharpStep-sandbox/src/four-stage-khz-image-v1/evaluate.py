"""Transfer the frozen 200 Hz training fit and optics onto 1 kHz Go2 motion logs."""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
PROJ = RUNS.parent
sys.path[:0] = [str(PROJ/'restoration'), str(PROJ/'control_gs'), str(PROJ),
                str(RUNS/'four-stage-sensor-streams-v1'), str(RUNS/'four-stage-rates-optics-v1')]
from streams import Profile, profiled, wait_until, predict_received_batch
from pipeline import choose_ms, rectify, restore
from evaluate_feature_tracks import reference_tracks, follow_tracks

RATES = [(200,200,200),(10,200,200),(200,20,200),(200,200,10),(10,20,10),(50,50,50),(1000,200,200)]
CENTERS = (np.arange(84)+.5)/30


def inputs(z):
    t = z['time_s']
    return dict(body=(z['body_command_issued_s'],z['body_command_available_s'],z['body_command_m_s_rad_s'][0]),
                target=(z['joint_target_issued_s'],z['joint_target_available_s'],z['joint_target_issued_rad'][0]),
                imu=(t,t,z['imu'][0]),enc=(t,t,z['joints'][0]),contact=(t,t,z['contacts_n'][0]))


def schedules(channels):
    schedules = {}
    locks = CENTERS - 1/30
    def schedule(tag, mode, data):
        pre = predict_received_batch('B' if mode=='V' else mode,locks,CENTERS,data)
        for cam in ('adaptive','fixed20'):
            expo = np.array([choose_ms(x) for x in pre]) if cam=='adaptive' else np.full(84,20)
            last = CENTERS + (8+expo)/2000
            ready,timeout = wait_until(data,last) if mode=='V' else (last,np.zeros(84,bool))
            post = predict_received_batch(mode,ready,CENTERS,data)
            schedules[cam+'/'+tag] = (expo,post,ready-last,timeout)
    schedule('A','A',{k:channels[k] for k in ('body','target')})
    for rates in RATES:
        for delay in (0,20):
            for phase in (0,1):
                source = profiled(channels,Profile(*rates,delay,phase))
                for mode in ('B','V'):
                    tag = '-'.join(map(str,(mode,*rates,delay,phase)))
                    schedule(tag,mode,source)
    return schedules


def db(image, sharp):
    delta = cv2.absdiff(image,sharp).astype('f4')
    square = delta*delta
    return [float(10*np.log10(65025/np.mean(region,dtype='f8'))) for region in (square,square[8:-8,8:-8])]


def case(item):
    cpu,name = item
    os.sched_setaffinity(0,{cpu})
    cv2.setNumThreads(1)
    folder = HERE/'images'/name
    raw = {ms:np.load(folder/f'raw{ms}.npy',mmap_mode='r') for ms in (8,20)}
    sharp = np.load(folder/'sharp.npy',mmap_mode='r')
    depth = np.load(folder/'depth.npy',mmap_mode='r')
    material = np.load(folder/'material.npy',mmap_mode='r')
    with np.load(RUNS/'north-star-native-khz-dev-v1/cases'/name/'physics/trajectory.npz') as z:
        channels = inputs(z)
        t = z['time_s']
        xyz = np.column_stack([np.interp(CENTERS,t,v) for v in z['camera_position_m'][0].T])
        rot = Slerp(t,Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]))(CENTERS).as_matrix()
    methods = schedules(channels)
    rows = []
    for first in range(0,84,12):
        selected = slice(first,first+12)
        true_gray = [cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in sharp[selected]]
        truth,_,surface_depth = reference_tracks(true_gray[0],depth[selected],xyz[selected],rot[selected],max_depth=1.)
        truth = truth[:,surface_depth>=.4]
        px,py=np.moveaxis(np.rint(truth).astype(int),-1,0)
        visible_material=material[selected][np.arange(12)[:,None],py,px]
        truth=truth[:,(visible_material==visible_material[0]).all(0)]
        mask = follow_tracks(true_gray,truth,2.)[0][-1] if truth.shape[1] else np.zeros(0,bool)
        tracks = {}
        feature_ids = {key:[] for key in methods}
        stats = {key:[] for key in methods}
        for j in range(first,first+12):
            cache = {}
            for key,(expo,post,wait,timeout) in methods.items():
                ms = int(expo[j])
                frame_key = (ms,post[j].tobytes())
                if frame_key not in cache:
                    idx = len(tracks)
                    source = raw[ms][j]
                    geo,dx,dy = rectify(source,post[j])
                    full = restore(geo,dx,dy,ms)
                    tracks[idx] = cv2.cvtColor(full,cv2.COLOR_RGB2GRAY)
                    cache[frame_key] = (idx,db(source,sharp[j])+db(geo,sharp[j])+db(full,sharp[j]))
                idx,vals = cache[frame_key]
                feature_ids[key].append(idx)
                stats[key].append(vals)
        scores = {}
        for key,(expo,post,wait,timeout) in methods.items():
            ids = tuple(feature_ids[key])
            if ids not in scores:
                kept = None
                epe = None
                if mask.any():
                    active,error = follow_tracks([tracks[i] for i in ids],truth,2.)
                    kept = int(active[-1,mask].sum())
                    epe = float(np.nan_to_num(error[-1,mask]/2,nan=2.).clip(0,2).mean())
                scores[ids] = (kept,epe)
            kept,epe = scores[ids]
            metric = np.mean(stats[key],axis=0)
            rows.append(dict(case=name,first=first,method=key,eligible=int(mask.sum()),kept=kept,epe=epe,
                             raw_db=metric[0],raw_crop=metric[1],geo_db=metric[2],geo_crop=metric[3],
                             full_db=metric[4],full_crop=metric[5],short=int(sum(expo[selected]==8)),
                             timeout=int(timeout[selected].sum())))
    dest = HERE/'scores'
    dest.mkdir(exist_ok=True)
    with (dest/(name+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    waits = {key:float(np.quantile(v[2]*1000,.95,method='inverted_cdf')) for key,v in methods.items()}
    (dest/(name+'.json')).write_text(json.dumps(waits,indent=1)+'\n')
    return name


if __name__=='__main__':
    cases=sorted(x.name for x in (HERE/'images').iterdir() if (x/'check.json').is_file())
    assert len(cases)==6
    cpus=[int(c) for c in os.getenv('SHARPSTEP_SCORE_CPUS','20,21,22,23,24,25').split(',')]
    with ProcessPoolExecutor(len(cpus)) as pool:
        for name in pool.map(case,[(cpus[i%len(cpus)],name) for i,name in enumerate(cases)]):
            print(name,flush=True)
