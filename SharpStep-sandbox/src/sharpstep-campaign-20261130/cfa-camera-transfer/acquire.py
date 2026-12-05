from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import sys
import tarfile

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0,str(BASE/'physical-task-audit'))
from sensors import CACHE, read
sys.path.insert(0,str(BASE/'cfa-restoration'))
from cfa import LEVELS, mosaic, stream, to8

TRAIN = (104,148,192,278,320,364,414,500,540,612,650,685)
PREVIOUS_TEST = (111,167,213,289,330,382,430,515,552,624,669)
FOLDS = json.loads((BASE/'camera-domain-training/folds.json').read_text())


def test_slots():
    blocked = {i for start in TRAIN+PREVIOUS_TEST for i in range(start,start+12)}
    free = []
    for start in range(100,690):
        frame_ids = set(range(start,start+12))
        if not blocked.intersection(frame_ids):
            free.append(start)
            blocked.update(frame_ids)
    assert len(free) >= 11
    return [free[i] for i in np.rint(np.linspace(0,len(free)-1,11)).astype(int)]


def acquire(job):
    mission,serial,core = job
    os.sched_setaffinity(0,{core})
    cv2.setNumThreads(1)
    attrs,cam = read(CACHE/mission,'hdr_front',['timestamp','sequence_id'])
    K = np.array(attrs['camera_info']['K'], dtype=float).reshape(3,3)
    K[:2] /= 4
    K[:2,2] -= .375
    X,Y = cv2.fisheye.initUndistortRectifyMap(K,np.array(attrs['camera_info']['D']),np.eye(3),K,(480,320),cv2.CV_32FC1)
    X,Y = X[52:268,48:432],Y[52:268,48:432]
    with tarfile.open(CACHE/mission/'hdr_frames.tar') as arch:
        for phase,starts in (('train',TRAIN), ('test',test_slots())):
            for start in starts:
                dst = HERE/'data'/phase/mission/f'{start}.npz'
                if dst.is_file():
                    continue
                ids = start+np.arange(12)
                ts = cam['timestamp'][ids]-cam['timestamp'][0]
                assert np.all(np.diff(cam['sequence_id'][ids]) == 1) and np.max(abs(np.diff(ts)-.1)) < .002
                ref = []
                for i in ids:
                    blob = arch.extractfile(f'hdr_front/{i:06d}.jpeg').read()
                    rgb = cv2.imdecode(np.frombuffer(blob,'u1'),cv2.IMREAD_COLOR)[:,:,::-1].astype('f4')/255.
                    lin = np.where(rgb <= .04045,rgb/12.92, ((rgb+.055)/1.055)**2.4)
                    ref.append(cv2.remap(cv2.resize(lin,(480,320),interpolation=cv2.INTER_AREA),X,Y,cv2.INTER_LINEAR))
                signal = np.stack(ref).clip(0,1)
                sites = np.stack([mosaic(v) for v in signal])
                part = dict(sharp=to8(signal*255), centers=ts, ids=ids)
                samples = {k:[] for k in ('x','y','n2n','meta')}
                for l,ms in LEVELS:
                    dose = l*ms/8
                    rng,other,crops = [np.random.default_rng(s) for s in np.random.SeedSequence([931145,serial,start,l]).spawn(3)]
                    values = (rng.poisson(sites*dose)+rng.normal(0.,3.,sites.shape))/dose
                    raw = np.rint(128+3840*values).clip(0,4095).astype('u2')
                    if phase == 'test':
                        part[f'raw_{l}'] = raw
                        continue
                    target = (other.poisson(signal*dose)+other.normal(0.,3.,signal.shape))/dose
                    _,features = stream(to8((raw.astype('f4')-128)*255/3840),l,ms)
                    for i in range(12):
                        for _ in range(10):
                            x = int(crops.integers(87))*4
                            y = int(crops.integers(45))*4
                            loc = np.s_[i,y:y+40,x:x+40]
                            samples['x'].append(features[loc])
                            samples['y'].append(signal[loc].astype('f2'))
                            samples['n2n'].append(target[loc].astype('f2'))
                            samples['meta'].append((l,ms))
                dst.parent.mkdir(parents=True,exist_ok=True)
                tmp = dst.with_suffix('.tmp.npz')
                np.savez(tmp,**(samples if phase=='train' else part))
                tmp.replace(dst)
                print(phase, mission, start, flush=True)


if __name__ == '__main__':
    jobs = sorted(set(FOLDS['train'])|set(FOLDS['holdout']))
    spec = dict(folds=FOLDS,train=TRAIN,previous_test=PREVIOUS_TEST,test=test_slots(),seeding=931145)
    (HERE/'design.json').write_text(json.dumps(spec,indent=1)+'\n')
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(acquire,[(v,i,(17,19,21,23)[i%4]) for i,v in enumerate(jobs)]))
