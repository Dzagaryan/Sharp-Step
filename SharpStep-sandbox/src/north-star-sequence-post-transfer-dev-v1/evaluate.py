"""Archive observations and ground-truth evaluation live in separate scopes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from recursive import RecursivePhoton

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
PROJECT = RUNS.parent
NATIVE = RUNS/'north-star-preview-confirm-v1'/'cases'
BANK = RUNS/'north-star-window-optics-v1'/'cases'
BASE = RUNS/'north-star-single-shutter-transfer-dev-v1'/'scores'
sys.path[:0] = [str(PROJECT/'control_gs'), str(PROJECT/'restoration'), str(PROJECT)]
from evaluate_feature_tracks import reference_tracks, follow_tracks

def read(path):
    return json.loads(path.read_text())

def write(path, data):
    path.write_text(json.dumps(data, indent=1, sort_keys=True, allow_nan=False)+'\n')

def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()

def observations(path):
    vis = path/'vision'
    staged = {x['frame_id']:x for x in read(vis/'photon-stages.json')['frames']}
    delivered = {x['frame_id']:x for x in read(vis/'async-delivery.json')}
    with np.load(vis/'photon-rgb.npz') as archive:
        raw = archive['noisy_rgb'][30:48]
        base = archive['enhanced_rgb'][30:48]
    allow = []
    ages = []
    checks = []
    for j, f in enumerate(range(30, 48)):
        meta, receipt = staged[f], delivered[f]
        raw_sha, base_sha = sha(raw[j]), sha(base[j])
        assert meta['exposure_ms']==8 and raw_sha == meta['noisy_rgb_sha256']
        assert base_sha == meta['enhanced_rgb_sha256'] == receipt['rgb_sha256']
        assert meta['wall_noisy_ready'] <= receipt['wall_completed']
        slack = (meta['wall_noisy_ready']-delivered[f-1]['wall_completed'])*1000
        ages.append(slack)
        allow.append(j > 0 and slack >= 0)
        checks.append([raw_sha, base_sha])
    return raw, base, allow, ages, checks

def apply_history(base, allow, first):
    head = RecursivePhoton()
    values = []
    for j in range(first, len(base)):
        values.append(head.restore(base[j], allow[j]))
    assert np.array_equal(values[0], base[first])
    return np.stack(values[-12:])

def score(sequence, sharp, truth, mask):
    gray = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in sequence]
    survive, error = follow_tracks(gray, truth, 2.)
    terminal = np.clip(np.nan_to_num(error[-1, mask]/2, nan=2.), 0., 2.)
    d = sequence.astype('f4')-sharp
    def photo(x):
        mse = np.mean(x*x, dtype='f8')
        return float(10*np.log10(255**2/mse))
    return dict(epe=float(terminal.mean(dtype='f8')), retained=int(survive[-1, mask].sum()),
                retention=float(survive[-1, mask].mean()), full=photo(d), crop8=photo(d[:,8:-8,8:-8]),
                output_sha=sha(sequence), frames_sha=[sha(x) for x in sequence])

def work(job):
    name, cpu, output = job
    os.sched_setaffinity(0, {cpu})
    cv2.setNumThreads(1)
    raw, base, allow, ages, checks = observations(NATIVE/name)
    sequences = {'F8':base[6:], 'raw8':raw[6:], 'warm':apply_history(base, allow, 0),
                 'cold':apply_history(base, allow, 6)}
    with np.load(BANK/(name+'.npz')) as a:
        sharp, depth, pos, rot = [a[k][6:18] for k in ('sharp', 'depth', 'position', 'rotation')]
    gray = [cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in sharp]
    truth, count, _ = reference_tracks(gray[0], depth, pos, rot, max_depth=1.)
    mask = follow_tracks(gray, truth, 2.)[0][-1]
    old = read(BASE/(name+'.json'))
    assert (int(count), truth.shape[1], int(mask.sum())) == (old['detected'],old['visible'],old['eligible'])
    assert mask.any()
    metrics = {k:score(v, sharp, truth, mask) for k,v in sequences.items()}
    for k in ('F8','raw8'):
        ref = old['methods'][k]
        assert metrics[k]['epe']==ref['track']['common']['epe']
        assert metrics[k]['retained']==ref['track']['common']['retained']
        assert metrics[k]['output_sha']==ref['output_sha']
        for key in ('full','crop8'):
            assert abs(metrics[k][key]-ref['photo'][key]['db']) < 1e-12
    write(output/(name+'.json'), dict(name=name, detected=int(count), visible=truth.shape[1], eligible=int(mask.sum()),
          allowed=allow, native_previous_ms=ages, verified_source_hashes=checks, scores=metrics))
    return name

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--cpus', default='27,29')
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    names=sorted(x.stem for x in BASE.glob('*.json'))
    assert len(names)==36
    cpus=list(map(int,args.cpus.split(',')))
    with ProcessPoolExecutor(len(cpus)) as pool:
        for name in pool.map(work, [(n,cpus[i%len(cpus)],args.out) for i,n in enumerate(names)]):
            print(name,flush=True)
