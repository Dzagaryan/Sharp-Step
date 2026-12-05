"""Separate estimator and evaluation of paired saved images over real simulated camera motion."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from visual_odometry import estimate

HERE=Path(__file__).resolve().parent
LIVE=HERE.parent/'north-star-live-confirm-v1'
DESIGN=json.loads((LIVE/'design.json').read_text())
assert sha256((HERE/'registration.json').read_bytes()).hexdigest()==(HERE/'registration.sha256').read_text().split()[0]
M=np.array([[0,-1.,0],[0,0,-1.],[1.,0,0]])
KEYS=['-'.join(z) for z in DESIGN['arms']]


def distance(a,b):return float(np.rad2deg(Rotation.from_matrix(a@b.T).magnitude()))


def evaluate(estimates,world,centers):
    assert len(estimates)==7
    model=np.eye(3);out=[]
    for j,row in enumerate(estimates):
        i=5*j;k=i+5
        actual=M@world[k].T@world[i]@M.T
        est=np.array(row['rotation'])
        model=est@model
        out.append(row|{'start_id':i,'end_id':k,'duration_s':float(centers[k]-centers[i]),
                        'rotation_error_deg':distance(est,actual),'actual_rotation_deg':distance(np.eye(3),actual)})
    gold=M@world[-1].T@world[0]@M.T
    ok=[z for z in out if z['status']=='ok']
    errors=[z['rotation_error_deg'] for z in ok]
    return {'scheduled':7,'lost':7-len(ok),'lost_fraction':1-len(ok)/7,
            'mean_rotation_error_deg_with_fallback':float(np.mean([v['rotation_error_deg'] for v in out])),
            'sum_error_success_only':float(sum(errors)),'n_success':len(ok),
            'mean_rotation_error_success_only_deg':float(np.mean(errors)) if errors else None,
            'identity_only_mean_error_deg':float(np.mean([v['actual_rotation_deg'] for v in out])),
            'final_integrated_error_deg':distance(model,gold),'actual_final_rotation_deg':distance(np.eye(3),gold),
            'intervals':out}


def route(key):
    spec=next(c for c in DESIGN['clips'] if c['clip_id']==key)
    data={}
    for name in KEYS:
        path=LIVE/key/'1000'/name/'vision/frames.npz'
        # Only images enter the estimator. Load ground-truth rotations after both image streams return.
        with np.load(path,allow_pickle=False) as z:
            raw=z['raw'];output=z['output']
            raw_est=estimate(raw);out_est=estimate(output)
            if name=='fixed8-photon_raw':assert np.array_equal(raw,output) and raw_est==out_est
            world=z['rotation']
        assert np.isfinite(world).all() and world.shape==(36,3,3)
        np.testing.assert_allclose(world.transpose(0,2,1)@world,np.broadcast_to(np.eye(3),world.shape),atol=1e-5)
        controller=path.parent/'controller.json'
        meta=json.loads(controller.read_text());r=meta['rows']
        assert [z['frame_id'] for z in r]==list(range(36))
        center=np.array([z['center_s'] for z in r])
        np.testing.assert_allclose(np.diff(center),1/30.,rtol=0,atol=1e-8)
        data[name]={'raw':evaluate(raw_est,world,center),'output':evaluate(out_est,world,center),
                    'saved_rgb_sha256':sha256(path.read_bytes()).hexdigest(),
                    'controller_sha256':sha256(controller.read_bytes()).hexdigest()}
    dest=HERE/'routes'/f'{key}.json';dest.parent.mkdir(exist_ok=True)
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps({'clip_id':key,'seed':spec['seed'],'surface':spec['surface'],'arms':data},indent=2,allow_nan=False)+'\n');tmp.replace(dest)
    print(key,'complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clip')
    args=p.parse_args();cv2.setNumThreads(1);route(args.clip)
