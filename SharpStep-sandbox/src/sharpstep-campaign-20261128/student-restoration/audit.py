"""Verify the complete matched optimization and one independent full-frame decoding witness."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from shared import *
from inference import restore,load
def main():
    tr=routes('train');va=routes('validation')
    spec={q['clip_id']:q for q in read(CORPUS/'design.json')['clips']}
    assert not set(spec[k]['seed'] for k in tr)&set(spec[k]['seed'] for k in va)
    archive={}
    for c in tr+va:
        p=AREA/'frames'/f'{c}.npz'
        with np.load(p) as a,np.load(HERE/'cache'/f'{c}.npz') as z:
            np.testing.assert_array_equal(a['frame_id'],IDS);np.testing.assert_array_equal(z['frame_id'],IDS)
            n=fingerprint(a['noisy']);s=fingerprint(a['sharp']);g=fingerprint(z['gyro'])
            assert n==str(z['noisy_sha']) and s==str(z['sharp_sha']) and g==str(z['guide_sha'])
            archive[c]=dict(archive_sha=digest(p),noisy_sha=n,sharp_sha=s,guide_sha=g,
                teacher_rgb_sha=fingerprint(z['teacher']),split=spec[c]['split'],seed=spec[c]['seed'])
    trained={}
    for seed in SEEDS:
        logs=[read(HERE/'models'/f'{seed}-{m}.json') for m in MODES]
        assert len({r['init_sha'] for r in logs})==len({r['batch_coordinates_sha'] for r in logs})==1
        for log in logs:
            name=f"{seed}-{log['mode']}";assert log['steps']==1200
            sha=digest(HERE/'models'/f'{name}.pt');assert log['output_sha256']==sha
            trained[name]=dict(sha256=sha,init=log['init_sha'],batch_sequence=log['batch_coordinates_sha'],steps=log['steps'])
    k=va[-1];j=9;torch.set_num_threads(3)
    with np.load(AREA/'frames'/f'{k}.npz') as z,np.load(HERE/'cache'/f'{k}.npz') as c:
        img=z['noisy'][j];ref=z['sharp'][j];field=c['gyro'][j]
    rr=read(HERE/'val-frames'/f'{k}.json')[j];measured={}
    for name in trained:
        model=load(HERE/'models'/f'{name}.pt')
        out=restore(model,img,None if name.endswith('-rgb') else field)
        mse=float(np.square(out.astype('f8')-ref).mean())
        assert abs(mse-rr['methods'][name]['mse'])<1e-10
        measured[name]=dict(mse=mse,rgb_sha=fingerprint(out))
    asset=PUB/'DeepGyro.hdf5';weight=digest(asset)
    assert weight==read(PUB/'comparisons.json')['provenance']['weights_sha256'][asset.name]
    save(HERE/'audit.json',dict(splits=dict(train=tr,validation=va),ntrain=400,nvalidation=100,seed_overlap=False,
         source_deepgyro_sha=weight,first_blind_sha=digest(CAMP/'photon-first/first_blind.pt'),
         inputs=archive,trained=trained,independent_witness=dict(clip=k,frame=int(IDS[j]),methods=measured)))
if __name__=='__main__':main()
