"""Actual 12-frame GS capture/feature-tracking outcomes for a finite shutter decision."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
CORPUS=RUNS/'go2-gs-corpus-v1'
PRE=RUNS/'research-gs-active-exposure-v1'
assert sha256((HERE/'registration.json').read_bytes()).hexdigest()==(HERE/'registration.sha256').read_text().split()[0]
spec=importlib.util.spec_from_file_location('preregistered_corridor',RUNS/'research-gs-active-exposure-confirm-v1/experiment.py')
scene_source=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=scene_source;spec.loader.exec_module(scene_source)
ex=scene_source.ex
from photon_restore import filter_rgb

STARTS=[10,28,46,64,82,104]
ARMS=['fixed2','fixed8','fixed16','archive_S']
LIGHTS=[100,1000,10000]


def outcomes(image, sharp, target, z, view, centers, options):
    gray=ex.fq.grayscale(sharp)
    truth,n_candidate,_=ex.fq.reference_tracks(gray[0],z,*view.poses(centers),max_depth=1.)
    rgb_sets={label:np.stack([image[ms][j] for j,ms in enumerate(seq)]) for label,seq in options.items()}
    keep_count=0
    measures={}
    if truth.shape[1]:
        pictures={'sharp':gray, **{label:ex.fq.grayscale(a) for label,a in rgb_sets.items()}}
        alive,keep,errors=ex.fq.score_track_endpoints(pictures,truth,2.,2.)
        keep_count=int(keep.sum())
    for label,rgb in rgb_sets.items():
        db=-10*np.log10(np.maximum(ex.frame_mse(rgb,sharp),1e-12))
        measures[label]={'epe_sum':float(sum(errors[label])) if keep_count else 0.,
                        'retained':int(alive[label][-1,keep].sum()) if keep_count else 0,
                        'mean_psnr':float(db.mean())}
    return {'initial':int(n_candidate),'geometric':int(truth.shape[1]),'eligible':keep_count,'scores':measures}


def window(view, motion, key, seed, start, fits):
    ids=start+np.arange(12)
    centers=view.centers[ids]
    row=ex.read_record(motion,centers)
    decision=centers-.020
    t=row['time']
    imu=ex.policy.SensorStream(row['imu'],t,t,t+.005)
    streams=(imu,row['stance_stream'],row['body_command_stream'])
    sensor,command=ex.policy.input_blocks(*streams,decision,row['lever'])
    partial=[ex.policy.prefix(s,decision[0]) for s in streams]
    first_s,first_c=ex.policy.input_blocks(*partial,[decision[0]],row['lever'])
    assert np.array_equal(sensor[0],first_s[0]) and np.array_equal(command[0],first_c[0])
    sharp,z,linear=ex.render_alternatives(view,ids)
    by_light={}
    for light in LIGHTS:
        models={n:[fits[f'{light}_{n}_{i}'] for i in range(4)] for n in ['sensors','both']}
        scheduled,prefix=ex.old.schedule(row,models,int(fits[f'{light}_fixed']))
        assert prefix<1e-12
        raw=ex.noise(seed,ids,light,linear)
        options={f'fixed{ms}':np.full(12,ms) for ms in (2,8,16)}
        options['archive_S']=scheduled['sensors']
        corrected={ms:np.stack([filter_rgb(f,light,ms) for f in raw[ms]]) for ms in (2,8,16)}
        outputs={name:outcomes(images,sharp,None,z,view,centers,options) for name,images in [('photon',corrected),('raw',raw)]}
        assert outputs['photon']['eligible']==outputs['raw']['eligible']
        by_light[light]={'methods':outputs,'archive_sensor_ms':scheduled['sensors'].tolist()}
    return {'start':start,'light':by_light,'features':{'sensors':sensor[0].tolist(),'command':command[0].tolist()},
            'decision_s':float(decision[0])}


def compute(clip, split):
    source=CORPUS if split=='train' else HERE/'validation'
    expected='train' if split=='train' else 'fresh_validation'
    specs={r['clip_id']:r for r in json.loads((source/'design.json').read_text())['clips'] if r['split']==expected}
    spec=specs[clip]
    dest=HERE/f'{split}-windows'/f'{clip}.json'
    if dest.exists():
        previous=json.loads(dest.read_text());assert previous['seed']==spec['seed'] and len(previous['windows'])==6
        return
    motion=source/'motion'/f'{clip}.npz'
    view=scene_source.scene(motion,spec)
    result={'seed':spec['seed'],'clip_id':clip,'split':expected,'surface':spec['surface'],'profile':spec['profile'],
            'group':spec['trajectory_group_id'],'motion_sha256':ex.render.digest(motion),'windows':[]}
    with np.load(PRE/'capture-fits.npz') as fits:
        for start in STARTS:
            result['windows'].append(window(view,motion,clip,spec['seed'],start,fits))
    ex.render.write_json(dest,result)
    print(clip,split,'done',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('split',choices=['train','validation']);p.add_argument('clip')
    args=p.parse_args();cv2.setNumThreads(1);compute(args.clip,args.split)
