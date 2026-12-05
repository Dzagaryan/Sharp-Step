"""Calibrate only on paired photons at the 160 predeclared independent TRAIN centers."""
import argparse
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import cv2
from policy import HERE,RUNS,read,save,motion_features
sys.path[:0]=[str(RUNS/'north-star-wall-clock-v1'),str(RUNS/'north-star-collider-scene-dev-v1')]
import render
import gather_launcher
import scene_v2
from photon_restore import filter_rgb
from tile_noise import TileNoise

CORP=RUNS/'go2-gs-corpus-v1'
HIST=RUNS/'north-star-preview-finetune-v1'
cv2.setNumThreads(1)

def one(record,spec):
    key=record['clip'];seed=record['texture_seed']; rows=[]
    assert spec['split']=='train' and spec['seed']==record['seed'] and seed==spec['scene_seed']
    path=CORP/'motion'/(key+'.npz')
    view=render.Renderer(path,seed,True); view.call=gather_launcher.load()
    original,neutral=view.atlas.copy(),scene_v2.textures(seed)
    frames=[g['start']+2 for g in record['blocks']]
    centers=view.centers[frames]
    scores=motion_features(path,centers)
    noise=TileNoise(seed,1000,'serial',pin=False)
    with np.load(HIST/'train-captures'/(key+'.npz')) as f:
        stored=f['noisy_rgb'][2::5];sharp=f['sharp_rgb'][2::5];shutters=f['shutter_ms'][2::5]
        np.testing.assert_array_equal(frames,f['frame_id'][2::5])
    try:
        for i,(group,frame,center) in enumerate(zip(record['blocks'],frames,centers)):
            view.atlas=neutral if group['neutral'] else original
            p,r=view.poses([center]);view.paint(p[0],r[0])
            ref=render.to_uint8(view.linear.astype('f8'))
            np.testing.assert_array_equal(ref,sharp[i])
            psnr={}
            for ms in (2,8):
                t,_=render.quadrature(np.array([center]),ms,24)
                acc=np.zeros_like(view.linear,dtype='f8')
                for p,r in zip(*view.poses(t[0])):
                    view.paint(p,r);acc+=view.linear
                noise.prepare(frame,ms);raw=noise.acquire(acc/24,frame,ms)
                if ms==shutters[i]:np.testing.assert_array_equal(raw,stored[i])
                rgb=filter_rgb(raw,1000,ms)
                error=(rgb.astype('f4')-ref)**2
                psnr[ms]=float(10*np.log10(255**2/error.mean(dtype='f8')))
            rows.append(dict(clip=key,seed=record['seed'],frame=frame,score=scores[i],psnr=psnr))
    finally:
        noise.close()
    save(HERE/'train-pairs'/(key+'.json'),rows)

def fit():
    rows=[x for p in sorted((HERE/'train-pairs').glob('*.json')) for x in read(p)]
    assert len(rows)==160 and len({r['seed'] for r in rows})==40
    scores=np.array([r['score'] for r in rows]); a=np.array([[r['psnr'][str(ms)] for ms in (2,8)] for r in rows])
    ordered=np.unique(scores); cuts=np.r_[np.nextafter(ordered[0],-np.inf),(ordered[:-1]+ordered[1:])/2,np.nextafter(ordered[-1],np.inf)]
    quality=np.array([np.where(scores>=cut,a[:,0],a[:,1]).mean() for cut in cuts])
    j=int(np.flatnonzero(quality==quality.max())[-1]);cut=float(cuts[j])
    winners=(a[:,0]>a[:,1])
    save(HERE/'threshold.json',dict(threshold_px=cut,score_min=float(scores.min()),score_max=float(scores.max()),
        n=160,routes=40,selected_short=int((scores>=cut).sum()),oracle_short=int(winners.sum()),
        mean_psnr={'selected':float(quality[j]),'S2':float(a[:,0].mean()),'S8':float(a[:,1].mean()),'oracle':float(a.max(axis=1).mean())},
        paired_training_sha=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('0','1','fit'));mode=parser.parse_args().mode
    if mode=='fit': fit()
    else:
        des=read(HIST/'design.json')['cases']; data={s['clip_id']:s for s in read(CORP/'design.json')['clips'] if s['split']=='train'}
        assert len(data)==len(des)==40
        (HERE/'train-pairs').mkdir(exist_ok=True)
        for r in des[int(mode)::2]:one(r,data[r['clip']])
