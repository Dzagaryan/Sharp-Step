"""Train a shared two-parameter RGB/motion residual on GS training clips."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from gs_wiener import inverse, metrics
from gs_predict import HERE, OUT, PACKAGE, KEYS

METHODS = ('gyro', *KEYS)
PARAM = HERE/'gs-residual-model.json'
cv2.setNumThreads(1)


def identify(split):
    return [x['clip_id'] for x in json.loads((PACKAGE/'design.json').read_text())['clips'] if x['split']==split]


def images(clip):
    with np.load(PACKAGE/'frames'/f'{clip}.npz') as a, np.load(OUT/f'{clip}.npz') as b:
        np.testing.assert_array_equal(a['reference_s'],b['ref_s'])
        return a['blur_20ms'],a['target'],{m:b[m] for m in METHODS}


def texture(rgb):
    return rgb.astype(np.float32) - cv2.GaussianBlur(rgb.astype(np.float32),(5,5),.8,borderType=cv2.BORDER_REFLECT_101)


def fit():
    gram=np.zeros((2,2));rhs=np.zeros(2)
    mono_x,mono_y=0.,0.
    for clip in identify('train'):
        rgb,truth,poses=images(clip)
        for i in range(0,len(rgb),5):
            base=rgb[i].astype(np.float32)
            crop=np.s_[::3,::3]
            high=texture(rgb[i])[crop].ravel().astype(np.float64)
            label=(truth[i][crop]-base[crop]).ravel().astype(np.float64)
            mono_x+=high@high;mono_y+=high@label
            for pose in poses.values():
                recovered=inverse(rgb[i],pose[i]).astype(np.float32)
                motion=(recovered[crop]-base[crop]).ravel().astype(np.float64)
                x=np.column_stack([high,motion]);gram+=x.T@x;rhs+=x.T@label
    shared=np.linalg.solve(gram,rhs)
    fig=dict(image_only=float(mono_y/mono_x),shared_rgb_motion=shared.tolist(),
             train_ids=identify('train'),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             protocol_sha256=hashlib.sha256((HERE/'residual-protocol.json').read_bytes()).hexdigest())
    PARAM.write_text(json.dumps(fig,indent=2)+'\n');print(fig['image_only'],shared,flush=True)


def evaluate(split):
    model=json.loads(PARAM.read_text())
    a,b=model['shared_rgb_motion'];scores={}
    def encode(x): return x.clip(0,255).round().astype(np.uint8)
    for clip in identify(split):
        rgb,truth,poses=images(clip); s={k:[] for k in ('blur','image_only',*METHODS)}
        for i in range(len(rgb)):
            base=rgb[i].astype(np.float32);high=texture(rgb[i]);pixel=base+a*high
            s['blur'].append(metrics(rgb[i],truth[i]));s['image_only'].append(metrics(encode(base+model['image_only']*high),truth[i]))
            for key in METHODS:
                motion=inverse(rgb[i],poses[key][i]).astype(np.float32)-base
                s[key].append(metrics(encode(pixel+b*motion),truth[i]))
        scores[clip]={k:float(10*np.log10(255.**2/np.mean(v))) for k,v in s.items()}
    mean={k:float(np.mean([v[k] for v in scores.values()])) for k in next(iter(scores.values()))}
    report=dict(mean_clip_psnr_db=mean,by_clip=scores,coefficients=model,frames=len(scores)*150,
                paired_gain_db={k:mean['C_joint']-mean[k] for k in ('blur','image_only','gyro','S_joint')})
    (HERE/f'gs-{split}-residual.json').write_text(json.dumps(report,indent=2)+'\n');print(mean,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['fit','validation','test']);choice=p.parse_args().stage
    if choice=='fit': fit()
    else: evaluate(choice)
