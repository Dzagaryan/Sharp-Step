import json
from pathlib import Path
import numpy as np
from decoder import ROOT,ex

CORPUS=ROOT/'runs/go2-gs-corpus-v1'
def cases(split):
    clips=[r['clip_id'] for r in json.loads((CORPUS/'design.json').read_text())['clips'] if r['split']==split]
    if split=='train':
        clips=clips[::4]
    for c in clips:
        poses=ex.load_poses(c,False)[0]['C_joint']
        f=np.load(CORPUS/'frames'/f'{c}.npz')
        clean,refs=f['blur_20ms'],f['target']
        for i in [12,37,62,87,112,137]:
            def camera(j):
                rng=np.random.default_rng(np.random.SeedSequence([812900,int(c),j]))
                return np.rint(np.clip((rng.poisson(clean[j].astype('f4')*2500/255)+rng.normal(0,3,clean[j].shape))*255/2500,0,255)).astype('u1')
            yield c,i,camera(i),camera(i-1),refs[i],poses[i]
