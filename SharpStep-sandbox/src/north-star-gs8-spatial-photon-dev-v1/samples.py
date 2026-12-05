"""Forty independent TRAIN cases and ten held-apart VAL cases. Construct clean GS8 once then four synthetic readouts."""
import argparse,json,sys,zipfile
from pathlib import Path
import numpy as np
from spatial import HERE,RUNS,model
PROJECT=RUNS.parent
sys.path[:0]=[str(PROJECT/'control_gs'),str(RUNS/'north-star-wall-clock-v1')]
import render,gather_launcher
def samples(key):
    m=next(v for v in json.loads((RUNS/'go2-gs-corpus-v1/manifest.json').read_text())['clips'] if v['clip_id']==key)
    assert m['split']==('train' if int(key)<=40 else 'validation') and int(key)<=50
    root=RUNS/'go2-gs-corpus-v1';view=render.Renderer(root/m['motion'],m['scene_seed'],True)
    selected=[24,96];features=[];outputs=[];labels=[];linear_ids=[];photon_bases=[]
    with np.load(root/m['frames']) as arch:
        # The source has native clean GS20 and sharp central RGB, no archived GS8 exposure.
        target=arch['target'][selected]
    from hashlib import sha256
    for row,i in enumerate(selected):
        center=view.centers[i:i+1];pos,rot=view.poses(center)
        view.paint(pos[0],rot[0]);np.testing.assert_array_equal(render.to_uint8(view.linear.astype('f8')),target[row])
        times,weights=render.quadrature(center,8,48);pp,rr=view.poses(times.ravel());linear=np.zeros((216,384,3),'f8')
        for p,r,w in zip(pp,rr,weights,strict=True):view.paint(p,r);linear+=np.multiply(view.linear,w,dtype='f8')
        clean=render.to_uint8(linear);linear_ids.append(sha256(linear).hexdigest())
        for light in (50,200,1000,5000):
            shot,rd=[np.random.default_rng(v) for v in np.random.SeedSequence([61721431,int(key),i,light]).spawn(2)]
            raw=np.rint(np.clip((shot.poisson(light*linear)+rd.normal(0,3,linear.shape))/light,0,1)*255).astype('u1')
            p,f,bins=model(raw);delta=(clean.astype('f4')-p.astype('f4'))[4::8,4::8].reshape(-1,3)
            photon_bases.append(p[4::8,4::8].reshape(-1,3).copy());features.append(f);outputs.append(delta);labels.append(bins)
    if int(key)>=41:
        (HERE/'bases').mkdir(exist_ok=True);np.save(HERE/'bases'/(key+'.npy'),np.stack(photon_bases))
    np.savez_compressed(HERE/'calibration'/(key+'.npz'),x=np.asarray(features),y=np.asarray(outputs),bins=np.asarray(labels),linear_hashes=np.asarray(linear_ids))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('ids',nargs='+',type=int);v=p.parse_args()
    for n in v.ids:samples(f'{n:02d}')
