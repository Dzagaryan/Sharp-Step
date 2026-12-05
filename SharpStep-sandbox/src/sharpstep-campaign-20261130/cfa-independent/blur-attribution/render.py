from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import importlib.util
import json
import os
import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
spec = importlib.util.spec_from_file_location('validated_cfa_capture',PARENT/'capture.py')
cap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cap)


def sites(v):
    out = np.empty(v.shape[:2],dtype=v.dtype)
    for y,x,c in cap.SITES:
        out[y::2,x::2] = v[y::2,x::2,c]
    return out


def convert(counts,dose):
    return np.rint(128+3840*counts/dose).clip(0,4095).astype('u2')


def coupled(blur,sharp,l,ms,seed,frame):
    dose = l*ms/8
    nominal = np.maximum(blur,0)*dose
    seed0 = np.random.SeedSequence([seed,frame,l,ms,9284]).spawn(3)[0]
    rng0 = np.random.default_rng(seed0)
    electrons = sites(rng0.poisson(nominal))
    read = sites(rng0.normal(0,3,size=blur.shape))
    a = sites(nominal)
    b = sites(np.maximum(sharp,0)*dose)
    thin = b<a
    rng = np.random.default_rng(np.random.SeedSequence([seed,frame,l,ms,3349212]))
    matched = electrons.copy()
    matched[thin] = rng.binomial(electrons[thin],b[thin]/a[thin])
    matched[~thin] += rng.poisson(b[~thin]-a[~thin])
    orig = convert(electrons+read,dose)
    changed = convert(matched+read,dose)
    assert np.array_equal(orig[a==b],changed[a==b])
    return orig,changed,convert(a,dose),convert(b,dose)


def run(job):
    cases,core = job
    os.sched_setaffinity(0,{core}); cv2.setNumThreads(1)
    for case in cases:
        key = case['clip_id']
        cam = cap.ref.Renderer(PARENT/'motion'/f'{key}.npz',case['scene_seed'],True)
        cap.ref.area.HERE = PARENT
        cap.ref.area.correct(cam,key)
        cam.call = cap.opt.fast_sharp()
        for start in (38,98):
            target = HERE/'captures'/key/f'{start}.npz'
            if target.is_file():
                continue
            with np.load(PARENT/'images'/key/f'{start}.npz') as ar:
                ts,gt = ar['centers'],ar['sharp']
                old = {l:ar[f'raw_{l}'] for l,_ in cap.LEVELS}
            output = {}
            def keep(k,v):
                output.setdefault(k,[]).append(v)
            for j,t in enumerate(ts):
                sharp = cap.opt.integrated(cam,cam.poses,t,0)
                np.testing.assert_array_equal(cap.ref.to_uint8(sharp),gt[j])
                for l,ms in cap.LEVELS:
                    if (int(key)-1)%3==0:
                        blur = sum(cap.optical_sites(cam,t,ms).values())*.25
                    else:
                        blur = cap.opt.integrated(cam,cam.poses,t,ms)
                    old_noisy,frozen_noisy,blur_clean,frozen_clean = coupled(blur,sharp,l,ms,case['seed'],start+j)
                    np.testing.assert_array_equal(old_noisy,old[l][j])
                    keep(f'still_noisy_{l}',frozen_noisy)
                    keep(f'motion_clean_{l}',blur_clean)
                    keep(f'still_clean_{l}',frozen_clean)
                    keep(f'optical_rgb_{l}',cap.ref.to_uint8(blur))
            target.parent.mkdir(parents=True,exist_ok=True)
            tmp = target.with_suffix('.tmp.npz')
            np.savez(tmp,**output); tmp.replace(target)
            print(key,start,flush=True)


if __name__=='__main__':
    cases = json.loads((PARENT/'design.json').read_text())['clips']
    cpus=(24,25,26,27)
    with ProcessPoolExecutor(len(cpus)) as pool:
        list(pool.map(run,[(cases[i::len(cpus)],cpu) for i,cpu in enumerate(cpus)]))
