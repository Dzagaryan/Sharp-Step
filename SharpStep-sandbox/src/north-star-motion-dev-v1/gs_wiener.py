"""Common fixed Wiener decoder for GS20 motion/telemetry validation."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import fft
from scipy.spatial.transform import Rotation
from evaluate import HERE
from gs_predict import PACKAGE, OUT, KEYS

FOCAL = 276.
CENTER = np.array([191.5, 107.5])
HEIGHT, WIDTH = 216, 384
# Single-thread transform on six overlapping extended tiles. A common estimator
# for each tile uses uniform quadrature and an unprivileged constant 1 m plane.
NY, NX = 2, 3
PAD = 12
STRIDE_H, STRIDE_W = HEIGHT // NY, WIDTH // NX
BH, BW = STRIDE_H + 2*PAD, STRIDE_W + 2*PAD
U, V = np.meshgrid((np.arange(NX)+.5)*STRIDE_W-.5, (np.arange(NY)+.5)*STRIDE_H-.5)
POINTS = np.column_stack([np.ones(U.size), -(U.ravel()-CENTER[0])/FOCAL, -(V.ravel()-CENTER[1])/FOCAL])
QUADRATURE = (np.arange(16)+.5)/4
ALPHA = .06


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tile_motion(pose):
    rot = Rotation.from_rotvec(pose[:,3:]).as_matrix()
    local = np.einsum('tji,tpj->tpi',rot,POINTS[None]-pose[:,None,:3])
    projected = CENTER - FOCAL*local[:,:,1:]/local[:,:,:1]
    displacement = projected - np.column_stack([U.ravel(),V.ravel()])[None]
    lower = np.floor(QUADRATURE).astype(int)
    mix = (QUADRATURE-lower)[:,None,None]
    return displacement[lower]*(1.-mix)+displacement[lower+1]*mix


def inverse(blur, pose):
    if not np.any(pose):
        return blur.copy()
    shifts = tile_motion(pose).transpose(1,0,2)
    base = np.floor(shifts).astype(int)
    frac = (shifts - base).astype(np.float32)
    psf = np.zeros((NY*NX,BH,BW),np.float32)
    for x in (0,1):
        for y in (0,1):
            wx = frac[:,:,0] if x else 1-frac[:,:,0]
            wy = frac[:,:,1] if y else 1-frac[:,:,1]
            np.add.at(psf,(np.arange(NX*NY)[:,None],(base[:,:,1]+y)%BH,(base[:,:,0]+x)%BW),wx*wy/frac.shape[1])
    H = fft.rfft2(psf,axes=(1,2),workers=1)
    filt = (1+ALPHA)*H.conj()/(np.abs(H)**2+ALPHA)
    padded = np.pad(blur.astype(np.float32),((PAD,PAD),(PAD,PAD),(0,0)),mode='reflect')
    result = np.empty_like(blur)
    for j in range(NY):
        for i in range(NX):
            y,x = j*STRIDE_H,i*STRIDE_W
            tile=padded[y:y+BH,x:x+BW]
            rgb=fft.rfft2(tile,axes=(0,1),workers=1)
            recovered=fft.irfft2(rgb*filt[j*NX+i,:,:,None],s=(BH,BW),axes=(0,1),workers=1)
            crop=recovered[PAD:PAD+STRIDE_H,PAD:PAD+STRIDE_W]
            result[y:y+STRIDE_H,x:x+STRIDE_W]=np.rint(crop).clip(0,255).astype(np.uint8)
    return result


def metrics(output, target):
    err=output.astype(np.float32)-target.astype(np.float32)
    return float(np.mean(err*err,dtype=np.float64))


def clip_result(clip):
    p = PACKAGE / 'frames' / f'{clip}.npz'
    telem = OUT / f'{clip}.npz'
    with np.load(p) as z:
        rgb,sharp,refs=z['blur_20ms'],z['target'],z['reference_s']
    with np.load(telem) as z:
        np.testing.assert_allclose(z['ref_s'],refs,rtol=0,atol=1e-12)
        prediction={key:z[key] for key in ('gyro',*KEYS)}
    decoders={k:[] for k in ('blur','gyro',*KEYS)}
    timings={k:[] for k in prediction}
    for i in range(len(refs)):
        decoders['blur'].append(metrics(rgb[i],sharp[i]))
        for key,arr in prediction.items():
            t=time.perf_counter_ns()
            output=inverse(rgb[i],arr[i])
            timings[key].append((time.perf_counter_ns()-t)/1e6)
            decoders[key].append(metrics(output,sharp[i]))
    return {'frames':len(refs),'score':'PSNR computed from full-clip summed squared RGB error, RGB8; all 150 scored',
            'psnr_db':{k:float(10*np.log10(255.**2/np.mean(mse))) for k,mse in decoders.items()},
            'decoder_p95_ms_single_thread_shared_host':{k:float(np.percentile(t,95)) for k,t in timings.items()},
            'frames_sha256':digest(p),'predict_sha256':digest(telem),'decoder_sha256':digest(Path(__file__))}


def run(split):
    specs=json.loads((PACKAGE/'design.json').read_text())['clips']
    dest=HERE/f'gs-{split}-wiener-clips';dest.mkdir(exist_ok=True)
    all_rows={}
    for spec in specs:
        clip=spec['clip_id']
        if spec['split']!=split or not (PACKAGE/'clips'/f'{clip}.json').is_file() or not (OUT/f'{clip}.npz').is_file():
            continue
        path=dest/f'{clip}.json'
        if not path.exists():
            row=clip_result(clip)
            tmp=path.with_suffix('.partial')
            tmp.write_text(json.dumps(row,indent=2)+'\n');tmp.replace(path)
        all_rows[clip]=json.loads(path.read_text())
        if all_rows[clip]['decoder_sha256']!=digest(Path(__file__)):
            raise RuntimeError('Stale per-clip evaluation')
    if not all_rows: return
    score={k:float(np.mean([r['psnr_db'][k] for r in all_rows.values()])) for k in next(iter(all_rows.values()))['psnr_db']}
    gain=np.array([r['psnr_db']['C_joint']-r['psnr_db']['S_joint'] for r in all_rows.values()]);rng=np.random.default_rng(263079)
    intervals=np.percentile(rng.choice(gain,(10000,len(gain))).mean(axis=1),[2.5,97.5])
    report=dict(split=split,clips=len(all_rows),frames=sum(r['frames'] for r in all_rows.values()),mean_clip_psnr_db=score,
                paired_C_joint_minus_S_joint_db=float(gain.mean()),paired_descriptive_95_percentiles=intervals.tolist(),per_clip=all_rows)
    path=HERE/f'gs-{split}-wiener.json'
    path.write_text(json.dumps(report,indent=2)+'\n');print(split,len(all_rows),score)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=['train','validation','test'])
    run(p.parse_args().split)
