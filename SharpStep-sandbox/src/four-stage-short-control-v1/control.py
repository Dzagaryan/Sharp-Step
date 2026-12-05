"""Controlled direct RAW/Photon and motion-conditioned RGB comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
OPTICS=HERE.parent/'four-stage-rates-optics-v1'
sys.path.insert(0,str(OPTICS))
from run import project_refs,track,psnr
from streams import StreamPredictor,Profile
from pipeline import choose_ms,rectify,restore,filter_rgb_exact

CASES=('RAW8','RAW20','Photon8','Photon20','A','B')


def render(arm,model,d,k):
    center=d['time'][k]
    if arm in ('A','B'):
        pre,_=model.predict(arm,center-1/30,center,Profile())
        expo=choose_ms(pre)
    else:
        expo=8 if arm.endswith('8') else 20
    raw=d['raw'+str(expo)][k]
    mid_to_close=(8+expo)/2
    start=perf_counter_ns()
    if arm in ('A','B'):
        twist,_=model.predict(arm,center+mid_to_close*.001,center,Profile())
        geo,dx,dy=rectify(raw,twist)
        result=restore(geo,dx,dy,expo)
    elif arm.startswith('Photon'):
        result=filter_rgb_exact(raw,1000.,expo)
    else:
        result=raw
    packet=result.tobytes()
    post_ms=(perf_counter_ns()-start)*1e-6
    return result,packet,expo,post_ms,mid_to_close+post_ms


def route_run(rid):
    model=StreamPredictor(rid)
    with np.load(OPTICS/'acquisitions'/f'{rid}.npz') as z:
        d={k:z[k] for k in z}
    refs=project_refs(d)
    rng=np.random.default_rng(42012+rid)
    for arm in CASES:
        render(arm,model,d,0)
    rows={arm:dict(frames=[],windows=[],traces=[]) for arm in CASES}
    gray={arm:[] for arm in CASES}
    digests={arm:hashlib.sha256() for arm in CASES}
    for k in range(24):
        times={arm:[] for arm in CASES}
        for repeat in range(3):
            for arm in rng.permutation(CASES):
                rgb,packet,expo,post,center_elapsed=render(arm,model,d,k)
                times[arm].append([post,center_elapsed])
                if repeat==0:
                    digests[arm].update(packet)
                    gray[arm].append(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
                    rows[arm]['frames'].append([int(d['frame_id'][k]),int(expo),*psnr(rgb,d['sharp'][k])])
        for arm in CASES:
            rows[arm]['traces'].append(times[arm])
    for arm in CASES:
        for j,gt in enumerate(refs):
            rows[arm]['windows'].append(track(gray[arm][j*12:j*12+12],gt))
        rows[arm]['output_sha256']=digests[arm].hexdigest()
        if arm in ('A','B'):
            main=json.loads((OPTICS/'scores'/str(rid)/f'{arm}_adaptive_200-200-200_d0_p0.json').read_text())
            assert main['output_sha256']==rows[arm]['output_sha256']
            np.testing.assert_array_equal(np.array(rows[arm]['frames'])[:,-2:], np.array(main['frames'])[:,-2:])
            assert rows[arm]['windows']==[w['full'] for w in main['windows']]
    return rows


def stats(rows):
    vals={}
    for rid,row in rows.items():
        vals[str(rid)]={}
        for arm,rec in row.items():
            frames=np.asarray(rec['frames'])
            times=np.median(np.asarray(rec['traces']),axis=1)
            p95=np.quantile(times,.95,axis=0,method='inverted_cdf')
            tracks=sum(w['n'] for w in rec['windows'])
            vals[str(rid)][arm]=dict(full_db=frames[:,2].mean(),crop8_db=frames[:,3].mean(),
                short_exp_pct=(frames[:,1]==8).mean()*100,post_p95_ms=p95[0],center_p95_ms=p95[1],
                eligible_tracks=tracks,retention_pct=None if not tracks else sum(w['retained'] for w in rec['windows'])*100/tracks,
                epe_px192=None if not tracks else sum(w['epe_sum'] for w in rec['windows'])/tracks)
    get=lambda arm,m: np.array([v[arm][m] for v in vals.values() if v[arm][m] is not None])
    metrics=list(vals['51']['A'])
    means={arm:{m:float(np.mean(get(arm,m))) for m in metrics} for arm in CASES}
    pairs={}
    for baseline in ['RAW8','A','B','Photon20']:
        out={}
        for m in metrics:
            a,b=get('Photon8',m),get(baseline,m)
            diff=a-b
            rng=np.random.default_rng(420209)
            boot=diff[rng.integers(0,len(diff),(20000,len(diff)))].mean(axis=1)
            out[m]=dict(n=len(diff),mean=float(diff.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())
        pairs['Photon8-minus-'+baseline]=out
    return dict(rows=vals,means=means,paired=pairs)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cpu',type=int,default=29)
    args=parser.parse_args()
    os.sched_setaffinity(0,{args.cpu});cv2.setNumThreads(1)
    out={r:route_run(r) for r in range(51,61)}
    (HERE/'cases.json').write_text(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
    (HERE/'results.json').write_text(json.dumps(stats(out),indent=2,allow_nan=False)+'\n')
