"""Score sequentially assigned routes without computing through-cohort contrasts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import numpy as np
from scorer import DIR,Scorer,causal_fields,metrics,namesha,read,stable,sha, METHODS, strength, CUTOFF
MODES=METHODS
def process(root,key,net,retain_rgb=True):
    dest=root/'scores'/f'{key}.json'
    if dest.exists():return True
    status=root/'outcomes'/f'{key}.json'
    if not status.exists():return False
    outcome=read(status)
    if outcome['status'] not in ('complete','native_reset_prefix','zero_observations'):raise ValueError(f'Unknown outcome in {key}')
    if outcome['status']=='zero_observations':
        if outcome['eligible_frames'] not in (0,[]):raise ValueError(outcome['eligible_frames'])
        stable(dest,[]);return True
    fp=root/'frames'/f'{key}.npz';mp=root/'motion'/f'{key}.npz'
    if not fp.exists() or not mp.exists():return False
    with np.load(fp,allow_pickle=False) as f:
        ids=f['frame_id'].astype(int);noisy=f['noisy'];refs=f['sharp']
        assert len(ids)==len(np.unique(ids))==len(noisy)==len(refs) and noisy.dtype==refs.dtype==np.uint8
    eligible=outcome['eligible_frames']
    if isinstance(eligible,int):assert len(ids)==eligible
    else:np.testing.assert_array_equal(np.sort(ids),np.sort(eligible))
    with np.load(mp,allow_pickle=False) as m:
        ts=m['time_s'];imu=m['imu'];all_centers=m['reference_s'].reshape(-1)
    if np.max(ids)<len(all_centers) and np.allclose(all_centers[ids],(ids+.5)/30,rtol=0,atol=1e-7):centers=all_centers[ids]
    else:
        assert len(all_centers)==len(ids) and np.allclose(all_centers,(ids+.5)/30,rtol=0,atol=1e-7);centers=all_centers
    fields,counts=causal_fields(ts,imu,centers)
    rows=[];images={m:[] for m in MODES}
    for j,i in enumerate(ids):
        outs=net.predict(noisy[j],fields[j],MODES)
        mm={name:metrics(out,refs[j]) for name,out in outs.items()}
        p75=strength(fields[j])
        rows.append(dict(frame=int(i),methods=mm,p75_px=p75,strong=bool(p75>=CUTOFF),center_s=float(centers[j]),close_s=float(centers[j]+.010),
             delivered_count=int(counts[j]),last_gyro_time_s=float(ts.reshape(-1)[counts[j]-1]),
             input_field_sha256=namesha(fields[j]),noisy_sha256=namesha(noisy[j]),sharp_sha256=namesha(refs[j]),
             frozen_sha256=sha(DIR/'FROZEN.json')))
        if retain_rgb:
            for name,v in outs.items():images[name].append(v)
    if retain_rgb:
        d=dest.parent/'rgb';d.mkdir(exist_ok=True);p=d/f'{key}.npz';tmp=p.with_suffix('.partial')
        # Lossless storage permits every full-frame color metric to be recomputed.
        with tmp.open('wb') as f:np.savez_compressed(f,frame_id=ids,**{m:np.stack(v) for m,v in images.items()})
        tmp.replace(p)
    stable(dest,rows);return True
def run(a):
    root=a.root.resolve();scores=root/'scores';scores.mkdir(exist_ok=True)
    (scores/'locks').mkdir(exist_ok=True)
    net=Scorer(a.teacher_weights,a.threads)
    pending=[f'{i:04}' for i in range(a.start,a.end+1) if (i-a.start)%a.lanes==a.lane]
    while pending:
        progressed=False
        for key in pending.copy():
            with (scores/'locks'/f'{key}.lock').open('a') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if process(root,key,net,True):
                    pending.remove(key);progressed=True;print(f'committed {key}',flush=True)
        if pending and not progressed:
            if a.once:break
            time.sleep(a.poll)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--start',type=int,required=True);p.add_argument('--end',type=int,required=True)
    p.add_argument('--lane',type=int,default=0);p.add_argument('--lanes',type=int,default=1)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--teacher-weights',type=Path)
    p.add_argument('--once',action='store_true');p.add_argument('--poll',type=float,default=3)
    a=p.parse_args()
    if not 1<=a.start<=a.end or not 0<=a.lane<a.lanes:raise SystemExit('Invalid stage or lane')
    run(a)
