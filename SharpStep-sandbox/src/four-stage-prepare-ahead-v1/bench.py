"""Test whether preparing row and blur maps before the exposure advances RGB delivery."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
sys.path.insert(0,str(RUNS/'four-stage-rates-optics-v1'))
from run import project_refs, track, psnr
from streams import StreamPredictor, Profile
import pipeline as op

ARMS={'A':('A',Profile()),'B-fast':('B',Profile()),'B-slow':('B',Profile(10,20,10,20,0))}
SCHEDULES=('late','early','same-forecast-after-raw')


def prepare(twist,expo):
    dx,dy=op.flow(twist)
    dt=op.ROW/(1.-op.READOUT/(op.HEIGHT-1)*dy)
    half=np.float32(expo/1000./np.sqrt(6.))
    ox,oy=dx*half,dy*half
    return op.X+dx*dt,op.Y+dy*dt,op.X+ox,op.Y+oy,op.X-ox,op.Y-oy


def restore(raw,maps,expo):
    def remap(image,j):
        return cv2.remap(image,maps[j],maps[j+1],cv2.INTER_LINEAR,borderMode=op.BORDER)
    geo=remap(raw,0)
    base=op.filter_rgb_exact(geo,1000.,expo)
    neighbors=cv2.addWeighted(remap(base,2),.5,remap(base,4),.5,0.)
    return cv2.addWeighted(base,1.35,neighbors,-.35,0.)


def run_one(model,mode,profile,schedule,c,d,k):
    lock=c-1/30
    start=perf_counter_ns()
    pre,_=model.predict(mode,lock,c,profile)
    expo=op.choose_ms(pre)
    if schedule=='early':
        maps=prepare(pre,expo)
    pre_ms=(perf_counter_ns()-start)/1e6
    raw=d['raw'+str(expo)][k]
    close=c+(8+expo)/2000.
    start=perf_counter_ns()
    if schedule=='late':
        twist,_=model.predict(mode,close,c,profile)
        geo,dx,dy=op.rectify(raw,twist)
        rgb=op.restore(geo,dx,dy,expo)
    else:
        if schedule=='same-forecast-after-raw':
            maps=prepare(pre,expo)
        rgb=restore(raw,maps,expo)
    packet=rgb.tobytes()
    post_ms=(perf_counter_ns()-start)/1e6
    assert len(packet)==216*384*3
    over=max(0.,pre_ms-(1000/30-(8+expo)/2))
    return rgb,dict(pre=pre_ms,post=post_ms,over=over,from_center=(8+expo)/2+over+post_ms)


def evaluate(route):
    with np.load(RUNS/'four-stage-rates-optics-v1/acquisitions'/f'{route}.npz') as archive:
        d={k:archive[k] for k in archive}
    model=StreamPredictor(route)
    truth=project_refs(d)
    keys=[(arm,schedule) for arm in ARMS for schedule in SCHEDULES]
    groups={name+'/'+s:dict(times=[],db=[],windows=[]) for name,s in keys}
    seq={k:[] for k in groups}
    order=np.random.default_rng(670318+route)
    for mode,profile in ARMS.values():
        t=d['time'][0]
        twist,_=model.predict(mode,t-1/30,t,profile)
        expo=op.choose_ms(twist);raw=d['raw'+str(expo)][0]
        geo,dx,dy=op.rectify(raw,twist)
        np.testing.assert_array_equal(restore(raw,prepare(twist,expo),expo),op.restore(geo,dx,dy,expo))
    for arm,schedule in keys:
        run_one(model,*ARMS[arm],schedule,d['time'][0],d,0)
    for k,c in enumerate(d['time']):
        references={}
        for repeat in range(3):
            for index in order.permutation(len(keys)):
                arm,schedule=keys[index]
                rgb,t=run_one(model,*ARMS[arm],schedule,c,d,k)
                label=arm+'/'+schedule
                groups[label]['times'].append([int(d['frame_id'][k]),repeat,t['pre'],t['post'],t['over'],t['from_center']])
                if schedule!='late' and repeat==0:
                    if arm in references: np.testing.assert_array_equal(rgb,references[arm])
                    else: references[arm]=rgb
                if repeat==0:
                    groups[label]['db'].append(psnr(rgb,d['sharp'][k]))
                    seq[label].append(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))
    for label,gray in seq.items():
        groups[label]['windows']=[track(gray[i:i+12],pts) for i,pts in zip((0,12),truth)]
    dest=HERE/'cases';dest.mkdir(exist_ok=True)
    (dest/f'{route}.json').write_text(json.dumps(groups,allow_nan=False)+'\n')


if __name__=='__main__':
    os.sched_setaffinity(0,{29});cv2.setNumThreads(1)
    for route in range(51,61):
        evaluate(route)
        print(route,flush=True)
