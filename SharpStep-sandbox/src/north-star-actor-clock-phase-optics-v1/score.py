"""World-point and photometric comparison at the actual optical and external nominal center."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

H=Path(__file__).resolve().parent
R=H.parent;SRC=R/'north-star-actor-clock-phase-dev-v1'
sys.path.insert(0,str(R/'north-star-wide-adc-servo-optics-v1'))
import score_tracks as st
sys.path.insert(0,str(R/'north-star-wide-adc-phase-optics-dev-v1'))
from measure import render_times
ARMS=('hold0','linear0','holdp','linearp')

def save(p,x):
    p.write_text(json.dumps(x,indent=1,sort_keys=True,allow_nan=False)+'\n')
def load(d,spec,arm):
    path=SRC/'cases'/(spec['clip_id']+'-'+arm)
    assert (path/'finished.txt').exists()
    with np.load(path/'vision/frames.npz') as f,np.load(path/'physical-target.npz') as m,np.load(path/'physics/trajectory.npz') as z,np.load(path/'vision/motor-rgb.npz') as bus:
        raw,post,center,tt=f['raw'],f['enhanced'],f['centers_s'],f['subframe_s']
        fids=bus['frame_id'];np.testing.assert_array_equal(bus['rgb'],post[fids])
        mt,xyz=m['time_s'],m['measured_xyz']
        t,pos,q=z['time_s'],z['camera_position_m'][0],z['camera_orientation_wxyz'][0]
        np.testing.assert_array_equal(t,mt)
    common=(np.arange(72)+.5)/30
    phase=.00925 if arm.endswith('p') else 0
    np.testing.assert_allclose(center,common+phase,rtol=0,atol=1e-12)
    np.testing.assert_allclose(tt,center[:,None]+((np.arange(24)+.5)/24-.5)*.008,rtol=0,atol=1e-12)
    ids=set(map(int,fids))
    ev=st.read(path/'events.json')
    assert [a['selected'] for a in ev['acts'] if a['selected'] is not None]==list(fids)
    for i,fr in enumerate(ev['frames']):
        assert abs(fr['center_s']-center[i])<1e-12 and fr['exposure_ms']==8 and set(fr['levels'])=={1000}
    data={};photo={}
    for clock,ct in [('own',center),('common',common)]:
        if clock=='common' and phase==0:
            data[clock]=data['own'];photo[clock]=photo['own'];continue
        geom,ps,hashes,sharp=render_times(d,spec,'neutral',path,ct,raw,post,t,pos,q,mt,xyz,lambda ts:d['target_rgb'])
        data[clock]=geom;photo[clock]=ps
    return data,photo,dict(receipts=len(ids),missing=sorted(set(range(72))-ids),
             first60=sum(i in ids for i in range(60)),complete_windows=sum(all(i in ids for i in range(j,j+12)) for j in range(0,60,12)))

def calculate(job):
    spec,d,cpu,out=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    sets={a:load(d,spec,a) for a in ARMS};clocks={}
    for clock in ('own','common'):
        geom={a:sets[a][0][clock] for a in ARMS};windows=[]
        for j in st.WINDOWS:
            xyz,tags=st.landmarks(sets['hold0'][0]['own'],j)
            result=st.score_window(xyz,tags,geom,j)
            result.pop('world_xyz');result.pop('ids');windows.append(result)
        phot={a:sets[a][1][clock]['post'] for a in ARMS}
        clocks[clock]=dict(windows=windows,photo=phot)
    out.mkdir(parents=True,exist_ok=True)
    save(out/(spec['clip_id']+'.json'),dict(route=spec['clip_id'],clocks=clocks,receipts={a:sets[a][2] for a in ARMS}))

def aggregate(results):
    summary={}
    for clock in ('own','common'):
        summary[clock]={}
        for stage,sl,fs in [('first60',slice(5),slice(60)),('tail12',slice(5,None),slice(60,72)),('all72',slice(None),slice(72))]:
            windows=[w for row in results for w in row['clocks'][clock]['windows'][sl]]
            counts={k:sum(w[k] for w in windows) for k in ('initial','common_sharp','common_visible')}
            arms={}
            for a in ARMS:
                scored=[w for w in windows if w['common_sharp']]
                get=lambda w,metric:w['arms'][a]['scores']['post'][metric]
                arms[a]={key:float(np.mean([get(w,key) for w in scored])) if scored else None for key in ('epe','retention')}
                for key in ('full','crop8'):
                    arms[a][key]=float(np.mean([v for row in results for v in row['clocks'][clock]['photo'][a][key][fs]]))
            summary[clock][stage]=dict(windows=len(windows),supported=sum(w['common_sharp']>0 for w in windows),**counts,arms=arms)
    return summary
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--cpus',default='23,25');a=ap.parse_args()
    cpus=list(map(int,a.cpus.split(',')));d=st.read(SRC/'design.json')
    specs=[s for s in d['clips'] if s['clip_id'].startswith('clock-phase-prospect-')]
    assert len(specs)==2
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(calculate,[(s,d,cpus[i%len(cpus)],a.out) for i,s in enumerate(specs)]))
    results=[st.read(a.out/(s['clip_id']+'.json')) for s in specs]
    save(a.out/'results.json',dict(metrics=aggregate(results),per_route={r['route']:aggregate([r]) for r in results},
          receipts={row['route']:row['receipts'] for row in results}))
