"""Secondary optical replay of static near points, scored on a motor-time render."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'north-star-wide-adc-servo-optics-v1'))
import score_tracks as st
sys.path.insert(0,str(H.parent/'north-star-motor-time-tracks-dev-v1'))
from score import trace
st.NATIVE=H
D=st.read(H/'design.json')

def run(job):
    spec,cpu,out=job
    os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    route=spec['clip_id'];arms=D['arms']
    sources={a:st.load_case(route,a) for a in arms}
    actual={};summaries=[]
    for arm in arms:
        path=H/'cases'/(route+'-'+arm)
        events=st.read(path/'events.json')
        sel={a['selected']:a for a in events['acts'] if a['selected'] is not None}
        assert sorted(sel)==list(range(72))
        with np.load(path/'vision/motor-rgb.npz') as z:
            assert z['frame_id'].tolist()==list(range(72))
            assert st.fp(z['rgb'])==sources[arm]['hash']['post']
        with np.load(path/'physics/trajectory.npz') as z,np.load(path/'physical-target.npz') as w,np.load(path/'wall-clock.npz') as cl:
            actual[arm]=dict(pos=z['camera_position_m'][0],rot=Rotation.from_quat(z['camera_orientation_wxyz'][0][:,[1,2,3,0]]).as_matrix(),
                             obj=w['measured_xyz'],sel=sel,t=cl['time_s'],host=cl['host_s'])
    view=st.make_view(D,spec['scene_seed']);view.lens[:2]=st.F
    for first in st.WINDOWS:
        xyz,tags=st.landmarks(sources['hold'],first)
        support=[st.track(sources[a],first,xyz,tags) for a in arms]
        mask=support[0]['eligible'] & support[1]['eligible'];xyz=xyz[mask];tags=tags[mask]
        counts=dict(first=first,eligible=len(xyz),arms={})
        for a in arms:
            data=sources[a];act=actual[a];rows=[]
            if len(xyz):
                sl=slice(first,first+12)
                local=np.einsum('tnp,tpk->tnk',xyz[None]-data['pos'][sl,None],data['rot'][sl])
                tr=(st.CENTER-st.F*local[...,1:]/local[...,:1]).astype('f4')
                xy,alive=trace(data['gray']['post'][sl],tr)
                for j in range(12):
                    i=first+j;r=act['sel'][i];k=round(r['sim']*200)
                    st.geometry(D,view,act['obj'][k]);view.paint(act['pos'][k],act['rot'][k])
                    local_use=(xyz-act['pos'][k])@act['rot'][k]
                    uv=st.CENTER-st.F*local_use[:,1:]/np.maximum(.1,local_use[:,:1])
                    xx,yy=np.rint(uv).astype(int).T
                    valid=(xx>=8)&(xx<376)&(yy>=8)&(yy<208)&(local_use[:,0]>.1)
                    xx=np.clip(xx,0,383);yy=np.clip(yy,0,215)
                    valid &= (view.ids[yy,xx]==tags)&(abs(view.depth[yy,xx]-local_use[:,0])<=.035+.03*local_use[:,0])
                    c=np.interp((i+.5)/30,act['t'],act['host'])
                    horizon=r['poll_host']-c
                    adjusted=xy[j].copy()
                    if j and 0<=horizon<=.05:
                        pc=np.interp((i-.5)/30,act['t'],act['host']);dt=c-pc
                        if 0<dt<=.070:
                            use=alive[j]&alive[j-1];adjusted[use]+=(xy[j,use]-xy[j-1,use])*horizon/dt
                    result=dict(i=i,visible=int(valid.sum()),retained=int((valid&alive[j]).sum()))
                    for label,obs in [('hold',xy[j]),('linear',adjusted)]:
                        e=np.minimum(np.linalg.norm(obs-uv,axis=1)*st.SCALE,2.);e[~alive[j]]=2.
                        result[label+'_sum']=float(e[valid].sum())
                    rows.append(result)
            counts['arms'][a]=rows
        summaries.append(counts)
    out.mkdir(parents=True,exist_ok=True)
    (out/(route+'.json')).write_text(json.dumps(summaries,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--cpus',default='23,25,27,29');a=p.parse_args()
    cpus=list(map(int,a.cpus.split(',')))
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
        list(pool.map(run,[(s,cpus[i%len(cpus)],a.out) for i,s in enumerate(D['clips'])]))
    agg={}
    for stage,sl in [('first60',slice(5)),('tail12',slice(5,None)),('all72',slice(None))]:
        windows=[x for s in D['clips'] for x in st.read(a.out/(s['clip_id']+'.json'))[sl]]
        agg[stage]=dict(windows=len(windows),supported_windows=sum(w['eligible']>0 for w in windows),common_anchors=sum(w['eligible'] for w in windows),arms={})
        for arm in D['arms']:
            rows=[r for w in windows for r in w['arms'][arm]];n=sum(r['visible'] for r in rows)
            agg[stage]['arms'][arm]=dict(visible=n,retained=sum(r['retained'] for r in rows),**{k:sum(r[k+'_sum'] for r in rows)/n for k in ('hold','linear')})
    (a.out/'results.json').write_text(json.dumps(agg,sort_keys=True,indent=2)+'\n')
