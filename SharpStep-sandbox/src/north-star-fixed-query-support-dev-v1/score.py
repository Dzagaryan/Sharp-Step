"""The scorer owns geometry and receipts; the deployed tracker accepts first-image coordinates and grayscale only."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns

import cv2
import numpy as np
from support import SupportTracker

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
sys.path.insert(0,str(RUNS/'north-star-ready-point-near-optics-v1'))
import measure
from world import make_view

SETS={
    'fusion': ('north-star-fusion-native-confirm-v1','north-star-fusion-prospective-near-optics-v1','ready-lk'),
    'dense': ('north-star-dense-point-native-confirm-v1','north-star-dense-prospective-near-optics-v1','ready-old_lk')
}
METHODS=('lk','affine','fusion','support')
SCALES={'width192':.5,'calibrated':.625}
def read(path):
    return json.loads(path.read_text())
def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')

def world_at(g,j,screen):
    h,w=g['ids'][j].shape
    uv=np.rint(screen).astype(int)
    x=np.clip(uv[...,0],0,w-1);y=np.clip(uv[...,1],0,h-1)
    rays=np.stack([np.ones_like(x), (191.5-x)/220.8,(107.5-y)/220.8],axis=-1)
    z=g['depth'][j,y,x]
    xyz=g['pos'][j]+(rays@ g['rot'][j].T)*z[...,None]
    mat=g['ids'][j,y,x]
    return xyz,mat,(x==uv[...,0]) & (y==uv[...,1])
def face(view,xyz,mat):
    ext=np.array([view.boxes[m-3] if m in (4,5) else view.bounds for m in mat])
    a=np.argmin(abs(np.concatenate((xyz,xyz),axis=1)-ext),axis=1)
    coord=ext[np.arange(len(xyz)),a]
    axis=a%3
    assert np.max(abs(xyz[np.arange(len(xyz)),axis]-coord),initial=0)<.0001
    return axis,coord
def same_face(first_xyz,first_mat,coord,axis,tags):
    v=np.take_along_axis(first_xyz,axis[:,None,None].repeat(first_xyz.shape[1],axis=1),axis=2)[...,0]
    return (abs(v-coord[:,None])<.002)&(first_mat==tags[:,None])

def score_window(g,w,view,arm,times,validate):
    start=w['first'];xyz=np.array(w['world_xyz']).reshape(-1,3);tags=np.array(w['surface'])
    path=w['paths'][arm];common=np.array(w['common'],bool);own=np.array(path['eligible'],bool)
    visible=np.array(path['visible'],bool)
    truth=measure.projection(g,start,xyz);gray=g['gray']['post'][start:start+12]
    if not len(xyz):
        return dict(first=start,initial=0,common=0,own=0,receipt=path['all_receipts'],scales={},identity={})
    track=SupportTracker(gray[0],truth[0].astype(np.float32))
    assert np.max(abs(track.query-truth[0]),initial=0)<2e-5
    axis,coord=face(view,xyz,tags)
    spos,smat,sin=world_at(g,start,track.source[track.slot])
    first_same=same_face(spos,smat,coord,axis,tags)&sin
    err={k:[] for k in METHODS};status={k:[] for k in METHODS}
    provenance=hashlib.sha256()
    ident=dict(updates=0,accepted=0,accepted_with_direct=0,accepted_members=0,
               both_same_face=0,strict_majority=0,all_members_same_face=0,
               endpoint_hidden_in_frame=0,declared_on_hidden=0,corrected_on_hidden=0)
    for j in range(1,12):
        then=perf_counter_ns();prediction,valid,d=track.advance(gray[j]);times.append((len(xyz),(perf_counter_ns()-then)/1e6))
        members=d['inliers']&d['used'][:,None]&common[:,None]
        cpos,cmat,cin=world_at(g,start+j,d['features'][track.slot])
        both=first_same & same_face(cpos,cmat,coord,axis,tags) & cin
        same=(both&members).sum(1);num=members.sum(1)
        ident['updates']+=int(common.sum());ident['accepted']+=int((d['used']&common).sum())
        ident['accepted_with_direct']+=int((d['used']&common&d['direct']).sum())
        ident['accepted_members']+=int(num.sum());ident['both_same_face']+=int(same.sum())
        ident['strict_majority']+=int((2*same>num).sum());ident['all_members_same_face']+=int(((same==num)&(num>0)).sum())
        # Geometric identity at the fixed named point. Hidden/outside queries are never used as ground truth by tracker.
        if j==11:
            on_world,center_mat,inside=world_at(g,start+j,truth[j])
            delta=xyz-g['pos'][start+j];z=(delta@g['rot'][start+j])[:,0]
            observed=(on_world-g['pos'][start+j])@g['rot'][start+j]
            hidden=inside & (z>.1) & ((center_mat!=tags)|(abs(observed[:,0]-z)>.035+.03*z))
            ident['endpoint_hidden_in_frame']=int(hidden.sum())
            ident['declared_on_hidden']=int((hidden&valid).sum())
            ident['corrected_on_hidden']=int((hidden&d['used']).sum())
        for method,p,ok in (('lk',d['lk'],d['lk_valid']),('affine',d['affine'],d['affine_valid']),('fusion',d['fusion'],d['lk_valid']),('support',prediction,valid)):
            e=np.linalg.norm(p-truth[j],axis=1)
            if not np.isfinite(e[ok]).all():raise ValueError('nonfinite valid prediction')
            err[method].append(e);status[method].append(ok.copy())
        provenance.update(prediction.tobytes()+valid.tobytes()+d['used'].tobytes())
    result={}
    for s,scale in SCALES.items():
        out={}
        for method in METHODS:
            e=np.array(err[method])*scale;ok=np.array(status[method])
            endpoint=np.where(ok[-1],np.minimum(2.,e[-1]),2.)
            kept=(ok&(e<=.75)).all(0)
            archived=path['streams']['post'].get(method)
            if archived and validate:
                expected=archived['scales'][s]
                np.testing.assert_allclose(np.asarray(expected['endpoint'])[visible],endpoint[visible],rtol=0,atol=3e-5)
                np.testing.assert_array_equal(np.asarray(expected['kept'])[visible],kept[visible])
            good=own & bool(path['all_receipts'])
            endpoint=np.where(good,endpoint,2.);kept=good & kept
            out[method]={}
            for key,mask in [('common',common),('all_assigned',np.ones(len(xyz),bool))]:
                out[method][key]=None if not mask.any() else [float(endpoint[mask].mean()),float(kept[mask].mean())]
        result[s]=out
    return dict(first=start,initial=len(xyz),common=int(common.sum()),own=int(own.sum()),receipt=path['all_receipts'],
                identity=ident,scales=result,coordinates_sha256=provenance.hexdigest())

def run(job):
    group,name,cpu,out=job
    os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    source,external,arm=SETS[group];measure.NATIVE=RUNS/source
    old=read(RUNS/external/'scores'/(name+'.json'))
    g,ids=measure.load(name,arm)
    assert all(old['image_hashes'][arm][k]==g['hash'][k] for k in ('post','raw','pos','rot','target','sharp'))
    assert list(old['receipts'][arm])==ids
    plan=read(RUNS/source/'design.json');c=next(c for c in plan['clips'] if c['clip_id']==name)
    view=make_view(plan,c['scene_seed'])
    times=[];windows=[]
    for w in old['windows'][:5]:
        windows.append(score_window(g,w,view,arm,times,True))
    assert [w['first'] for w in windows]==[0,12,24,36,48]
    dump(out/'scores'/(name+'.json'),dict(group=group,name=name,windows=windows,photo={k:float(np.mean(g['photo']['post'][k][:60])) for k in ('full','crop8')},image_hash=g['hash']['post'],motor_receipts=sum(i<60 for i in ids)))
    dump(out/'timing'/(name+'.json'),times)

def main(out,cpus):
    jobs=[]
    for group,(source,_,_) in SETS.items():
        primary=[c['clip_id'] for c in read(RUNS/source/'design.json')['clips'] if not c.get('repeat',False)]
        assert len(primary)==(12 if group=='fusion' else 6)
        jobs.extend((group,n,cpus[len(jobs)%len(cpus)],out) for n in primary)
    def partitions():
        return [ [(g,n,cpus[i],o) for g,n,_,o in jobs[i::len(cpus)]] for i in range(len(cpus))]
    with ProcessPoolExecutor(max_workers=len(cpus)) as pool:list(pool.map(lane,partitions()))
def lane(jobs):
    for job in jobs:run(job)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--cpus',default='23,25,27,29')
    a=p.parse_args();main(a.out.resolve(),list(map(int,a.cpus.split(','))))
