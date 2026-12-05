"""Evaluate frozen decoders on the entire GS20 trajectory, while physically separating optical truth from inference."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter_ns
import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent;RUNS=HERE.parent;ROOT=RUNS.parent
sys.path[:0]=[str(ROOT/'control_gs'),str(ROOT/'restoration')]
from restoration_gs import CORPUS,PREDICTIONS,RUN,load_network,rays,restore_frame
from stream_restore_gs import FastGSDecoder
from evaluate_feature_tracks import follow_tracks,reference_tracks
from paired_benchmark import CameraTrack

OLD=RUNS/'north-star-original-motion-range-v1'
THRESHOLD=1.9910740651307515
def read(p):return json.loads(p.read_text())
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n');tmp.replace(p)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rgbsha(a):return hashlib.sha256(a).hexdigest()
def gray(a):return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
def ms(a,b):
    e=(a.astype('f4')-b)**2
    return [float(v.mean(dtype='f8')) for v in (e,e[8:-8,8:-8])]
def photodb(m):return float(10*np.log10(255**2/m)) if m else None

def physical_range(pose,centers):
    u,v=np.meshgrid(np.array([.25,.50,.75])*383,np.array([.25,.50,.75])*215)
    rays=.75*np.column_stack((np.ones(9),(191.5-u.ravel())/276.,(107.5-v.ravel())/276.))
    ts=centers[:,None]+np.linspace(-.01,.01,5)[None,:]
    xyz,rot=pose(ts.ravel());xyz=xyz.reshape(-1,5,3);rot=rot.reshape(-1,5,3,3)
    world=xyz[:,2,None,:]+np.einsum('tij,pj->tpi',rot[:,2],rays)
    local=np.einsum('tkpj,tkji->tkpi',world[:,None]-xyz[:,:,None],rot)
    q=276*local[:,:,:,1:]/local[:,:,:,:1]
    return np.quantile(np.linalg.norm(q[:,:,None]-q[:,None,:],axis=-1).max(axis=(1,2)),.9,axis=1)/2

def geometry(raw,sharp,zdepth,pose,centers,old):
    pos,rot=pose(centers);r=physical_range(pose,centers)
    np.testing.assert_allclose(r,old['ray'],rtol=0,atol=1.e-10)
    ground=[]
    for first in range(0,139,12):
        sl=slice(first,first+12);images=[gray(v) for v in sharp[sl]]
        truth,n,_=reference_tracks(images[0],zdepth[sl],pos[sl],rot[sl],max_depth=1.)
        ref=follow_tracks(images,truth,2.) if truth.shape[1] else None
        keep=ref[0][-1] if ref is not None else np.zeros(0,dtype=bool)
        oldw=old['windows'][first//12]
        assert (n,truth.shape[1],int(keep.sum()))==(oldw['detected'],oldw['geometric'],oldw['support'])
        speed=float(np.mean(r[sl]));assert abs(speed-oldw['ray'])<1.e-10
        m=dict(first=first,ray=speed,high=speed>=THRESHOLD,detected=int(n),geometric=truth.shape[1],support=int(keep.sum()),scores={})
        def scored(v):
            if not keep.any():return dict(epe=None,retention=None)
            held,err=v
            e=np.clip(np.nan_to_num(err[-1,keep]/2.,nan=2.),0,2)
            return dict(epe=float(e.mean(dtype='f8')),retention=float(held[-1,keep].mean()))
        m['scores']['sharp']=scored(ref)
        m['scores']['raw']=scored(follow_tracks([gray(v) for v in raw[sl]],truth,2.) if keep.any() else None)
        if keep.any():
            for method in ('sharp','raw'):
                for metric in ('epe','retention'):assert abs(m['scores'][method][metric]-oldw['scores'][method][metric])<1e-8
        ground.append((truth,keep,m))
    return ground

def finish(key,images,sharp,ground,dossier):
    assert len(images)==len(sharp)==150
    pp=[]
    for im,y in zip(images,sharp,strict=True):
        m=ms(im,y);pp.append(dict(sha=rgbsha(im),full=photodb(m[0]),crop=photodb(m[1])))
    for truth,keep,w in ground:
        if key in w['scores']:continue
        if not keep.any():ret=dict(epe=None,retention=None)
        else:
            first=w['first'];held,err=follow_tracks([gray(x) for x in images[first:first+12]],truth,2.)
            e=np.clip(np.nan_to_num(err[-1,keep]/2.,nan=2.),0,2)
            ret=dict(epe=float(e.mean(dtype='f8')),retention=float(held[-1,keep].mean()))
        w['scores'][key]=ret
    dossier[key]=pp

@torch.inference_mode()
def evaluate(spec,group,out,fast,nets,grid):
    key=spec['clip_id']
    old=read(OLD/'scores'/('corpus-'+key+'.json'))['data']['20']
    frame_path=CORPUS/spec['frames'];motion_path=CORPUS/spec['motion']
    assert sha(frame_path)==spec['artifact_sha256'][spec['frames']]
    assert sha(motion_path)==spec['inputs_sha256'][motion_path.name]
    with np.load(frame_path) as z:
        raw,sharp,depth=z['blur_20ms'],z['target'],z['depth_z_m']
        centers=z['reference_s'];assert np.array_equal(z['frame_id'],np.arange(150))
    with np.load(motion_path) as z:
        pose=CameraTrack(z['time_s'],z['camera_position_m'],z['camera_orientation_wxyz'])
    with np.load(PREDICTIONS/(key+'.npz')) as p:
        pred={k:p[k] for k in ('S_joint','C_joint','gyro')};np.testing.assert_allclose(p['ref_s'],centers,atol=1e-12,rtol=0)
        np.testing.assert_allclose(p['ready_s'],centers+.010,atol=1e-12,rtol=0)
        valid=p['history_valid'];assert all(not arr[~valid].any() for arr in pred.values())
    ground=geometry(raw,sharp,depth,pose,centers,old)
    clock=perf_counter_ns;pp={};cost=defaultdict(list)
    if group=='fast':
        finish('raw',raw,sharp,ground,pp)
        for i,item in enumerate(pp['raw']):
            for field,hist in (('full','psnr'),('crop','crop8')):
                got=item[field];expected=old[hist][i]
                if got is None:assert expected is None
                else:assert abs(got-expected)<1.e-8
        zero=np.zeros((5,6),'f4')
        def apply(a,i):
            field={'Fast0':None,'FastG':'gyro','FastS':'S_joint','FastC':'C_joint'}[a]
            return fast.restore(raw[i],zero if field is None else pred[field][i])
        modes=['Fast0','FastG','FastS','FastC']
    else:
        def apply(a,i):
            name,field={'RGB3':('rgb',None),'NetS':('shared','S_joint'),'NetC':('shared','C_joint')}[a]
            return restore_frame(raw,i,None if field is None else pred[field][i],grid,nets[name])
        modes=['RGB3','NetS','NetC']
    buffers={k:np.empty_like(raw) for k in modes}
    for i in range(150):
        order=i%len(modes)
        for name in modes[order:]+modes[:order]:
            t=clock();result=apply(name,i);lat=(clock()-t)/1e6;buffers[name][i]=result;cost[name].append(lat)
    for a in modes:finish(a,buffers[a],sharp,ground,pp)
    result=dict(clip=key,split=spec['split'],seed=spec['seed'],group=group,history_valid=valid.tolist(),centers_s=centers.tolist(),
                cutoff_s=(centers+.010).tolist(),photos=pp,windows=[w for _,_,w in ground])
    save(out/group/(key+'.json'),result);save(out/'timings'/(group+'-'+key+'.json'),cost)
    print(key,group,round(np.median(cost[modes[-1]]),3),flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('--group',required=True,choices=['fast','net']);a.add_argument('--lane',type=int,required=True);a.add_argument('--out',type=Path,default=HERE/'scores');a.add_argument('--clips',nargs='*');v=a.parse_args()
    cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
    meta=read(CORPUS/'manifest.json')['clips']
    specs=sorted((s for s in meta if s['split'] in ('test','validation')),key=lambda s:(s['split'],s['clip_id']))
    assert len(specs)==20 and len(set(s['seed'] for s in specs))==20
    fast=FastGSDecoder() if v.group=='fast' else None
    nets={s:load_network(RUN/(s+'.pt')) for s in ('rgb','shared')} if v.group=='net' else None
    grid=rays() if nets else None
    for n,s in enumerate(specs):
        if n%2==v.lane and (not v.clips or s['clip_id'] in v.clips):evaluate(s,v.group,v.out,fast,nets,grid)
if __name__=='__main__':main()
