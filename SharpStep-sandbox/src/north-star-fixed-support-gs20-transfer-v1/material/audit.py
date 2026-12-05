"""Continuous nearest-hit test against the original finite scene plus captured raster ID and surface."""
import argparse
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate import ORIGINAL,BASELINE,read,dump,source_queries,clip_window,CameraTrack
from summarize import group,THRESHOLD

def geometry(projected,world,poses,rot,dep,ids,scene):
    split=len(world);mask=np.ones(split,bool)
    room=np.array(scene['bounds_min_m']+scene['bounds_max_m'])
    boxes=[np.array(ob['min_m']+ob['max_m']) for ob in scene['objects']]
    ext={i:room for i in (1,2,6)} | {k+3:b for k,b in enumerate(boxes)}
    ori=np.array(scene['world_origin_m']);rotation=np.array(scene['scene_to_world_R'])
    named=(world-ori)@rotation;x0,y0=projected[0].round().astype(int).T
    tag=ids[0,y0,x0]
    if not split:return mask,mask,mask,0.
    extent=np.stack([ext[k] for k in tag])
    side=np.argmin(abs(np.concatenate([named,named],axis=1)-extent),axis=1)
    axis=side%3;plane=extent[np.arange(split),side]
    np.testing.assert_allclose(named[np.arange(split),axis],plane,rtol=0,atol=.0001)
    continuous=mask.copy();raster=mask.copy();sameid=mask.copy();first_err=0.
    for j in range(12):
        origin=(poses[j]-ori)@rotation;direction=named-origin
        nz=np.where(abs(direction)>1e-14,direction,np.copysign(1.e-14,direction))
        far=np.where(nz>0,(room[3:]-origin)/nz,(room[:3]-origin)/nz)
        best=far.min(1);k=far.argmin(1)
        name=np.where((k==2)&(direction[:,2]<0),1,np.where((k==0)&(direction[:,0]>0),2,6))
        for i,b in enumerate(boxes):
            s=(b[:3]-origin)/nz;q=(b[3:]-origin)/nz
            near=np.minimum(s,q).max(1);last=np.maximum(s,q).min(1)
            take=(near>0)&(near<=last)&(near<best)
            best=np.where(take,near,best);name=np.where(take,i+3,name)
        err=np.linalg.norm(direction,axis=1)*abs(best-1)
        ray=(name==tag)&(err<=.0001);continuous&=ray
        u,v=projected[j].round().astype(int).T
        assert np.all((u>=0)&(u<384)&(v>=0)&(v<216))
        zb=dep[j,v,u];global_ray=np.stack([np.ones(split),(191.5-u)/276.,(107.5-v)/276.],axis=1)@rot[j].T
        observed=(poses[j]+zb[:,None]*global_ray-ori)@rotation
        sameid&=ids[j,v,u]==tag
        rast=(ids[j,v,u]==tag)&(abs(observed[np.arange(split),axis]-plane)<=.0001);raster&=rast
        if j==0:
            first_err=float(max(err));assert np.all(ray) and np.all(rast)
    return continuous,raster,sameid,first_err

def one(spec,out):
    key=spec['clip_id'];old=read(BASELINE/'canonical/scores'/(key+'.json'))
    scene=read(ORIGINAL/spec['scene']);test=spec['split']=='test'
    with np.load(ORIGINAL/spec['motion']) as m:
        interp=CameraTrack(m['time_s'],m['camera_position_m'],m['camera_orientation_wxyz'])
    with np.load(ORIGINAL/spec['frames']) as a:
        poses,rot=interp(a['reference_s']);dep=a['depth_z_m'];ids=a['object_id']
        if test:rgb=a['blur_20ms'];sharp=a['target']
    result=[];metrics=[]
    for w in old['windows']:
        first=w['first'];sp=slice(first,first+12)
        query=np.array(w['xy0'],dtype=np.float32).reshape(-1,2)
        x,y=query.round().astype(int).T
        ray=np.stack([np.ones(len(query)),(191.5-x)/276.,(107.5-y)/276.],axis=1)
        world=poses[first]+(ray*dep[first,y,x,None])@rot[first].T
        local=np.einsum('tni,tij->tnj',world[None]-poses[sp,None],rot[sp])
        truth=(np.array([191.5,107.5])-276*local[:,:,1:]/np.maximum(.1,local[:,:,:1])).astype('f4')
        continuous,raster,sameid,maxerr=geometry(truth,world,poses[sp],rot[sp],dep[sp],ids[sp],scene)
        strict=continuous&raster;n=len(strict)
        assert n==w['eligible']
        result.append(dict(first=first,ray=w['ray'],qualified=n,id_matches=int(sameid.sum()),
                           analytic=int(continuous.sum()),raster_face=int(raster.sum()),strict=int(strict.sum()),
                           strict_mask=strict.tolist(),first_max_m=maxerr))
        if test:
            raw=[cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) for a in rgb[sp]]
            allq=source_queries(cv2.cvtColor(sharp[first],cv2.COLOR_RGB2GRAY),dep[first]);keymap={tuple(a):i for i,a in enumerate(allq.astype(int))}
            idx=np.array([keymap[tuple(a)] for a in query[strict].round().astype(int)],dtype=int)
            ref={**w,'streams':{'raw':{}}}
            for k in ('LK','affine'):
                other=w['streams']['raw'][k]
                ref['streams']['raw'][k]={key:np.asarray(other[key])[strict] for key in ('continuous_kept','endpoint_errors')}
            stats=clip_window(raw,truth[:,strict],allq,idx,ref,dict(updates=[]))
            metrics.append(stats)
    dump(out/'material'/ 'by-route'/(key+'.json'),dict(clip=key,split=spec['split'],identity=result,windows=metrics))

def lane(arg):
    specs,out,cpu=arg;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    for spec in specs:one(spec,out)
def summarize(out):
    rows=[read(f) for f in sorted((out/'material/by-route').glob('*.json'))];assert len(rows)==60
    obj={}
    for split in ('train','validation','test'):
        clips=[row for row in rows if row['split']==split];sub={}
        for name,filt in [('all',lambda v:True),('high',lambda v:v>=THRESHOLD),('low',lambda v:v<THRESHOLD)]:
            windows=[w for r in clips for w in r['identity'] if filt(w['ray'])]
            sub[name]={k:sum(w[k] for w in windows) for k in ('qualified','id_matches','analytic','raster_face','strict')}
            sub[name]['windows']=len(windows);sub[name]['supported']=sum(w['strict']>0 for w in windows)
            sub[name]['max_start_ray_error_m']=max(w['first_max_m'] for w in windows)
            if split=='test':sub[name]['optics']=group(clips,filt)
        obj[split]=sub
    dump(out/'material/results.json',obj)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--cpus',default='23,25,27,29');p.add_argument('--splits',nargs='+',default=['test','validation','train']);p.add_argument('--summarize',action='store_true')
    a=p.parse_args()
    if a.summarize:summarize(a.out)
    else:
        data=read(ORIGINAL/'manifest.json')['clips'];specs=[s for b in a.splits for s in data if s['split']==b];cpus=list(map(int,a.cpus.split(',')))
        with ProcessPoolExecutor(len(cpus)) as ex:list(ex.map(lane,[(specs[i::len(cpus)],a.out.resolve(),cpu) for i,cpu in enumerate(cpus)]))
