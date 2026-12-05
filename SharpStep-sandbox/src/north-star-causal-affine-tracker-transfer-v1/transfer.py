"""Transfer the sealed RGB-only state machine; projection and qualification stay in this evaluator."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter_ns
import argparse, hashlib, json, os, sys

import cv2
import numpy as np

D=Path(__file__).resolve().parent
R=D.parent
SOURCE=R/'north-star-shutter-schedule-transfer-v1'
PRE=R/'north-star-causal-affine-tracker-dev-v1'
sys.path[:0]=[str(PRE),str(SOURCE)]
from tracker import PointTracker
from render_geometry import D as DESIGN,load
from score_board import reference_tracks,points,reproject,calibrated

STREAMS=('photon8','raw8','S','secondary68','primary94','raw2','photon2','H8_far','H8_near')
MODES=('original_LK','local_affine')
def rd(f):return json.loads(f.read_text())
def wr(f,v):
    f.parent.mkdir(exist_ok=True,parents=True)
    f.write_text(json.dumps(v,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n')
def estimate(gray,query,affine):
    tick=perf_counter_ns();est=PointTracker(gray[0],query,affine);tim=[(perf_counter_ns()-tick)*1.e-6];positions=[];valid=[];kinds=[]
    for frame in gray[1:]:
        tick=perf_counter_ns();x,v,labels=est.advance(frame);tim.append((perf_counter_ns()-tick)*1.e-6)
        positions.append(x);valid.append(v);kinds.append(labels)
    return np.stack(positions),np.stack(valid),np.stack(kinds),tim
def score(pos,valid,label,truth,detected):
    err=np.linalg.norm(pos-truth[1:],axis=-1)
    alive=(valid&(err<=1.5)).all(axis=0);cap=np.where(valid[-1],np.minimum(err[-1]/2.,2.),2.)
    n=len(cap);kept=int(alive.sum());total=float(cap.sum(dtype='f8'))
    return dict(n=n,retained=kept,loss_fb=int((~valid[-1]).sum()),epe=total/n if n else None,
        retention=kept/n if n else None, penalized_epe=(total+2*(detected-n))/detected if detected else None,
        penalized_retention=kept/detected if detected else None, accepted=int((label=='affine').sum()),
        fallback=int((label=='lk').sum()),lost_steps=int((label=='lost').sum()),
        track_hash=hashlib.sha256(pos.tobytes()+valid.tobytes()+label.tobytes()).hexdigest(),
        endpoint_errors=cap.tolist(),continuous_kept=alive.tolist())
def one(job):
    spec,scene,source,dest,cpu=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    name=spec['clip_id'];family=spec['family'];branch=spec['branch']
    geo=load(spec,source/scene);gt=np.load(source/scene/'images'/name/'sharp.npy')
    sup=rd(source/scene/(scene+'-support.json'))[family];original=rd(source/'scores'/scene/(name+'.json'))['m']
    own,detected,depth=reference_tracks(geo['gray']['sharp'][0],geo['depth'],geo['pos'],geo['rot'],max_depth=1.)
    mask=calibrated(geo['gray'],own);uv,world,id0=points(geo);rr,geo_mask=reproject(geo,world,id0)
    assert len(uv)==detected and len(depth)==sup['own'][branch]['visible'] and mask.sum()==sup['own'][branch]['eligible']
    i=np.array([pt['id'] for pt in sup['points']],dtype='i8')
    for j,pt in zip(i,sup['points']):
        assert geo_mask[j] and id0[j]==pt['surface_id'];np.testing.assert_allclose(world[j],pt['xyz'],atol=1e-12,rtol=0)
    groups={'own':own[:,mask],'common':rr[:,i]}
    trace=dict(family=family,branch=branch,scene=scene,name=name,frame_ids=list(range(spec['first_frame'],spec['first_frame']+12)),
               support=dict(detected=int(detected),own_visible=len(depth),own_qualified=int(mask.sum()),same_surface_visible=int(geo_mask.sum()),common=len(i)),
               xy0={k:v[0].tolist() for k,v in groups.items()},methods={})
    times={}
    with np.load(source/'output'/scene/(name+'.npz')) as bank:
        for k in STREAMS:
            rgb=bank[k];g=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in rgb]
            err=(rgb.astype('f4')-gt)**2
            photo={key:float(np.mean(10*np.log10(255**2/q.mean(axis=(1,2,3),dtype='f8')))) for key,q in [('full',err),('crop8',err[:,8:-8,8:-8])]}
            for key in photo:np.testing.assert_allclose(photo[key],original[k]['photo'][key],rtol=0,atol=1e-10)
            a=dict(photo=photo,rgb_hash=hashlib.sha256(rgb.tobytes()).hexdigest());times[k]={}
            for grp,true in groups.items():
                a[grp]={};times[k][grp]={}
                for m in MODES:
                    # RGB-derived greys, requested first-frame image positions, no world points or other truths in the backend.
                    x,v,l,tm=estimate(g,true[0].copy(),m=='local_affine');res=score(x,v,l,true,detected);a[grp][m]=res;times[k][grp][m]=tm
                    if m=='original_LK':
                        ref=original[k][grp];assert (res['n'],res['retained'])==(ref['eligible'],ref['retained'])
                        if res['n']:np.testing.assert_allclose([res['epe'],res['retention']],[ref['epe'],ref['retention']],atol=1e-9,rtol=0)
                        else:assert ref['epe'] is None
            trace['methods'][k]=a
    wr(dest/'scores'/scene/(name+'.json'),trace);wr(dest/'time'/scene/(name+'.json'),times)
    return scene+' '+name
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('dest',type=Path);p.add_argument('--cpus',default='23,25,27,29');args=p.parse_args()
    cs=list(map(int,args.cpus.split(',')));jobs=[(s,w,args.source.resolve(),args.dest.resolve(),cs[(i//1)%len(cs)]) for w in ('natural','board') for i,s in enumerate(DESIGN['clips'])]
    with ProcessPoolExecutor(len(cs)) as ex:
        for case in ex.map(one,jobs):print(case,flush=True)
