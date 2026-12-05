"""Apply the frozen specialist to disjoint consecutive GS20 observations and track real detected points."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=HERE.parent/'specialist-confirm'
sys.path.insert(0,str(HERE.parent/'image-noise-confirm'))
import capture_area as area
from render import Renderer,quadrature,save_npz,to_uint8,write_json
sys.path[:0]=[str(ROOT/'restoration'),str(ROOT)]
from evaluate_feature_tracks import grayscale,reference_tracks,follow_tracks,score_track_endpoints
sys.path.insert(0,str(HERE.parent/'student-restoration/heavy-specialist/portable'))
from scorer import Scorer,causal_fields,strength,CUTOFF
import cv2
cv2.setNumThreads(1)
SPECS=json.loads((DATA/'design.json').read_text())['clips'][:30]
OUT=('candidate','inverse','shuffled','photon','rgb_inverse','deepgyro')
METHODS=('sharp','noisy',*OUT)
CORES=(2,4,6,7)

def tracked(gray,truth):
    """Retain observed xy and validity, checking against the project tracker in every window."""
    n=truth.shape[1]
    current=truth[0,:,None].copy()
    valid=np.ones(n,dtype=bool)
    held=np.ones(n,dtype=bool)
    uv=np.full(truth.shape,np.nan,dtype='f4');uv[0]=truth[0]
    flags=np.zeros(truth.shape[:2],dtype='?');flags[0]=True
    fb=np.full((len(truth)-1,n),np.nan,dtype='f4')
    for j in range(1,len(truth)):
        if valid.any():
            opts=dict(winSize=(15,15),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,24,.002))
            nxt,forward,_=cv2.calcOpticalFlowPyrLK(gray[j-1],gray[j],current,None,**opts)
            rev,back,_=cv2.calcOpticalFlowPyrLK(gray[j],gray[j-1],nxt,None,**opts)
            fb[j-1]=np.linalg.norm(rev[:,0]-current[:,0],axis=1)
            valid &= forward[:,0].astype(bool)&back[:,0].astype(bool)&(fb[j-1]<=2.)
            uv[j,valid]=nxt[valid,0]
            delta=np.linalg.norm(uv[j]-truth[j],axis=1)
            held &= valid & (delta<=1.5)
            current=nxt
        flags[j]=held
    if n:
        a,b=follow_tracks(gray,truth,2.)
        np.testing.assert_array_equal(a,flags[1:])
        np.testing.assert_allclose(b,np.linalg.norm(uv[1:]-truth[1:],axis=-1),rtol=1e-6,atol=1e-7,equal_nan=True)
    return uv,flags,fb

def do_tracks(gray,depth,pos,rot):
    trace={};stats={};det={}
    for basis,limit in [('all',None),('near1',1.)]:
        truth,n,dist=reference_tracks(gray['sharp'][0],depth,pos,rot,max_depth=limit)
        det[basis]=dict(detected=int(n),visible=len(dist))
        trace[basis+'_truth']=truth;trace[basis+'_depth']=dist
        sets={'all':np.ones(len(dist),bool),'near4':dist<=4} if basis=='all' else {'near1':np.ones(len(dist),bool)}
        for m in METHODS:
            uv,held,fb=tracked(gray[m],truth)
            prefix=basis+'_'+m
            trace.update({prefix+'_uv':uv,prefix+'_held':held,prefix+'_fb':fb})
            if basis=='near1' and m=='sharp':sets['near1_sharp']=held[-1]
            drift=np.linalg.norm(uv[-1]-truth[-1],axis=1)/2
            capped=np.clip(np.nan_to_num(drift,nan=2.),0.,2.)
            for label,mask in sets.items():
                stats.setdefault(m,{})[label]=dict(n=int(mask.sum()),epe=float(capped[mask].mean()),
                              held_pct=float(100*held[-1,mask].mean())) if mask.any() else None
        if basis=='near1' and len(dist):
            alive,elig,errors=score_track_endpoints(gray,truth,2.,2.)
            np.testing.assert_array_equal(elig,sets['near1_sharp'])
            if elig.any():
                for m in METHODS:
                    np.testing.assert_allclose(np.mean(errors[m]),stats[m]['near1_sharp']['epe'],rtol=2e-6)
    return det,trace,stats

def route(spec,net,start):
    key=spec['clip_id'];stem=f'{key}-{start}'
    dest=HERE/'scores'/(stem+'.json')
    if dest.exists():return
    ids=np.arange(start,start+12)
    outcome=json.loads((DATA/'outcomes'/(key+'.json')).read_text())
    status=outcome['status']
    if status!='complete':
        needed=(ids[-1]+.5)/30+.010
        if outcome.get('last_s') is None or outcome['last_s']<needed:
            write_json(dest,dict(clip=key,first=start,status='missing window',native=outcome));return
    photo_ids=json.loads((DATA/'design.json').read_text())['frame_ids']
    assert not np.intersect1d(ids,photo_ids).size
    motion=DATA/'motion'/(key+'.npz')
    cam=Renderer(motion,spec['scene_seed'],True);area.HERE=HERE;area.correct(cam,key)
    assert json.loads((HERE/'geometry'/(key+'.json')).read_text())==json.loads((DATA/'geometry'/(key+'.json')).read_text())
    sensor=area.SpatialIntegrator(cam,2);centers=cam.centers[ids]
    pos,rot=cam.poses(centers);ts,w=quadrature(centers,20,48)
    with np.load(motion) as m:
        fields,count=causal_fields(m['time_s'],m['imu'],centers)
        t=m['time_s'].reshape(-1);assert np.all(t[count-1]<=centers+.010+1e-10)
    mag=np.array([strength(f) for f in fields]);gate=mag>=CUTOFF
    bank={k:[] for k in METHODS};depth=[]
    for j,i in enumerate(ids):
        sharp,clean=area.radiance(sensor,(pos[j],rot[j]),cam.poses(ts[j]),w)
        rng=np.random.default_rng([33005703,spec['seed'],int(i)])
        noisy=to_uint8((rng.poisson(clean*2500)+rng.normal(0.,3.,clean.shape))/2500)
        bank['sharp'].append(to_uint8(sharp));bank['noisy'].append(noisy)
        restored=net.predict(noisy,fields[j],OUT)
        if not gate[j]:
            for label in ('candidate','shuffled'):np.testing.assert_array_equal(restored['inverse'],restored[label])
        for k,v in restored.items():bank[k].append(v)
        cam.paint(pos[j],rot[j]);depth.append(cam.depth.copy())
    bank={k:np.stack(v) for k,v in bank.items()};depth=np.stack(depth)
    gray={k:grayscale(v) for k,v in bank.items()}
    det,trace,stats=do_tracks(gray,depth,pos,rot)
    for k,img in bank.items():
        if k!='sharp':
            mse=np.square(img.astype('f8')-bank['sharp']).mean(axis=(1,2,3))
            stats[k]['mse']=mse.tolist()
    orientation=dict(frame_id=ids,centers_s=centers,pose_origin=pos,pose_rotation=rot,imu_count=count,
                     imu_last_s=t[count-1],strong=gate,strength=mag,field=fields)
    save_npz(HERE/'images'/(stem+'.npz'),dict(**bank,**orientation))
    save_npz(HERE/'traces'/(stem+'.npz'),dict(**trace,frame_id=ids,strong=gate))
    write_json(dest,dict(clip=key,first=start,status='complete',primary=(start==(38 if int(key)<=15 else 98)),
                   strong_count=int(gate.sum()),gate=gate.tolist(),methods=stats,landmarks=det))
    print(stem,flush=True)

def lane(ix):
    os.sched_setaffinity(0,{CORES[ix]})
    net=Scorer(threads=1)
    for primary in (True,False):
        for spec in SPECS[ix::4]:
            first=38 if int(spec['clip_id'])<=15 else 98
            route(spec,net,first if primary else (98 if first==38 else 38))

if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
