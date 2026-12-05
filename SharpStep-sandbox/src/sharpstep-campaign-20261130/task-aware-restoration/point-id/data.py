"""Input at birth is Photon RGB, a timestamp-causal gyro field and a detector. Labels never see geometry."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os,sys,json
import numpy as np
import cv2
HERE=Path(__file__).resolve().parent
TASK=HERE.parent;PROJ=HERE.parents[3];OLD=PROJ/'runs/sharpstep-campaign-20261128'
sys.path.insert(0,str(OLD/'image-noise-confirm'))
import capture_area as optics
from render import Renderer
from exposure_scene import FOCAL_PX,WIDTH
from evaluate_feature_tracks import reference_tracks
# Historical renderer imports an unrelated experiment.py by name.
import importlib.util
spec=importlib.util.spec_from_file_location("experiment",TASK/'experiment.py')
module=importlib.util.module_from_spec(spec);sys.modules["experiment"]=module;spec.loader.exec_module(module)
sys.path[:0]=[str(TASK/'landmark-policy'),str(TASK)]
from policy import describe,predict
from experiment import gaussian,gray
from preserve_photon_luminance import restore_color
CORES=(10,12,14)
PARAMS=[(win,lev) for win in (11,15,21,31) for lev in (2,3)]
SPECS=json.loads((PROJ/'runs/go2-gs-corpus-v1/design.json').read_text())['clips']
def detect(y):
    mask=np.zeros_like(y);mask[9:-9,9:-9]=255
    corners=cv2.goodFeaturesToTrack(y,maxCorners=96,qualityLevel=.02,minDistance=6,mask=mask)
    return corners[:,0].copy() if corners is not None else np.empty((0,2),'f4')
def streams(ph):
    yp=[gray(v) for v in ph]
    return [yp,[gaussian(y,1.) for y in yp],[gaussian(y,1.6) for y in yp]]
def follow(graystack,xy,win,lev):
    n=len(xy);frames=len(graystack)-1
    coords=np.zeros((frames,n,2),'f4');ok=np.zeros((frames,n),bool)
    if not n:return coords,ok
    cfg=dict(winSize=(win,win),maxLevel=lev,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,24,.002))
    current=np.ascontiguousarray(xy.reshape(-1,1,2),'f4')
    active=np.ones(n,bool)
    for i,(a,b) in enumerate(zip(graystack[:-1],graystack[1:])):
        nxt,forward,_=cv2.calcOpticalFlowPyrLK(a,b,current,None,**cfg)
        back,backward,_=cv2.calcOpticalFlowPyrLK(b,a,nxt,None,**cfg)
        active&=forward[:,0].astype(bool)&backward[:,0].astype(bool)&(np.linalg.norm(back[:,0]-current[:,0],axis=1)<=2.)
        coords[i]=nxt[:,0];ok[i]=active
        current=nxt
    return coords,ok
def grouped(views,born,labels,win,level):
    n=len(born);xy=np.zeros((len(views[0])-1,n,2),'f4');ok=np.zeros(xy.shape[:2],bool)
    for label,stream in enumerate(views):
        ix=np.flatnonzero(labels==label)
        if len(ix):xy[:,ix],ok[:,ix]=follow(stream,born[ix],win,level)
    return xy,ok
def geometry_after_tracking(born,depth,origins,rotations):
    h,w=depth.shape[1:];center=np.array([(w-1)/2,(h-1)/2]);focal=FOCAL_PX*w/WIDTH
    x,y=born.round().astype(int).T
    start=depth[0,y,x]
    base=np.column_stack((np.ones(len(born)),(center-born)/focal))*start[:,None]
    world=origins[0]+base@rotations[0].T
    local=np.einsum('tnp,tpk->tnk',world[None]-origins[:,None],rotations)
    truth=center-focal*local[...,1:]/local[...,:1].clip(min=.1)
    xi,yi=np.moveaxis(truth.round().astype(int),-1,0)
    inside=(xi>=8)&(xi<w-8)&(yi>=8)&(yi<h-8)&(local[...,0]>.1)
    nearest=depth[np.arange(len(depth))[:,None],yi.clip(0,h-1),xi.clip(0,w-1)]
    visible=(inside&(abs(nearest-local[...,0])<=.035+.03*local[...,0])).all(axis=0)
    return truth.astype('f4'),visible
def score(xy,ok,truth,visible):
    d=np.linalg.norm(xy-truth[1:],axis=-1)
    e=np.where(ok[-1],np.clip(d[-1]/2,0,2),2.)
    retained=(ok&(d<=1.5)).all(axis=0)
    return e[visible],retained[visible]
def route(s,split):
    k=s['clip_id'];corpus=PROJ/'runs/go2-gs-corpus-v1'
    motion=corpus/'motion'/f'{k}.npz'
    cam=Renderer(motion,s['scene_seed'],True);optics.HERE=HERE;optics.correct(cam,k)
    assert json.loads((HERE/'geometry'/f'{k}.json').read_text())==json.loads((TASK/'landmark-policy/geometry'/f'{k}.json').read_text())
    locked=json.loads((HERE/'FROZEN.json').read_text()) if split=='validation' else None
    for winstart in (38,98):
        p=HERE/'tracks'/f'{k}-{winstart}.npz'
        if p.exists():continue
        with np.load(TASK/'landmark-policy/images'/f'{k}-{winstart}.npz') as images:
            ph=images['photon'];guide=images['field'][0]
        views=streams(ph);born=detect(views[0][0]);X=describe(views[0][0],guide,born)
        labels=None
        if locked:
            pidx=PARAMS.index(tuple(locked['classical']['params']))
            models=locked['models']
            labels=np.stack([predict(models[name],X[:,:len(models[name]['mu'])]) for name in ('aligned','image','shuffle')])
            observed=[grouped(views,born,v,*PARAMS[pidx]) for v in labels]
            for a,b in zip(views[0],(gray(restore_color(v)) for v in ph)):np.testing.assert_array_equal(a,b)
        global_tracks=[[follow(stream,born,*cfg) for stream in views] for cfg in PARAMS]
        frames=np.arange(winstart,winstart+12)
        centers=cam.centers[frames];orig,rot=cam.poses(centers);depth=[]
        for o,r in zip(orig,rot):cam.paint(o,r);depth.append(cam.depth.copy())
        depth=np.stack(depth)
        truth,visible=geometry_after_tracking(born,depth,orig,rot)
        canonical,n,_=reference_tracks(views[0][0],depth,orig,rot)
        assert len(born)==n
        np.testing.assert_array_equal(canonical,truth[:,visible])
        all_scores=[[score(xy,ok,truth,visible) for xy,ok in traces] for traces in global_tracks]
        arrays=dict(features=X,visible=visible,points=born,
                    errors=np.array([[v[0] for v in row] for row in all_scores]),
                    retained=np.array([[v[1] for v in row] for row in all_scores]))
        if locked:
            deviations=[];status_mismatch=[];dyn_e=[];dyn_r=[]
            for (xy,ok),lab in zip(observed,labels):
                expected_xy=np.stack([global_tracks[pidx][l][0][:,j] for j,l in enumerate(lab)],axis=1)
                expected_ok=np.stack([global_tracks[pidx][l][1][:,j] for j,l in enumerate(lab)],axis=1)
                valid=ok&expected_ok
                deviations.append(float(np.max(np.abs(xy[valid]-expected_xy[valid]),initial=0)))
                status_mismatch.append(int(np.sum(ok!=expected_ok)))
                e,r=score(xy,ok,truth,visible);dyn_e.append(e);dyn_r.append(r)
            arrays.update(labels=labels,group_errors=np.stack(dyn_e),group_retained=np.stack(dyn_r),roundoff=deviations,status_mismatch=status_mismatch)
        np.savez_compressed(p,**arrays)
    print(k,flush=True)
def lane(i,split):
    os.sched_setaffinity(0,{CORES[i]});cv2.setNumThreads(1)
    for s in [s for s in SPECS if s['split']==split][i::3]:route(s,split)
if __name__=='__main__':
    split=sys.argv[1];assert split in ('train','validation')
    if split=='validation':assert (HERE/'FROZEN.json').exists()
    with ProcessPoolExecutor(3) as p:list(p.map(lane,range(3),[split]*3))
