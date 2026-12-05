"""Factor motion during exposure and sensor noise on fixed historic visual tracks."""
from pathlib import Path
import json,sys,os,hashlib
from concurrent.futures import ProcessPoolExecutor,Future
from unittest.mock import patch
import numpy as np
import cv2
from scipy.spatial.transform import Rotation,Slerp

ROOT=Path(__file__).resolve().parent
RUNS=ROOT.parent;STAND=RUNS.parent;SRC=RUNS/'north-star-preview-confirm-v1';OLD=RUNS/'north-star-preview-psf-v1'
sys.path[:0]=[str(STAND/'control_gs'),str(STAND/'restoration'),str(RUNS/'north-star-collider-scene-dev-v1'),str(RUNS/'north-star-wall-clock-v1')]
import scene_v2,gather_launcher
from tile_noise import TileNoise
from render import Renderer,to_uint8
from evaluate_feature_tracks import grayscale,reference_tracks,follow_tracks
cv2.setNumThreads(1)
IDS=np.arange(30,48);STARTS=(30,36);BRANCHES=('positive','negative','hold')
CASES=json.loads((SRC/'design.json').read_text())['clips']
FIELDS=('raw','photon','sharp_all','sharp_noisy','blur_clean')
SUPPORT=('original','visible','grid')
CPUS=(28,29)


def h(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')


def grid_tracks(depth,p,r,gray):
    y,x=np.mgrid[12:depth.shape[1]-9:12,12:depth.shape[2]-9:12]
    keep=depth[0,y,x]<=1
    corners=np.column_stack((x[keep],y[keep])).astype('f4')
    if len(corners)>96:corners=corners[np.rint(np.linspace(0,len(corners)-1,96)).astype(int)]
    value=corners[:,None,:] if len(corners) else None
    # Same exact geometric projector as the baseline; input points from a fixed grid.
    with patch.object(cv2,'goodFeaturesToTrack',lambda *args,**kwargs:value):
        return reference_tracks(gray,depth,p,r,max_depth=1.)


def score_window(images,depth,p,r,first):
    actual={k:list(v) for k,v in images.items()}
    for bg in ('raw','photon'):
        for tag,idx in [('first',0),('last',11),('f36',36-first)]:
            arm=bg+'_'+tag
            actual[arm]=actual[bg].copy();actual[arm][idx]=actual['sharp_all'][idx]
    # A mixed image is a direct replacement at a named time; share underlying arrays.
    cache={id(im):cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for seq in actual.values() for im in seq}
    gray={k:[cache[id(im)] for im in v] for k,v in actual.items()}
    sharp=gray['sharp_all']
    known,n,_=reference_tracks(sharp[0],depth,p,r,max_depth=1.)
    gr,n_grid,_=grid_tracks(depth,p,r,sharp[0])
    out={}
    for typ,track,count in [('original',known,n),('grid',gr,n_grid)]:
        obs={k:follow_tracks(seq,track,2.) for k,seq in gray.items()} if track.shape[1] else {}
        groups=[('grid',np.ones(gr.shape[1],bool))] if typ=='grid' else [('visible',np.ones(known.shape[1],bool)),('original',obs['sharp_all'][0][-1] if obs else np.zeros(0,bool))]
        for name,mask in groups:
            methods={}
            for arm,(alive,drift) in obs.items():
                vals=np.clip(np.nan_to_num(drift[-1,mask]/2.,nan=2.),0.,2.)
                methods[arm]=dict(epe_px192=float(np.mean(vals.astype('f8'))) if vals.size else None,
                    retained=int(alive[-1,mask].sum()),eligible=int(mask.sum()),endpoints_px192=vals.tolist())
            out[name]=dict(detected=int(count),visible=int(track.shape[1]),eligible=int(mask.sum()),methods=methods)
    phot={}
    target=np.stack(actual['sharp_all']).astype('f8')
    for arm,seq in actual.items():
        squared=(np.stack(seq).astype('f8')-target)**2
        stats={}
        for label,sq in [('full',squared),('crop8',squared[:,8:-8,8:-8])]:
            mse=sq.mean(axis=(1,2,3));total=float(np.mean(mse));finite=mse>0
            stats[label]=dict(mse=total,pooled_db=float(10*np.log10(255**2/total)) if total else None,
                exact_frames=int((~finite).sum()),frame_mean_db=float(np.mean(10*np.log10(255**2/mse))) if finite.all() else None)
        phot[arm]=stats
    return dict(support=out,photo=phot)


def noise_at(noise,i,linear):
    ready=Future();ready.set_result(noise.read(i,8));noise.pregenerated[i]=ready
    return noise.acquire(linear,i,8)


def work(job):
    seq,spec,branch=job
    os.sched_setaffinity(0,{CPUS[seq%2]});scene_v2.install_renderer()
    cid=spec['clip_id'];case=SRC/'cases'/f'{cid}-{branch}';vis=case/'vision'
    with np.load(vis/'photon-rgb.npz') as z:raw=z['noisy_rgb'][IDS];ph=z['enhanced_rgb'][IDS]
    with np.load(vis/'frames.npz') as z:p=z['origin'][IDS];r=z['rotation'][IDS]
    with np.load(case/'physics/trajectory.npz') as z:t,zp,zq=z['time_s'],z['camera_position_m'][0],z['camera_orientation_wxyz'][0]
    stages=read(vis/'photon-stages.json')['frames'];seed=spec['scene_seed']
    view=Renderer.from_pose(p[0],r[0],seed,True);view.call=gather_launcher.load()
    noise=TileNoise(seed,1000,'serial',pin=False)
    true_r=Slerp(t,Rotation.from_quat(zq[:,[1,2,3,0]]))
    cubes={k:[] for k in FIELDS};depth=[]
    for j,idx in enumerate(IDS):
        i=int(idx);st=stages[i]
        assert st['frame_id']==i and st['exposure_ms']==8 and h(raw[j])==st['noisy_rgb_sha256'] and h(ph[j])==st['enhanced_rgb_sha256']
        cubes['raw'].append(raw[j]);cubes['photon'].append(ph[j])
        view.paint(p[j],r[j]);clean=to_uint8(view.linear);depth.append(view.depth.copy())
        cubes['sharp_all'].append(clean)
        cubes['sharp_noisy'].append(noise_at(noise,i,view.linear.astype('f8')))
        center=(i+.5)/30
        tt=center+((np.arange(24)+.5)/24-.5)*.008
        pos=np.stack([np.interp(tt,t,col) for col in zp.T],axis=1)
        acc=np.zeros_like(view.linear,dtype='f8')
        for x,mat in zip(pos,true_r(tt).as_matrix()):
            view.paint(x,mat);acc+=view.linear
        linear=acc/24;blur=to_uint8(linear)
        assert h(blur)==st['integrated_rgb_sha256'] and np.array_equal(noise_at(noise,i,linear),raw[j]),(cid,branch,i,'native radiometry')
        cubes['blur_clean'].append(blur)
    noise.close()
    windows={}
    for start in STARTS:
        cut=slice(start-30,start-30+12)
        windows[str(start)]=score_window({k:v[cut] for k,v in cubes.items()},np.asarray(depth)[cut],p[cut],r[cut],start)
    prev=read(OLD/'scores'/f'{cid}-{branch}.json')['quality']
    orig=windows['36']['support']['original']
    assert orig['eligible']==prev['eligible']
    for arm,old in [('raw','raw'),('photon','native_S')]:
        assert abs(orig['methods'][arm]['epe_px192']-prev['scores'][old]['epe'])<1e-7
    out=dict(route=cid,branch=branch,seed=spec['seed'],verified_integrated_noisy_and_photon=18,subset_baselines_match_previous=True,windows=windows)
    write(ROOT/'scores'/f'{cid}-{branch}.json',out)
    return cid,branch


if __name__=='__main__':
    (ROOT/'scores').mkdir(exist_ok=True)
    jobs=[(i*3+j,s,b) for i,s in enumerate(CASES) for j,b in enumerate(BRANCHES)]
    with ProcessPoolExecutor(2) as pool:
        for row in pool.map(work,jobs):print(*row,flush=True)
