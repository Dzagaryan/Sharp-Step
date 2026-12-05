"""Run the identical archived RGB operator on the original GS20 images and original fixed queries."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
ORIGINAL=RUNS/'go2-gs-corpus-v1'
BASELINE=RUNS/'north-star-causal-affine-original-corpus-transfer-v1'
sys.path[:0]=[str(RUNS/'north-star-fixed-query-support-dev-v1'),str(RUNS.parent/'restoration'),str(RUNS.parent)]
from support import SupportTracker
from evaluate_feature_tracks import reference_tracks,follow_tracks
from paired_benchmark import CameraTrack

METHODS=('lk','affine','fusion','support')
def read(p):
    return json.loads(p.read_text())
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def source_queries(sharp,depth):
    area=np.zeros_like(sharp);area[9:-9,9:-9]=255;area[depth>1.]=0
    corners=cv2.goodFeaturesToTrack(sharp,96,.02,6,mask=area)
    return corners.reshape(-1,2) if corners is not None else np.empty((0,2),np.float32)
def clip_window(gray,truth,query,idx,base,ms):
    detected=len(query);n=len(idx)
    er={m:[] for m in METHODS};valid={m:[] for m in METHODS};accepted=total=0
    digest=hashlib.sha256()
    if detected:
        t=perf_counter_ns();tracker=SupportTracker(gray[0],query);ms['init']=(perf_counter_ns()-t)/1e6
        for j in range(1,12):
            t=perf_counter_ns();p,ok,s=tracker.advance(gray[j]);ms['updates'].append((perf_counter_ns()-t)/1e6)
            digest.update(p.tobytes()+ok.tobytes()+s['used'].tobytes())
            accepted+=int(s['used'][idx].sum());total+=n
            for k,pred,alive in [('lk',s['lk'],s['lk_valid']),('affine',s['affine'],s['affine_valid']),('fusion',s['fusion'],s['lk_valid']),('support',p,ok)]:
                er[k].append(np.linalg.norm(pred[idx]-truth[j],axis=1))
                valid[k].append(alive[idx])
    out={}
    for k in METHODS:
        if n:
            e=np.array(er[k]);ok=np.array(valid[k]);cap=np.where(ok[-1],np.minimum(2.,e[-1]*.5),2.)
            kept=(ok&(e<=1.5)).all(0)
            if k in ('lk','affine'):
                old=base['streams']['raw']['LK' if k=='lk' else 'affine']
                np.testing.assert_allclose(cap,old['endpoint_errors'],rtol=0,atol=3e-5)
                np.testing.assert_array_equal(kept,old['continuous_kept'])
            total_error=float(cap.sum(dtype=float));retained=int(kept.sum())
        else:total_error=0.;retained=0
        out[k]=dict(epe=total_error/n if n else None,retention=retained/n if n else None,
                    penalized_epe=(total_error+2*(detected-n))/detected if detected else None,
                    penalized_retention=retained/detected if detected else None,retained=retained)
    return dict(first=base['first'],ray=base['ray'],detected=detected,eligible=n,visible=base['visible'],
                methods=out,accepted=accepted,updates=total,trace_sha256=digest.hexdigest())
def one(spec,out):
    k=spec['clip_id'];schedule=read(BASELINE/'canonical/scores'/(k+'.json'))
    frame=ORIGINAL/spec['frames'];motion=ORIGINAL/spec['motion']
    hx=sha(frame);hm=sha(motion)
    assert hx==spec['artifact_sha256'][spec['frames']]==schedule['frames_src_sha']
    assert hm==spec['inputs_sha256'][motion.name]==schedule['motion_src_sha']
    with np.load(motion) as raw:
        camera=CameraTrack(raw['time_s'],raw['camera_position_m'],raw['camera_orientation_wxyz'])
    with np.load(frame) as raw:
        sensor=raw['blur_20ms'];sharp=raw['target'];centers=raw['reference_s'];depth=raw['depth_z_m'];points,rotation=camera(centers)
        np.testing.assert_allclose(raw['exposure_20ms_subframe_s'].mean(1),centers,atol=1e-12,rtol=0)
        assert sensor.shape==sharp.shape==(150,216,384,3)
        assert np.array_equal(raw['frame_id'],np.arange(150))
    for data,kind in ((sensor,'raw'),(sharp,'sharp')):
        assert [hashlib.sha256(x.tobytes()).hexdigest() for x in data]==schedule['raw_sharp_sha'][kind]
    gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in sensor];ref=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in sharp]
    windows=[];times=[]
    for start in range(0,144,12):
        sl=slice(start,start+12);w=schedule['windows'][start//12]
        truth,detected,visible=reference_tracks(ref[start],depth[sl],points[sl],rotation[sl],max_depth=1.)
        active=follow_tracks(ref[sl],truth,2.)[0][-1] if len(visible) else np.zeros(0,bool)
        truth=truth[:,active];coords=source_queries(ref[start],depth[start])
        assert (detected,len(visible),truth.shape[1])==(w['detected'],w['visible'],w['eligible'])
        np.testing.assert_allclose(truth[0],np.asarray(w['xy0']).reshape(-1,2),atol=2e-5,rtol=0)
        assert detected==len(coords)
        index={tuple(x):i for i,x in enumerate(coords.astype(int))}
        ix=np.array([index[tuple(np.rint(v).astype(int))] for v in truth[0]],dtype=int)
        np.testing.assert_allclose(truth[0],coords[ix],atol=2e-5,rtol=0)
        tm=dict(first=start,n=detected,qualified=len(ix),init=None,updates=[])
        windows.append(clip_window(gray[sl],truth,coords,ix,w,tm));times.append(tm)
    photo={}
    for key in ('psnr','crop8'):
        vals=schedule['photometry'][key];finite=[v for v in vals if v is not None]
        photo[key]=dict(finite_mean=float(np.mean(finite)) if finite else None,exact=len(vals)-len(finite))
    dump(out/'scores'/(k+'.json'),dict(clip=k,split=spec['split'],seed=spec['seed'],windows=windows,photo=photo,source_sha=[hx,hm]))
    dump(out/'timing'/(k+'.json'),times)
def lane(arg):
    clips,out,cpu=arg;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    for s in clips:one(s,out)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('out',type=Path);a.add_argument('--cpus',default='23,25,27,29');a.add_argument('--splits',nargs='+',default=['test','validation','train']);args=a.parse_args()
    cpus=[int(c) for c in args.cpus.split(',')];manifest=read(ORIGINAL/'manifest.json')['clips']
    assert len(manifest)==60 and len(set(s['seed'] for s in manifest))==60
    jobs=[s for split in args.splits for s in manifest if s['split']==split];assert jobs
    with ProcessPoolExecutor(len(cpus)) as ex:
        list(ex.map(lane,[(jobs[i::len(cpus)],args.out.resolve(),cpu) for i,cpu in enumerate(cpus)]))
