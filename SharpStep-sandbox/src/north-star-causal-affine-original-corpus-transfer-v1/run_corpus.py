from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse,hashlib,json,os,sys
import numpy as np
import cv2
D=Path(__file__).resolve().parent;R=D.parent;P=R/'go2-gs-corpus-v1';OLD=R/'north-star-original-motion-range-v1'
sys.path[:0]=[str(R/'north-star-causal-affine-tracker-transfer-v1'),str(R.parent/'restoration')]
from transfer import estimate,score,wr,rd
from paired_benchmark import CameraTrack
from evaluate_feature_tracks import reference_tracks,follow_tracks,FOCAL_PX,WIDTH
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def one(job):
    spec,out,cpu=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    k=spec['clip_id'];frame=P/spec['frames'];motion=P/spec['motion'];h=sha(frame);mh=sha(motion)
    assert h==spec['artifact_sha256'][spec['frames']] and mh==spec['inputs_sha256'][motion.name]
    old=rd(OLD/'scores'/('corpus-'+k+'.json'))['data']['20'];intr=np.array(rd(P/'calibration.json')['K'])
    np.testing.assert_allclose(intr,[[FOCAL_PX*384/WIDTH,0,191.5],[0,FOCAL_PX*384/WIDTH,107.5],[0,0,1]])
    with np.load(motion) as m:camera=CameraTrack(m['time_s'],m['camera_position_m'],m['camera_orientation_wxyz'])
    with np.load(frame) as im:
        center=im['reference_s'];ids=im['frame_id'];ms=im['exposure_20ms_subframe_s'];rgb=im['blur_20ms'];target=im['target'];z=im['depth_z_m']
        p,q=camera(center);np.testing.assert_array_equal(ids,np.arange(150));np.testing.assert_allclose(ms.mean(1),center,atol=1e-12,rtol=0)
        np.testing.assert_allclose(np.diff(center),1/30,atol=1e-12,rtol=0);assert target.shape==rgb.shape==(150,216,384,3) and target.dtype==rgb.dtype==np.uint8
        gray={tag:[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in source] for tag,source in [('sharp',target),('raw',rgb)]}
        photo={'psnr':[],'crop8':[]};dig={key:[hashlib.sha256(f.tobytes()).hexdigest() for f in ar] for key,ar in [('raw',rgb),('sharp',target)]}
        for idx,(a,b) in enumerate(zip(rgb,target)):
            d=(a.astype('f4')-b)**2
            for key,v in [('psnr',d),('crop8',d[8:-8,8:-8])]:
                mse=v.mean(dtype='f8');val=float(10*np.log10(255**2/mse)) if mse else None;photo[key].append(val)
                if val is None:assert old[key][idx] is None
                else:np.testing.assert_allclose(val,old[key][idx],rtol=0,atol=1e-10)
        wins=[];times=[]
        for j in range(0,139,12):
            sl=slice(j,j+12);gt,det,depth=reference_tracks(gray['sharp'][j],z[sl],p[sl],q[sl],max_depth=1.)
            pre=old['windows'][j//12];assert pre['first']==j and det==pre['detected'] and len(depth)==pre['geometric']
            mask=follow_tracks(gray['sharp'][sl],gt,2.)[0][-1] if len(depth) else np.zeros(0,bool)
            real=gt[:,mask];assert mask.sum()==pre['support']
            row=dict(first=j,ray=pre['ray'],detected=int(det),visible=len(depth),eligible=len(real[0]),xy0=real[0].tolist(),streams={});tr={}
            for st,frames in gray.items():
                row['streams'][st]={};tr[st]={}
                for aff,md in ((False,'LK'),(True,'affine')):
                    xy,v,labels,tt=estimate(frames[sl],real[0].copy(),aff);s=score(xy,v,labels,real,int(det));row['streams'][st][md]=s;tr[st][md]=tt
                    if not aff and s['n']:np.testing.assert_allclose([s['epe'],s['retention']],[pre['scores'][st]['epe'],pre['scores'][st]['retention']],rtol=0,atol=1e-9)
                    elif not s['n']:assert not pre['scores']
            wins.append(row);times.append(tr)
    wr(out/'scores'/(k+'.json'),dict(clip=k,split=spec['split'],seed=spec['seed'],frames_src_sha=h,motion_src_sha=mh,raw_sharp_sha=dig,photometry=photo,windows=wins));wr(out/'time'/(k+'.json'),times)
    return k
def lane(job):
    specs,out,cpu=job
    for s in specs:print(one((s,out,cpu)),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('dest',type=Path);a.add_argument('--cpus',default='23,25,27,29');a.add_argument('--splits',nargs='+',default=['test','validation','train']);args=a.parse_args();m=rd(P/'manifest.json');cs=list(map(int,args.cpus.split(',')))
    specs=[c for sp in args.splits for c in m['clips'] if c['split']==sp]
    with ProcessPoolExecutor(len(cs)) as ex:list(ex.map(lane,[(specs[i::len(cs)],args.dest.resolve(),c) for i,c in enumerate(cs)]))
