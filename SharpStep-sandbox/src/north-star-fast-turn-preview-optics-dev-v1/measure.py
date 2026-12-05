"""Measure the registered window, all disjoint windows, tail and each received online schedule."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.util
import os
import sys
from pathlib import Path
from time import sleep
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from imaging import H,R,OLD,PHYS,MS,geometry,render,read,write,hash_rgb
sys.path[:0]=[str(OLD),str(R.parent/'restoration'),str(R.parent),str(R/'north-star-window-policy-v1')]
spec=importlib.util.spec_from_file_location('bridge_old_score',OLD/'score.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
from evaluate_feature_tracks import reference_tracks,follow_tracks
from window_schedule import decide
from servo_motion import ServoMotion

def causalest(folder,centers):
    frames=read(folder/'frames.json')['frames']
    wire=read(folder/'wire.json')['events']
    logged=next(e for e in wire if e['kind']=='observer');issued=next(e for e in wire if e['kind']=='issued')
    motor=next(e for e in wire if e['kind']=='motor')
    assert logged['sha256']==issued['sha256']==motor['sha256'] and logged['packet']==issued['packet']==motor['packet']
    with np.load(folder/'physics/trajectory.npz') as z:
        t,im,q,ft=z['time_s'],z['imu'][0],z['joints'][0],z['contacts_n'][0]
    head=ServoMotion();last=0
    for i,(fr,c) in enumerate(zip(frames,centers,strict=True)):
        assert fr['frame_id']==i and fr['center_s']==c
        l=np.floor((c-.020)*200+1e-8)/200
        while last<len(t) and t[last]<=max(l,0)+1e-10:
            head.telemetry(t[last],im[last,:3],im[last,3:],q[last,:12],q[last,12:],ft[last]);last+=1
        rec=logged if logged['sim_s']<=l+1e-9 else None
        a=decide(head,c,'S');b=decide(head,c,'C_active',rec)
        assert (a['ms'],b['ms'],b['plan_override'])==(fr['ms_S'],fr['ms_P'],fr['plan_override'])
        assert fr['receipt_sim_s']==(rec['sim_s'] if rec else None) and fr['lock_s']==l
    return frames
def photo(mse):
    if (mse==0).all():return dict(full=None,crop8=None,pooled_full=None,pooled_crop8=None)
    v=10*np.log10(255**2/mse)
    pooled=10*np.log10(255**2/mse.mean(axis=0))
    return dict(full=float(v[:,0].mean()),crop8=float(v[:,1].mean()),pooled_full=float(pooled[0]),pooled_crop8=float(pooled[1]))
def work(job):
    c,cpu,image_base,out=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1)
    clip=c['clip_id'];folder=PHYS/'physical'/clip;bank=image_base/clip
    while not (bank/'verification.json').exists():sleep(.5)
    pose,centers,pp,rr,view=geometry(PHYS,c)
    frames=causalest(folder,centers)
    with np.load(folder/'shutter-poses.npz') as z:
        for ms in MS:
            tt=z['times_ms'+str(ms)];np.testing.assert_array_equal(tt,render.quadrature(centers,ms,48)[0])
            pp0,rr0=pose(tt.ravel())
            np.testing.assert_allclose(z['position_ms'+str(ms)].reshape(-1,3),pp0,rtol=0,atol=1e-12)
            q=z['orientation_ms'+str(ms)].reshape(-1,4)
            np.testing.assert_allclose(Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix(),rr0,atol=1e-12,rtol=0)
    colors={k:np.load(bank/(k+'.npy'),mmap_mode='r') for k in ['sharp']+[k+str(ms) for k in ('raw','photon') for ms in MS]}
    depth=np.load(bank/'depth.npy',mmap_mode='r')
    sig=read(bank/'verification.json')['frames']
    gray={k:[] for k in colors}
    err={k:[] for k in colors}
    ranges={m:old.optical_range(pose,centers,m,276) for m in (8,20)}
    for i in range(150):
        assert hash_rgb(colors['sharp'][i])==sig[i]['sharp'] and hash_rgb(depth[i])==sig[i]['depth']
        target=colors['sharp'][i].astype('f4')
        for k,z in colors.items():
            img=z[i]
            if k!='sharp':
                ms=k.lstrip('rawphoton')
                assert hash_rgb(img)==sig[i]['exposures'][ms]['raw' if k.startswith('raw') else 'post']
            gray[k].append(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY))
            d=(img.astype('f4')-target)**2
            err[k].append([np.mean(d,dtype='f8'),np.mean(d[8:-8,8:-8],dtype='f8')])
    for arm in ('S','P'):
        schedule=[fr['ms_'+arm] for fr in frames]
        gray[arm]=[gray['photon'+str(ms)][i] for i,ms in enumerate(schedule)]
        err[arm]=[err['photon'+str(ms)][i] for i,ms in enumerate(schedule)]
    err={k:np.asarray(v) for k,v in err.items()}
    windows=[]
    for start in list(range(0,144,12))+[138]:
        sl=slice(start,start+12)
        truth,detected,_=reference_tracks(gray['sharp'][start],depth[sl],pp[sl],rr[sl],max_depth=1.)
        sharp=follow_tracks(gray['sharp'][sl],truth,2.) if truth.shape[1] else None
        keep=sharp[0][-1] if sharp is not None else np.zeros(0,bool)
        number=int(keep.sum())
        result={}
        for k,g in gray.items():
            x=dict(epe=None,retention=None,retained=None,**photo(err[k][sl]))
            if number:
                al,resid=sharp if k=='sharp' else follow_tracks(g[sl],truth,2.)
                x.update(epe=float(np.clip(np.nan_to_num(resid[-1,keep]/2,nan=2.),0,2).mean(dtype='f8')),
                         retained=int(al[-1,keep].sum()),retention=float(al[-1,keep].mean()))
            result[k]=x
        windows.append(dict(first=start,detected=int(detected),visible=truth.shape[1],eligible=number,photo_motion={str(m):float(v[sl].mean()) for m,v in ranges.items()},
            above_train=float(ranges[20][sl].mean())>=1.9910740651307515,changed=sum(f['ms_S']!=f['ms_P'] for f in frames[sl]),
            methods=result))
    out.mkdir(parents=True,exist_ok=True)
    write(out/(clip+'.json'),dict(clip=clip,surface=c['surface'],family=c['family'],branch=c['branch'],photo_all={k:photo(v) for k,v in err.items()},
        optical_ranges={str(k):v.tolist() for k,v in ranges.items()},windows=windows,changed_ids=[i for i,f in enumerate(frames) if f['ms_S']!=f['ms_P']],
        source=[{k:r[k] for k in ('frame_id','lock_s','center_s','ms_S','ms_P','receipt_sim_s','plan_active','plan_override')} for r in frames]))
    return clip
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('images',type=Path);ap.add_argument('out',type=Path);ap.add_argument('--cpus',default='0,2,4,6,8,10,12,14,16')
    args=ap.parse_args();clips=read(PHYS/'design.json')['clips'];cpus=list(map(int,args.cpus.split(',')))
    with ProcessPoolExecutor(len(cpus)) as pool:
        for name in pool.map(work,[(v,cpus[i%len(cpus)],args.images,args.out) for i,v in enumerate(clips)]):print(name,flush=True)
