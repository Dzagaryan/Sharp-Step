from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.stats import t as tstudent
H=Path(__file__).resolve().parent
RUNS=H.parent
SOURCE=RUNS/'four-stage-adaptive-command-slow-live-v1'
sys.path[:0]=[str(RUNS/'four-stage-command-model-v2'),str(RUNS/'four-stage-rates-live-v1'),str(RUNS/'north-star-wide-adc-servo-optics-v1')]
from models import CommandModel
from pixel_audit import restore
from gyro import physical_gyro_batch,predict_physical_gyro_received
import score_tracks as track

D=json.loads((SOURCE/'design.json').read_text())
IDS=D['primary_frame_ids'];ARMS=('source','A-MLP','B-shared')
KEYS=('full_db','crop8_db','epe','retention_pp')
read=lambda p:json.loads(p.read_text())


def geometry(folder,spec,centers):
    with np.load(folder/'physics/trajectory.npz') as z,np.load(folder/'physical-target.npz') as obj:
        ts=z['time_s'];assert np.array_equal(ts,obj['time_s'])
        p=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0];target=obj['measured_xyz']
    interp=lambda v:np.stack([np.interp(centers,ts,col) for col in v.T],axis=1)
    pos=interp(p);targets=interp(target)
    rot=Slerp(ts,Rotation.from_quat(q[:,[1,2,3,0]]))(centers).as_matrix()
    view=track.make_view(D,spec['scene_seed']);view.lens[:2]=D['wide_fx_px']
    scene=[];depth=[];ids=[]
    for pp,rr,tt in zip(pos,rot,targets,strict=True):
        track.geometry(D,view,tt);view.paint(pp,rr)
        scene.append(track.render.to_uint8(view.linear));depth.append(view.depth.copy());ids.append(view.ids.copy())
    return scene,dict(pos=pos,rot=rot,depth=np.stack(depth),ids=np.stack(ids))


def db(x,y):
    err=(x.astype('f4')-y)**2
    return [float(10*np.log10(255**2/a.mean(dtype='f8'))) for a in (err,err[8:-8,8:-8])]


def interval(samples):
    x=np.array([v for v in samples if v is not None]);n=len(x)
    if not n:return dict(n=0,mean=None,lo=None,hi=None)
    mean=float(x.mean());half=float(tstudent.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n)) if n>1 else None
    return dict(n=n,mean=mean,lo=None if half is None else mean-half,hi=None if half is None else mean+half)


def analyze(task):
    route,spec,donor=task
    folder=SOURCE/'cases'/f'{route}-{donor}'
    ev=read(folder/'events.json');events=ev['frames'];acts=ev['acts']
    with np.load(folder/'wall-clock.npz') as z:epoch=float(z['epoch']);native=z['time_s'];wall=z['host_s']-epoch
    with np.load(folder/'actors.npz') as act,np.load(folder/'physics/trajectory.npz') as phy,np.load(folder/'received.npz') as z:
        streams={};upper={}
        for key,field in [('body','body_request'),('target','joint_target'),('imu','imu'),('enc','joints'),('contact','contacts_n')]:
            t,h,val=(z[key+s] for s in ('_t','_h','_v'));cb=z[key+'_callback']
            delay=0 if key in ('body','target') else .02
            np.testing.assert_array_equal(h,np.maximum(cb,t)+delay)
            assert np.all(np.diff(t)>0) and np.all(np.diff(h)>=0)
            if key in ('body','target'):
                np.testing.assert_array_equal(val,act[field]);np.testing.assert_array_equal(cb,np.array([a['issued_host']-epoch for a in acts]))
                hi=np.maximum(t,[a['applied_host']-epoch for a in acts])
            else:
                idx=np.rint(t*200).astype(int)
                np.testing.assert_allclose(val,phy[field][0,idx],atol=1.e-5,rtol=0)
                hi=np.maximum(t,wall[idx])+delay
            assert np.all(h<=hi+1.e-8) and np.all(np.diff(hi)>=0)
            streams[key]=(t,h,val);upper[key]=hi
    with np.load(folder/'vision/frames.npz') as z:
        raw=z['raw'];arch=z['enhanced'];centers=z['centers_s'];exposures=z['ms']
    warp=np.load(folder/'vision/warp.npy',mmap_mode='r');motor=np.load(folder/'vision/motor-rgb.npz')
    assert np.array_equal(arch[motor['frame_id']],motor['rgb']) and set(motor['frame_id'])=={a['selected'] for a in acts if a['selected'] is not None}
    scene,data=geometry(folder,spec,centers);gray={n:[] for n in ARMS}
    model=CommandModel('mlp30');lens=(D['wide_fx_px'],D['wide_fx_px'],D['cx_px'],D['cy_px'])
    gray['sharp']=[cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in scene]
    fs=[];hashes={n:sha256() for n in ARMS}
    ambig={k:0 for k in streams};source_max=0.;identical_source=0
    for i,f in enumerate(events):
        center=centers[i];cut=f['raw_host']-epoch;stop=f['post_cut_host']-epoch
        assert center==f['center_s'] and exposures[i]==f['exposure_ms'] and stop>=cut-1.e-11
        if donor=='B-gyro':assert stop==cut
        received={};donated={};ledger={}
        for k,(t,h,v) in streams.items():
            # Strictly follow the recorded publication-order rule. Verify original endpoint before any comparison.
            observed=np.searchsorted(h,stop,side='right');saved=f['post_packets'].get(k)
            assert (observed==0)==(saved is None)
            if observed:
                assert abs(t[observed-1]-saved[0])<1e-9 and abs(h[observed-1]-saved[1])<1e-9
            donated[k]=t[:observed],h[:observed],v[:observed]
            possible=np.searchsorted(h,cut,side='right');guaranteed=np.searchsorted(upper[k],cut,side='right')
            assert guaranteed<=possible
            ambiguity=possible!=guaranteed;ambig[k]+=int(ambiguity)
            use=observed if donor=='B-gyro' else guaranteed
            received[k]=t[:use],h[:use],v[:use]
            if k in ('body','target','imu'):
                ledger[k+'_raw_native_s']=None if not use else float(t[use-1])
                ledger[k+'_raw_received_s']=None if not use else float(h[use-1])
                ledger[k+'_raw_ambiguous']=int(ambiguity)
        native=predict_physical_gyro_received(donor[0],stop,center,donated)
        source_max=max(source_max,float(np.max(np.abs(native-f['post_twist']))))
        assert source_max<1.e-10
        t0=np.array([cut]);c=np.array([center])
        head=model.batch({k:received[k] for k in ('body','target')},t0,c)
        shared=physical_gyro_batch('B',t0,c,{'imu':received['imu']},baseline=head)[0]
        framescores={}
        for name,velocity in [('source',native),('A-MLP',head[0]),('B-shared',shared)]:
            g,img=restore(raw[i],velocity,lens,exposures[i],f['white'],D['readout_ms']/1000)
            if name=='source':
                assert np.array_equal(g,warp[i]) and np.array_equal(img,arch[i])
                identical_source+=1
            hashes[name].update(img.tobytes())
            gray[name].append(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY))
            framescores[name]=db(img,scene[i])
        if i in IDS:
            for name,v in framescores.items():
                fs.append(dict(route=route,donor=donor,frame=i,mode=name,exposure_ms=int(exposures[i]),raw_host_rel=cut,
                               donor_cut_rel=stop,full_db=v[0],crop8_db=v[1],**ledger))
    data['gray']={n:np.stack(v) for n,v in gray.items()}
    ws=[]
    for start in IDS[::12]:
        xyz,tags=track.landmarks(data,start);w=track.track(data,start,xyz,tags)
        support=w['eligible']
        count=int(support.sum())
        z_front=((xyz-data['pos'][start])@data['rot'][start])[:,0]
        support040=support & (z_front>=.4)
        for name in ARMS:
            ws.append(dict(route=route,donor=donor,start=start,mode=name,n=count,eligible_below_040_n=count-int(support040.sum()),
                           min_initial_depth_m=float(z_front[support].min()) if count else None,
                           epe_040=float(w['errors'][name][support040].mean()) if support040.any() else None,
                           retention_040=float(100*w['alive'][name][support040].mean()) if support040.any() else None,
                           epe=float(w['errors'][name][support].mean()) if count else None,
                           retention_pp=float(100*w['alive'][name][support].mean()) if count else None))
    scores={}
    for name in ARMS:
        ff=[q for q in fs if q['mode']==name];ww=[w for w in ws if w['mode']==name and w['n']]
        scores[name]=dict(full_db=float(np.mean([q['full_db'] for q in ff])),
            crop8_db=float(np.mean([q['crop8_db'] for q in ff])),
            epe=float(np.mean([w['epe'] for w in ww])) if ww else None,
            retention_pp=float(np.mean([w['retention_pp'] for w in ww])) if ww else None)
    ref=read(SOURCE/'scores'/f'{route}.json')['photo'][donor]['post']
    assert abs(scores['source']['full_db']-ref['scene_full'])<1.e-8 and abs(scores['source']['crop8_db']-ref['scene_crop8'])<1.e-8
    return route,donor,dict(scores=scores,sha256={k:v.hexdigest() for k,v in hashes.items()},
          registered_frames=len(IDS),prefix_ambiguity_72=ambig,donor_max_twist_abs_diff=source_max,
          exact_source_frames=identical_source,motor_rgb=len(motor['frame_id']),
          eligible_tracks=sum(w['n'] for w in ws if w['mode']=='source'),
          eligible_windows=sum(w['n']>0 for w in ws if w['mode']=='source')),fs,ws


def main():
    cv2.setNumThreads(1)
    tasks=[(s['clip_id'],s,donor) for s in D['clips'] for donor in ('B-gyro','V-gyro')]
    with ProcessPoolExecutor(2) as pool:res=list(pool.map(analyze,tasks))
    groups={};frames=[];windows=[]
    for route,donor,row,fr,ws in res:
        groups.setdefault(donor,{})[route]=row
        frames+=fr;windows+=ws
    result={}
    for donor,rr in groups.items():
        paired={};means={}
        for name in ARMS:
            means[name]={k:interval([q['scores'][name][k] for q in rr.values()]) for k in KEYS}
        for a,b in [('A-MLP','source'),('B-shared','source'),('A-MLP','B-shared')]:
            dd={}
            for k in KEYS:
                vals=[(v['scores'][a][k],v['scores'][b][k]) for v in rr.values()]
                dd[k]=interval([x-y for x,y in vals if x is not None and y is not None])
            paired[a+' minus '+b]=dd
        result[donor]=dict(means=means,paired=paired,original_exact=sum(q['exact_source_frames'] for q in rr.values()),
                           support=sum(q['eligible_tracks'] for q in rr.values()),windows=sum(q['eligible_windows'] for q in rr.values()),
                           routes=rr)
    (H/'results.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    for name,rows in [('frames.csv',frames),('windows.csv',windows)]:
        with (H/name).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


if __name__=='__main__':main()
