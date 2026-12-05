import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
import hashlib,json,os,sys,time
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from operator_map import forecast,prepare,apply,subposes,check
H=Path(__file__).resolve().parent;R=H.parent
P=R/'north-star-fast-turn-preview-physics-dev-v1';O=R/'north-star-fast-turn-preview-optics-dev-v1';W=R/'north-star-preview-mechanism-v1/head-preview60.npz'
sys.path[:0]=[str(R.parent/'control_gs'),str(R.parent/'restoration'),str(R.parent),str(R/'north-star-readout-bench-v1')]
from servo_motion import ServoMotion
from motion_pilot import projected_pixels
from evaluate_feature_tracks import reference_tracks,follow_tracks
from optimized import filter_rgb_exact
def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,sort_keys=True,indent=1,allow_nan=False)+'\n')
def sha(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def strict_time(family):
    folder=P/'physical'
    earlier=[]
    for key,stride,lag in [('imu',20,.02),('joints',4,.02),('contacts_n',2,.005)]:
        blocks=[]
        for name in ['keep','zero','reverse']:
            with np.load(folder/(family+'-'+name)/'physics/trajectory.npz') as a:
                blocks.append(a[key][0,::stride]);t=a['time_s'][::stride]
        for u,v in combinations(blocks,2):
            different=np.flatnonzero(np.any(u!=v,axis=1));earlier.append(float(t[different[0]]+lag))
    actual=min(earlier)
    fixture=[k for k in read(P/'results.json')['pairs'] if k['left'].startswith(family)]
    from_source=min(x for pair in fixture for x in pair['first_branch_specific_sensor_delivery_s'].values() if x is not None)
    assert abs(from_source-actual)<1e-9
    return actual
def get_receipt(path):
    logs=read(path/'wire.json')['events'];by={a['kind']:a for a in logs}
    observer=by['observer'];payload=bytes.fromhex(observer['hex'])
    assert json.loads(payload)==observer['packet'] and len({x['hex'] for x in logs})==len({x['sha256'] for x in logs})==1
    assert hashlib.sha256(payload).hexdigest()==observer['sha256'] and by['issued']['host_s']<=observer['host_s']
    packet=observer['packet']
    # This is evidence of execution, and is never exposed to either forecast.
    with np.load(path/'native-events.npz') as z:
        t=z['motor_s'];act=(t>=packet['apply_sim_s']-1e-9)&(t<packet['end_sim_s']-1e-9)
        np.testing.assert_allclose(z['body_request'][act,2],packet['yaw_rad_s'],atol=1e-6)
        assert act.sum()==24
    return observer
def compare_geometry(a,ref):
    u=projected_pixels(a[None],1.)[0];v=projected_pixels(ref[None],1.)[0]
    d=u-v
    ordered=float(np.mean(np.sum(d*d,axis=-1)));cent=float(np.mean(np.sum(d.mean(0)**2,axis=-1)))
    cost=[]
    for ray in range(u.shape[1]):
        mat=cdist(u[:,ray],v[:,ray],'sqeuclidean');i,j=linear_sum_assignment(mat);cost.append(mat[i,j].mean())
    w=float(np.mean(cost));assert cent<=w+1e-9 and w<=ordered+1e-9
    return dict(w2_mse=w,ordered_mse=ordered,centroid_mse=cent)
def relative(z,ms,f):
    p0=z['center_position'][f];r0=Rotation.from_quat(z['center_orientation'][f][[1,2,3,0]]).as_matrix()
    p=z[f'position_ms{ms}'][f];r=Rotation.from_quat(z[f'orientation_ms{ms}'][f][:,[1,2,3,0]]).as_matrix()
    return np.column_stack(((p-p0)@r0,Rotation.from_matrix(r0.T@r).as_rotvec()))
def metrics(images,sharp,depth,pos,rot):
    gray=lambda seq:[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in seq]
    g=gray(sharp);tru,n,_=reference_tracks(g[0],np.stack(depth),pos,rot,max_depth=1)
    visible=tru.shape[1];mask=follow_tracks(g,tru,2.)[0][-1] if visible else np.zeros(0,bool)
    m={}
    for name,img in images.items():
        img=np.stack(img);diff=img.astype('f8')-sharp
        def photo(slc):
            e=np.square(slc).mean(axis=(1,2,3));return dict(mean_db=float(np.mean(10*np.log10(255**2/e))),pooled_db=float(10*np.log10(255**2/e.mean())),frame_mse=e.tolist())
        obj=dict(full=photo(diff),crop8=photo(diff[:,8:-8,8:-8]),sha=sha(img))
        if visible:tr,errors=follow_tracks(gray(img),tru,2.)
        for k,which in [('common',mask),('visible',np.ones(visible,bool))]:
            obj[k]=None
            if np.any(which):
                e=np.clip(np.nan_to_num(errors[-1,which]/2,nan=2.),0.,2.)
                obj[k]=dict(epe=float(e.mean(dtype='f8')),retention=float(tr[-1,which].mean()),retained=int(tr[-1,which].sum()))
        m[name]=obj
    return dict(eligible=int(mask.sum()),visible=visible,detected=int(n),methods=m)
def work(job):
    spec,cpu,out,clocks=job;os.sched_setaffinity(0,{cpu});cv2.setNumThreads(1);check()
    name=spec['clip_id'];src=P/'physical'/name;bank=O/'images'/name
    images={};ranges=[];per=[];timers=[];ops=['H','HP','truth'];cut=strict_time(spec['family'])
    packets=get_receipt(src);records=read(src/'frames.json')['frames'];audit=read(bank/'verification.json')['frames']
    span=np.arange(48,60);load=lambda k:np.load(bank/(k+'.npy'),mmap_mode='r')[48:60]
    gt,dep=load('sharp'),load('depth')
    raw={ms:load('raw'+str(ms)) for ms in (8,20)};base={ms:load('photon'+str(ms)) for ms in (8,20)}
    with np.load(src/'physics/trajectory.npz') as z:
        times=z['time_s'];imu=z['imu'][0];joint=z['joints'][0];contacts=z['contacts_n'][0]
    with np.load(src/'shutter-poses.npz') as f:poses={k:f[k] for k in f.files if 'ms8' in k or 'ms20' in k or k.startswith('center_')}
    pos=poses['center_position'][span];rot=Rotation.from_quat(poses['center_orientation'][span][:,[1,2,3,0]]).as_matrix()
    with np.load(W) as z:weights=dict(z)
    observer=ServoMotion();cursor=0
    for k,f in enumerate(span):
        c=records[f]['center_s'];lock=records[f]['lock_s'];assert abs(c-(f+.5)/30)<1e-11 and lock==np.floor((c-.020)*200+1e-8)/200
        while cursor<len(times) and times[cursor]<=lock+1e-10:
            i=cursor;observer.telemetry(times[i],imu[i,:3],imu[i,3:],joint[i,:12],joint[i,12:],contacts[i]);cursor+=1
        receipt=packets if packets['sim_s']<=lock else None;assert receipt is not None and abs(records[f]['receipt_sim_s']-receipt['sim_s'])<1e-9
        assert not observer.channels['target'].records and not observer.channels['cmd'].records
        assert sha(gt[k])==audit[f]['sharp'] and sha(dep[k])==audit[f]['depth']
        frontier={}
        for channel in ['imu','joint','stance']:
            port=observer.channels[channel];available=np.flatnonzero(np.array(port.arrivals)<=lock+1e-12);j=available[-1]
            frontier[channel]=dict(measured=port.measured[j],arrival=port.arrivals[j],last_sha=sha(port.records[j]))
        per.append(dict(frame=int(f),cutoff=lock,center=c,wire=receipt['sha256'],wire_received=receipt['sim_s'],before_sensor=lock<cut-1e-9,latest=frontier,exposure={}))
        for ms in [8,20]:
            key=str(ms);off=poses['times_ms'+str(ms)][f]-c
            np.testing.assert_allclose(off,((np.arange(48)+.5)/48-.5)*ms/1000,rtol=0,atol=3e-15)
            assert np.all(poses['weights_ms'+str(ms)]==1/48)
            assert sha(raw[ms][k])==audit[f]['exposures'][key]['raw'] and sha(base[ms][k])==audit[f]['exposures'][key]['post']
            images.setdefault('raw'+key,[]).append(raw[ms][k]);images.setdefault('photon'+key,[]).append(base[ms][k])
            truth=relative(poses,ms,f);heads=ops[k%3:]+ops[:k%3];geos={};pmap={}
            for arm in heads:
                st=time.perf_counter_ns()
                if arm=='truth':trajectory=truth
                else:
                    nodes=forecast(observer,c,lock,weights,receipt if arm=='HP' else None);trajectory=subposes(nodes,off)
                ready=time.perf_counter_ns()
                uv=prepare(trajectory);prepared=time.perf_counter_ns()
                clean=filter_rgb_exact(raw[ms][k],1000,ms);outimg=apply(clean,uv);end=time.perf_counter_ns()
                np.testing.assert_array_equal(clean,base[ms][k])
                images.setdefault(arm+key,[]).append(outimg)
                if arm!='truth':geos[arm]=compare_geometry(trajectory,truth)
                pmap[arm]=dict(pose=sha(trajectory),rgb=sha(outimg))
                timers.append(dict(frame=int(f),ms=ms,arm=arm,forecast_ms=(ready-st)/1e6,map_ms=(prepared-ready)/1e6,
                                 pre_ms=(prepared-st)/1e6,post_ms=(end-prepared)/1e6,until_open_ms=(c-ms/2000-lock)*1000,until_close_ms=(c+ms/2000-lock)*1000))
            per[-1]['exposure'][key]=dict(geometry=geos,outputs=pmap)
    early=sum(t['before_sensor'] for t in per);assert early>=2 and all(x['before_sensor']==(j<early) for j,x in enumerate(per))
    full=metrics(images,gt,dep,pos,rot);pre=metrics({k:v[:early] for k,v in images.items()},gt[:early],dep[:early],pos[:early],rot[:early])
    reference=next(r for r in read(O/'scores'/(name+'.json'))['windows'] if r['first']==48)
    assert all(full[k]==reference[k] for k in ('eligible','detected','visible'))
    for label in ('raw8','raw20','photon8','photon20'):
        m=full['methods'][label];q=reference['methods'][label]
        assert abs(m['full']['mean_db']-q['full'])<1e-10 and abs(m['crop8']['mean_db']-q['crop8'])<1e-10
        if full['eligible']:assert abs(m['common']['epe']-q['epe'])<1e-10
    out.mkdir(exist_ok=True,parents=True);clocks.mkdir(exist_ok=True,parents=True)
    write(out/(name+'.json'),dict(clip=name,family=spec['family'],branch=spec['branch'],first_sensor_s=cut,early_frames=early,frames=per,full=full,early=pre))
    write(clocks/(name+'.json'),dict(cpu=cpu,times=timers))
    return name
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('scores',type=Path);parser.add_argument('clocks',type=Path);parser.add_argument('--cpus',default='23,25');a=parser.parse_args()
    cpus=list(map(int,a.cpus.split(',')));clips=read(P/'design.json')['clips']
    with ProcessPoolExecutor(len(cpus)) as pool:
        for v in pool.map(work,[(r,cpus[i%len(cpus)],a.scores,a.clocks) for i,r in enumerate(clips)]):print(v,flush=True)
