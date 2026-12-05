"""Replay two physical shutters on one recorded controller path. F8 must match each acquired component."""
import argparse,ctypes,sys
from functools import partial
import cv2,numpy as np
from scipy.spatial.transform import Rotation,Slerp
from common import HERE,RUNS,LIVE,PRE,read,write,load,digest
sys.path[:0]=[str(RUNS/'north-star-visual-stop-dev-v1'),str(RUNS.parent/'control_gs'),str(RUNS.parent/'restoration'),str(RUNS.parent)]
from optical import LampWorld,FRACTIONS,to_uint8
from photon_restore import filter_rgb
from evaluate_feature_tracks import reference_tracks,follow_tracks
light=load('frozen_light',PRE/'light_policy.py')
est=load('frozen_sensor_features',RUNS/'north-star-original-pre-blur-v1/study.py')
chroma=load('frozen_chroma',RUNS/'north-star-chroma-exact-bench-v1/fast_chroma.py')
MODEL=read(PRE/'model.json')
cv2.setNumThreads(1)

def motion(case,centers):
    with np.load(case/'physics/trajectory.npz') as z,np.load(case/'actual-actions.npz') as a:
        t=z['time_s'];p=z['camera_position_m'][0];q=z['camera_orientation_wxyz'][0]
        inputs={k:(t,z[n][0]) for k,n in [('imu','imu'),('joints','joints'),('feet','contacts_n')]}
        for k,v,n,clock in [('B','command_body_3','body_command_m_s_rad_s','body_command_available_s'),('J','processed_joint_targets_12','joint_target_issued_rad','joint_target_available_s')]:
            stamp=a['applied_s'];idx=np.searchsorted(z[clock],stamp-1e-8)
            np.testing.assert_allclose(z[clock][idx],stamp,rtol=0,atol=1e-9)
            np.testing.assert_array_equal(a[v],z[n][0][idx].astype('f4'))
            assert (a['issued_host_monotonic_s']<=a['applied_host_monotonic_s']).all()
            inputs[k]=(stamp,a[v])
    locks=np.floor((centers-.020)*200+1e-8)/200
    by={};audit={}
    for k,(t_,v) in inputs.items():
        by[k]=est.features(t_,v,locks)
        for i,lock in enumerate(locks):
            mask=t_<=lock
            np.testing.assert_array_equal(by[k][i],est.features(t_[mask],v[mask],locks[i:i+1])[0])
        ix=np.searchsorted(t_,locks,side='right')-1
        audit[k]=[float(t_[j]) if j>=0 else None for j in ix]
    bits={};pred={}
    with np.load(HERE/'weights.npz') as w:
        for k,names in {'S':['imu','joints','feet'],'F':['imu','joints','feet','B','J'],'B':['B']}.items():
            x=np.column_stack([by[n] for n in names]);avg,scale,co,mu=[w[f'{k}_{j}'] for j in range(4)]
            d=np.maximum(0.,np.expm1((x-avg)/scale@co+mu));pred[k]=d.tolist();bits[k]=d>=1.9910740651307515
    orient=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
    def pose(t_):
        return np.column_stack([np.interp(t_,t,col) for col in p.T]),orient(t_).as_matrix()
    return pose,locks,bits,pred,audit

def integrated(world,kernel,spec,t,pos,rot):
    view=world.view
    levels=np.where(t<spec['light_switch_s'],spec['light_before'],spec['light_after'])
    material=(t>=spec['signal_s']).astype('u1') if world.scheduled=='stop' else np.zeros(24,'u1')
    material+=np.where(levels>levels[0],2,np.where(levels<levels[0],4,0)).astype('u1')
    x=np.ascontiguousarray([view.basis.T@(v-view.origin) for v in pos],dtype='f8')
    r=np.ascontiguousarray([view.basis.T@v for v in rot],dtype='f8')
    summed=np.zeros((216,384,3),'f8')
    arr=[view.lens,x,r,view.bounds,view.boxes,world.atlas['go'],world.atlas['stop'],material,summed]
    kernel(0,216,216,384,24,world.atlas['go'].shape[1],*(a.ctypes.data for a in arr))
    if levels.min()!=levels.max():summed/=sum(levels)/(24*levels[0])
    return summed/24,levels

def sensor(linear,seed,i,ms,levels):
    n=float(levels.mean())*ms/8
    rgb=np.empty(linear.shape,'u1')
    for tile in range(6):
        sl=slice(36*tile,36*(tile+1));key=[289612,seed,i,40175391,ms,tile]
        noise=np.random.default_rng(np.random.SeedSequence([*key,0])).normal(0,3,linear[sl].shape)
        shot=np.random.default_rng(np.random.SeedSequence([*key,1])).poisson(n*linear[sl])
        rgb[sl]=np.rint(np.clip((shot+noise)/n,0.,1.)*255).astype('u1')
    return rgb

def db(a,b):
    e=(a.astype('f4')-b.astype('f4'))**2
    return [float(10*np.log10(255**2/v.mean(dtype='f8'))) for v in (e,e[8:-8,8:-8])]

def choose(centers,locks,bits,obs,forced=None):
    h=light.Policy(MODEL);dec=[];proof=[]
    for i,c in enumerate(centers):
        ms,src=h.prepare(i,c,None if bits is None else bits[i])
        if src is not None:
            assert src[3]<=locks[i]+1e-10
            if forced is not None and not forced[i]:
                src=None;ms=20
        h.accept(i,c,ms,obs[int(ms==20),i])
        dec.append(ms);proof.append(src)
    return dec,proof

def render(case,kind,spec,centers,pose):
    camera=read(case/'vision/camera.json')['frames'];witness=read(case/'acquisition-evidence.json')
    kernel=ctypes.CDLL(str(LIVE/'weighted.so')).add_group
    kernel.argtypes=[ctypes.c_int]*6+[ctypes.c_void_p]*9;kernel.restype=None
    world=LampWorld(spec['scene_seed'],kind,spec['signal_s'])
    n=len(centers);shape=(2,n,216,384)
    rawgray=np.empty(shape,'u1');phgray=np.empty(shape,'u1')
    pref=np.empty((n,216,384),'u1');depth=np.empty((n,216,384),'f4')
    obs=np.empty((2,n));phot=np.empty((3,2,n,2));lights=[];hashes=[]
    with np.load(case/'vision/camera.npz') as z:acquired=z['raw_rgb']
    with np.load(case/'vision/exposure-clock.npz') as z:native_times=z['subframe_native_s']
    xyz,rot=pose(centers)
    with np.load(case/'vision/centers.npz') as z:
        np.testing.assert_allclose(xyz,z['position_m'],rtol=0,atol=2e-7)
        np.testing.assert_allclose(rot,z['rotation'],rtol=0,atol=2e-7)
    for i,c in enumerate(centers):
        world.view.atlas=world.atlas['stop' if kind=='stop' and c>=spec['signal_s'] else 'go']
        world.view.paint(xyz[i],rot[i]);sharp=to_uint8(world.view.linear);depth[i]=world.view.depth;pref[i]=cv2.cvtColor(sharp,cv2.COLOR_RGB2GRAY)
        frame_hash=[];frame_light=[]
        for m,ms in enumerate((8,20)):
            t=c+FRACTIONS*(ms/1000)
            if ms==8:np.testing.assert_allclose(t,native_times[i],rtol=0,atol=1e-10)
            x,r=pose(t);linear,levels=integrated(world,kernel,spec,t,x,r);raw=sensor(linear,spec['scene_seed'],i,ms,levels)
            if ms==8:
                np.testing.assert_array_equal(levels,witness['sampled_light'][str(i)]['levels'])
                assert digest(linear)==witness['linear_sha256'][i],(i,'linear exact')
                np.testing.assert_array_equal(raw,acquired[i]);assert digest(raw)==camera[i]['raw_sha']
            obs[m,i]=light.observe(raw,ms)[0]
            restored=filter_rgb(raw,np.exp(obs[m,i]),ms)
            rawgray[m,i]=cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY);phgray[m,i]=cv2.cvtColor(restored,cv2.COLOR_RGB2GRAY)
            colored=chroma.recolor(restored,rawgray[m,i])
            np.testing.assert_array_equal(cv2.cvtColor(colored,cv2.COLOR_RGB2GRAY),rawgray[m,i])
            for k,a in enumerate((raw,restored,colored)):phot[k,m,i]=db(a,sharp)
            frame_hash.append([digest(v) for v in (linear,raw,restored,colored)])
            frame_light.append(int((levels==spec['light_after']).sum()))
        hashes.append(frame_hash);lights.append(frame_light)
    return pref,depth,xyz,rot,rawgray,phgray,obs,phot,lights,hashes

def one(row,out):
    name,branch,arm,kind=row;case=LIVE/'cases'/'-'.join(row)
    assert (case/'finished.txt').is_file() and arm=='F8'
    design=read(LIVE/'design.json');spec=next(v for v in design['clips'] if v['clip_id']==name)
    rec=read(case/'vision/camera.json')['frames'];centers=np.array([v['center_s'] for v in rec])
    np.testing.assert_allclose(centers,(np.arange(102)+.5)/30-.006,rtol=0,atol=1e-9)
    pose,locks,bits,pred,audit=motion(case,centers)
    pref,depth,x,r,raw,ph,obs,phot,lgt,hashes=render(case,kind,spec,centers,pose)
    future=np.where(centers>=spec['light_switch_s'],spec['light_after'],spec['light_before'])
    schedules={'fixed8':[8]*102,'fixed20':[20]*102,'meter':np.where(future==50,20,8).tolist()}
    proof={};fallback={};availability=[False]*2+[bool(z['ack_native_s'] is not None and z['ack_native_s']<=lock+1e-8) for z,lock in zip(rec[:-2],locks[2:],strict=True)]
    for k in ('L','S','F','B'):
        b=None if k=='L' else bits[k];seq,v=choose(centers,locks,b,obs)
        mutant=obs.copy()
        for i,ms in enumerate(seq):mutant[int(ms==8),i]=1e100
        assert (seq,v)==choose(centers,locks,b,mutant)
        for n in (2,17,spec['light_switch_frame']+1,102):
            assert (seq[:n],v[:n])==choose(centers[:n],locks[:n],b,obs[:,:n])
        schedules[k]=seq;proof[k]=v
        fallback[k]=choose(centers,locks,b,obs,availability)[0]
    for k in ('S','F'):schedules['motion-'+k]=np.where(bits[k],8,20).tolist()
    photos={n:{label:phot[j,(np.array(seq)==20).astype(int),np.arange(102)].tolist() for j,label in enumerate(('raw','Photon','C'))} for n,seq in schedules.items()}
    wins=[]
    for first in range(91):
        sl=slice(first,first+12)
        tr,corners,_=reference_tracks(pref[first],depth[sl],x[sl],r[sl],max_depth=1.)
        keep=follow_tracks(pref[sl],tr,2.)[0][-1] if tr.shape[1] else np.empty(0,bool)
        memo={};scores={}
        for k,sched in schedules.items():
            part=tuple(sched[sl]);outcome={}
            for post,gray in [('raw',raw),('Photon',ph)]:
                key=(part,post)
                if key not in memo:
                    v=None
                    if keep.any():
                        frames=[gray[int(ms==20),first+j] for j,ms in enumerate(part)]
                        survived,err=follow_tracks(frames,tr,2.)
                        e=np.clip(np.nan_to_num(err[-1,keep]/2.,nan=2.),0.,2.)
                        v=[float(e.mean(dtype='f8')),float(survived[-1,keep].mean())]
                    memo[key]=v
                outcome[post]=memo[key]
            outcome['C']=outcome['raw'];scores[k]=outcome
        wins.append(dict(first=first,detected=int(corners),visible=tr.shape[1],support=int(keep.sum()),scores=scores))
    data=dict(row=row,centers=centers.tolist(),switch=spec['light_switch_s'],mixed=spec['light_switch_frame'],before=spec['light_before'],after=spec['light_after'],locks=locks.tolist(),last_input=audit,predictions=pred,schedules=schedules,source=proof,after_subsamples=lgt,exposure_hashes=hashes,F8_source_available=availability,F8_ack_constrained_choices=fallback,observed_log=obs.tolist(),windows=wins,photos=photos)
    write(out/('-'.join(row)+'.json'),data)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('row',nargs=4);ap.add_argument('--out',type=__import__('pathlib').Path,default=HERE/'scores');v=ap.parse_args();one(v.row,v.out)
