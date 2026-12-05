"""One fixed-coefficient transfer to both declared evaluation cohorts."""
import hashlib
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.spatial.transform import Slerp,Rotation

from estimator import HERE,RUNS,COLS,MASKS,WEIGHT_SCHEMES,read,save,outcome,report
from acquire import KEYS,features,store_frame,measurements,scores,reference_tracks,follow_tracks
sys.path.insert(0,str(RUNS/'north-star-visual-stop-dev-v1'))
from optical import LampWorld,TileNoise,FRACTIONS,filter_rgb,to_uint8,digest
from paced_filters import ArchiveDecoder
import cv2

WALL=RUNS/'north-star-window-live-v1'
IDS=np.arange(36,48)


def confirm():
    cases=[]
    for p in sorted((RUNS/'north-star-window-bound-v1'/'scores').glob('*.json')):
        d=read(p);name=d['case'];group=name.rsplit('-',1)[0]
        packet=features(RUNS/'north-star-preview-confirm-v1'/'cases'/name/'physics/trajectory.npz',36.5/30)
        d.update(group=group,features=packet)
        prev=read(RUNS/'north-star-window-policy-v1'/'scores'/(name+'.json'))['windows']['36']
        assert prev['eligible']==d['eligible']
        for k in ('S_photon','C_active_photon','GS8_motion_photon'):
            d['reference'][k]=[prev['arms'][k][c] for c in COLS]
        cases.append(d)
    assert len(cases)==36
    return cases


def wall_case(spec,branch):
    base=spec['clip_id']+'-'+branch
    folder=WALL/'cases'/(base+'-F8-stop');assert (folder/'finished.txt').is_file()
    trace=folder/'physics/trajectory.npz'
    with np.load(trace) as a:
        t=a['time_s'];xyz=a['camera_position_m'][0];q=a['camera_orientation_wxyz'][0]
    motion=Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))
    def poses(tt):return np.stack([np.interp(tt,t,x) for x in xyz.T],axis=1),motion(tt).as_matrix()
    centers=(IDS+.5)/30
    assert centers[-1]+.004<spec['signal_s']
    p,r=poses(centers);seed=spec['scene_seed'];world=LampWorld(seed,'stop',spec['signal_s'])
    world.view.atlas=world.atlas['go']
    noise=TileNoise(seed,1000,'serial',pin=False);sharp=[];depth=[]
    rgb={k:[] for k in KEYS if k!='sharp'}
    gray={k:np.empty((12,216,384),dtype='u1') for k in KEYS}
    ps={k:np.empty((12,2),dtype='f8') for k in rgb}
    for j,i in enumerate(IDS):
        world.view.paint(p[j],r[j]);truth=to_uint8(world.view.linear);sharp.append(truth);depth.append(world.view.depth.copy())
        images={}
        for ms in (2,8):
            tt=centers[j]+FRACTIONS*(ms/1000)
            positions,rotations=poses(tt)
            linear,red,_=world.acquire(tt,positions,rotations)
            assert not any(red)
            noise.prepare(int(i),ms);raw=noise.acquire(linear,int(i),ms)
            images['raw'+str(ms)]=raw;images['photon'+str(ms)]=filter_rgb(raw,1000,ms)
        for k,v in images.items():rgb[k].append(v)
        store_frame(j,images,truth,gray,ps)
    noise.close()
    depth=np.stack(depth)
    metric=measurements(gray,ps,depth,p,r,slice(0,12))
    target,_,_=reference_tracks(gray['sharp'][0],depth,p,r,max_depth=1.)
    ok=follow_tracks(gray['sharp'],target,2.)[0][-1] if target.shape[1] else np.empty(0,bool)
    seq=[list(gray['photon2']),list(gray['photon8'])];psn=np.stack([ps['photon2'],ps['photon8']])
    checked=[];archive_decoder=ArchiveDecoder(trace)
    for arm in ('F8','S','C'):
        compare=WALL/'cases'/(base+'-'+arm+'-stop')
        assert (compare/'finished.txt').is_file()
        with np.load(compare/'physics/trajectory.npz') as a:
            mask=t<=centers[-1]+.010
            np.testing.assert_array_equal(xyz[mask],a['camera_position_m'][0,mask]);np.testing.assert_array_equal(q[mask],a['camera_orientation_wxyz'][0,mask])
        with np.load(compare/'vision/centers.npz') as a:
            np.testing.assert_allclose(a['position_m'][IDS],p,atol=1e-7,rtol=0);np.testing.assert_allclose(a['rotation'][IDS],r,atol=1e-7,rtol=0)
        log=read(compare/'vision/camera.json')['frames']
        with np.load(compare/'vision/camera.npz') as a:raw=a['raw_rgb'][IDS];enh=a['enhanced_rgb'][IDS]
        bits=[]
        for j,i in enumerate(IDS):
            ms=log[i]['exposure_ms']; bits.append('1' if ms==8 else '0')
            np.testing.assert_array_equal(raw[j],rgb['raw'+str(ms)][j]);np.testing.assert_array_equal(enh[j],archive_decoder.restore(raw[j],int(i),ms))
            assert digest(raw[j])==log[i]['raw_sha'] and digest(enh[j])==log[i]['enhanced_sha']
        mask=''.join(bits)
        if arm=='F8':assert mask=='1'*12
        else:metric['reference'][{'S':'S_photon','C':'C_active_photon'}[arm]]=scores(seq,target,ok,psn,mask)
        live_seq=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in enh]
        live_err=(enh.astype('f4')-np.stack(sharp))**2
        live_ps=np.stack([10*np.log10(255**2/v.mean(axis=(1,2,3),dtype='f8')) for v in (live_err,live_err[:,8:-8,8:-8])],axis=1)
        metric['reference']['actual_'+arm+'_motion']=scores([live_seq,live_seq],target,ok,np.stack([live_ps,live_ps]),'1'*12)
        checked.append(dict(arm=arm,mask=mask,raw_equal=12,enhanced_equal=12))
    return dict(case=base,group=spec['clip_id'],speed_m_s=spec['speed'],features=features(trace,centers[0]),
                sharp_sha=digest(np.stack(sharp)),checks=checked,**metric)


def summarize_cohort(name,rows,model):
    result={}
    low,high=np.array(model['warm_range'])
    for scheme in WEIGHT_SCHEMES:
        evaluated=[outcome(model['schemes'][scheme]['params'],c) for c in rows]
        for row in evaluated:
            v=np.asarray(row['features']['vector'])
            row['in_train_ranges']=((v>=low)&(v<=high)).tolist()
        result[scheme]=dict(summary=report(evaluated),cases=evaluated)
    save(HERE/(name+'.json'),result)


if __name__=='__main__':
    subprocess.run(['sha256sum','--quiet','-c','fit-freeze.sha256'],cwd=HERE,check=True)
    model=read(HERE/'models.json')
    des=read(WALL/'design.json')
    data=[wall_case(s,b) for s in des['clips'] for b in ('left','right','straight')]
    save(HERE/'wall-optical-witness.json',[dict(case=r['case'],sharp_sha=r['sharp_sha'],checks=r['checks']) for r in data])
    summarize_cohort('wall',data,model)
