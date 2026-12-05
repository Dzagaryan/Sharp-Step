import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import cv2
from scipy.spatial.transform import Rotation,Slerp
from tracking import ARMS,FORK,track
H=Path(__file__).resolve().parent;RUNS=H.parents[1];ROOT=H.parents[2]
NOV=RUNS/'sharpstep-campaign-20261128';CORP=RUNS/'go2-gs-corpus-v1';BR=RUNS/'north-star-fast-turn-preview-physics-dev-v1'
sys.path[:0]=[str(ROOT/'restoration'),str(ROOT),str(ROOT/'control_gs')]
from evaluate_feature_tracks import reference_tracks,grayscale
from render import save_npz,write_json,to_uint8,Renderer,quadrature
from photon_restore import filter_rgb
sys.path.insert(0,str(NOV/'image-noise-confirm'))
import capture_area as area
cv2.setNumThreads(1)
SPLITS={'normal':np.arange(12),'gap':np.r_[0:4,8:12]}
def read(p):return json.loads(p.read_text())
def all_specs(stage):
    if stage=='fork':return read(BR/'design.json')['clips']
    if stage=='transfer':return read(NOV/'specialist-confirm/design.json')['clips'][:30]
    return [s for s in read(CORP/'design.json')['clips'] if s['split']==stage]
def sensors(z):
    t=z['time_s'];got=z['imu_available_s'] if 'imu_available_s' in z else t
    omega=z['imu'].reshape((-1,6))[:,:3].astype('f8')
    assert len(t)==len(got)==len(omega) and np.all(np.diff(t)>0) and np.all(np.diff(got)>0)
    return t,got,omega
def poses(z,cs):
    t=z['time_s'];xyz=z['camera_position_m'].reshape(-1,3);q=z['camera_orientation_wxyz'].reshape(-1,4)
    return np.stack([np.interp(cs,t,col) for col in xyz.T],axis=-1),Slerp(t,Rotation.from_quat(q[:,[1,2,3,0]]))(cs).as_matrix()
def anchors(sharp,depth,pos,rr):
    sharpgray=cv2.cvtColor(sharp,cv2.COLOR_RGB2GRAY)
    tables=[reference_tracks(sharpgray,depth,pos,rr,max_depth=z) for z in (None,1.)]
    return np.concatenate([v[0] for v in tables],axis=1),tables[0][0].shape[1]
def get_packet(spec):
    d=BR/'physical'/spec['clip_id'];m=next(v for v in read(d/'wire.json')['events'] if v['kind']=='observer')
    raw=bytes.fromhex(m['hex']);assert hashlib.sha256(raw).hexdigest()==m['sha256']
    q=json.loads(raw);assert q==m['packet']
    return (m['sim_s'],q['apply_sim_s'],q['end_sim_s'],q['yaw_rad_s'])
def fork_data(spec,packet):
    key=spec['clip_id'];file=BR/'physical'/key/'physics/trajectory.npz'
    with np.load(file) as z:
        gy=sensors(z);all_cs=(np.arange(150)+.5)/30
        p,r=poses(z,all_cs)
        start=int(np.argmin(abs(all_cs-(packet[1]-.040))))-3
        ids=start+np.arange(12)
        cam=Renderer.from_pose(p[0],r[0],spec['scene_seed'],True)
        # Share the geometry across branches. Correct on the original, physically identical prefix only.
        prefix=gy[0]<=packet[0]+1e-10
        cam.position=z['camera_position_m'].reshape(-1,3)[prefix]
        area.HERE=H/'fork-scene';area.correct(cam,spec['clip_id'])
        integ=area.SpatialIntegrator(cam,2)
        ts,weights=quadrature(all_cs[ids],20,48)
        pp,rr=poses(z,ts.ravel());pp=pp.reshape(12,48,3);rr=rr.reshape(12,48,3,3)
        out=[];depth=[];firstsharp=None
        for j,i in enumerate(ids):
            sharp,clean=area.radiance(integ,(p[i],r[i]),(pp[j],rr[j]),weights)
            if j==0:firstsharp=to_uint8(sharp)
            rng=np.random.default_rng([301107,spec['seed'],int(i)])
            noisy=to_uint8((rng.poisson(2500*clean)+rng.normal(0,3,clean.shape))/2500)
            out.append(filter_rgb(noisy,1000,20));cam.paint(p[i],r[i]);depth.append(cam.depth.copy())
        truth,na=anchors(firstsharp,np.stack(depth),p[ids],r[ids])
        return gy,[(start,all_cs[ids],np.stack(out),truth,na)]
def get_data(stage,spec):
    key=spec['clip_id']
    if stage=='fork':
        pkt=get_packet(spec)
        gy,groups=fork_data(spec,pkt)
        return gy,groups,pkt
    groups=[]
    if stage=='transfer':
        with np.load(NOV/'specialist-confirm/motion'/(key+'.npz')) as z:gy=sensors(z)
        for start in (38,98):
            stem=f'{key}-{start}.npz';dr=NOV/'specialist-track'
            with np.load(dr/'images'/stem) as im,np.load(dr/'traces'/stem) as tr:
                truth=np.concatenate([tr['all_truth'],tr['near1_truth']],axis=1)
                groups.append((start,im['centers_s'],im['photon'],truth,tr['all_truth'].shape[1]))
    else:
        with np.load(CORP/'motion'/(key+'.npz')) as z,np.load(CORP/'frames'/(key+'.npz')) as im:
            gy=sensors(z);b=im['blur_20ms'];d=im['depth_z_m'];sh=im['target']
            assert np.allclose(im['reference_s'],z['reference_s'])
            for start in (38,98):
                ids=start+np.arange(12);cs=im['reference_s'][ids]
                p,r=poses(z,cs);truth,na=anchors(sh[start],d[ids],p,r)
                groups.append((start,cs,b[ids],truth,na))
    return gy,groups,None
def evaluate(stage,spec):
    key=spec['clip_id'];dest=H/'scores'/stage/(key+'.json')
    if dest.exists():return
    gy,groups,packet=get_data(stage,spec)
    methods=ARMS+(FORK if stage=='fork' else ())
    rows=[];trace={}
    for start,cs,color,truth,n_all in groups:
        gray=grayscale(color)
        for schedule,ids in SPLITS.items():
            frames=[gray[i] for i in ids];known=truth[ids];stamp=cs[ids]
            root=f'{start}_{schedule}';trace[root+'_truth']=known
            out={};jump=4 if schedule=='gap' else 8
            for arm in methods:
                coords,pred,t,history=track(arm,frames,stamp,known[0],gy,packet,known if arm=='oracle' else None)
                trace[root+'_'+arm+'_uv']=coords;trace[root+'_'+arm+'_guess']=pred
                trace[root+'_'+arm+'_time']=t;trace[root+'_'+arm+'_cut']=history
                d=np.linalg.norm(coords-known,axis=-1)/2;pr=np.linalg.norm(pred-known,axis=-1)/2
                alive=np.logical_and.accumulate(np.isfinite(d)&(d<=.75),axis=0)
                safe=np.clip(np.nan_to_num(d,nan=2.),0,2)
                vals={}
                for name,ix in [('all',slice(0,n_all)),('near1',slice(n_all,None))]:
                    if not len(d[-1,ix]):vals[name]=None;continue
                    prior=pr[jump,ix];good=np.isfinite(prior)
                    vals[name]=dict(n=len(d[-1,ix]),epe=float(safe[-1,ix].mean(dtype='f8')),ret=float(alive[-1,ix].mean()*100),jump_epe=float(safe[jump,ix].mean(dtype='f8')),
                        jump_pred=float(np.mean(prior[good])) if good.any() else None,
                        jump_prior_count=int(good.sum()),jump_flow=float(np.isfinite(d[jump,ix]).mean()*100))
                out[arm]=vals
            rows.append(dict(start=start,schedule=schedule,total=len(truth[0]),all=n_all,methods=out))
    save_npz(H/'traces'/stage/(key+'.npz'),trace)
    write_json(dest,dict(key=key,unit=spec.get('family',key),source=stage,packet=packet,windows=rows))
    print(stage,key,flush=True)
def lane(item):
    stage,core,specs=item
    os.sched_setaffinity(0,{core})
    for spec in specs:evaluate(stage,spec)
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('stage',choices=('train','validation','transfer','fork'))
    stage=arg.parse_args().stage
    if stage in ('validation','transfer'):assert (H/'SELECTION.json').exists()
    s=all_specs(stage);cores=(2,4,6,7)
    with ProcessPoolExecutor(4) as pool:list(pool.map(lane,[(stage,core,s[i::4]) for i,core in enumerate(cores)]))
