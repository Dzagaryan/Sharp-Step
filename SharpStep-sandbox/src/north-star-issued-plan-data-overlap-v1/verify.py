"""Read-only intersection and direct twin-prefix checks on previously collected mechanical arrays."""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Slerp, Rotation
H=Path(__file__).resolve().parent
R=H.parent
N=dict(sparse3="north-star-preview-forks-v1",sparse12="north-star-preview-confirm-v1",turnstop="north-star-turn-stop-native-v1",dense="north-star-dense-commands-dev-v1",acquisition="north-star-acquisition-confirm-v1")
read=lambda p:json.loads(p.read_text())
def data(file):return np.load(file,allow_pickle=False)
def hashv(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def frame_overlap(): 
    origin=R/'go2-gs-corpus-v1';m=read(origin/'manifest.json');orig={}
    for v in m['clips']:
        with data(origin/v['motion']) as z:
            assert z['joints'].shape[-1]==24
            assert np.array_equal(z['body_command_issued_s'],z['body_command_available_s'])
            np.testing.assert_array_equal(z['body_command_issued_s'],z['body_command_policy_use_s'])
            orig[(hashv(z['time_s']),hashv(z['camera_position_m'].reshape(-1,3)),hashv(z['camera_orientation_wxyz'].reshape(-1,4)))]=v['clip_id']
    assert len(orig)==60
    return orig
def read_motion(p):
    with data(p/'physics/trajectory.npz') as z:
        return dict(time=z['time_s'],c=z['camera_position_m'][0],q=z['camera_orientation_wxyz'][0],imu=z['imu'][0],joints=z['joints'][0],forces=z['contacts_n'][0],ti=z['joint_target_issued_s'],target=z['joint_target_issued_rad'][0],body=z['body_command_m_s_rad_s'][0])
def bus(p):
    ev=read(p/('preview-events.json' if (p/'preview-events.json').is_file() else 'bus.json'))['events']
    send=[x for x in ev if x['kind']=='issued'];motor=[x for x in ev if x['kind']=='motor_received'];cam=[x for x in ev if x['kind']=='observer_received']
    key='wire_sha256' if 'wire_sha256' in send[0] else 'sha'
    for a,b in zip(send,motor,strict=True):assert a[key]==b[key] and a['packet']==b['packet']
    if cam:
        for a,b in zip(send,cam,strict=True):assert a[key]==b[key] and a['packet']==b['packet']
    return dict(commands=[x['packet'] for x in send],rx=[x['sim_s'] for x in cam],motor_rx=[x['sim_s'] for x in motor])
def prefix(a,b,on):
    np.testing.assert_array_equal(a['time'],b['time']);np.testing.assert_array_equal(a['ti'],b['ti'])
    out={}
    for k in ['c','q','imu','forces','joints','target','body']:
        times=a['ti'] if k in ['target','body'] else a['time']
        mask=times<on-1e-9 if k in ['target','body'] else times<=on+1e-9
        out[k]=dict(n=int(mask.sum()),identical=bool(np.array_equal(a[k][mask],b[k][mask])))
        dif=np.flatnonzero(np.any(a[k]!=b[k],axis=1));out[k]['first_different_s']=None if not len(dif) else float(times[dif[0]])
    return out
def proxy(t,poses,quats,centers):
    rot=Slerp(t,Rotation.from_quat(quats[:,[1,2,3,0]]));tt=centers[:,None]+np.linspace(-.01,.01,5)
    pos=np.column_stack([np.interp(tt.ravel(),t,col) for col in poses.T]).reshape(-1,5,3)
    mat=rot(tt.ravel()).as_matrix().reshape(-1,5,3,3)
    u,v=np.meshgrid(np.array([.25,.50,.75])*383,np.array([.25,.50,.75])*215)
    rays=.75*np.column_stack((np.ones(9),(191.5-u.ravel())/276,(107.5-v.ravel())/276))
    world=pos[:,2,None,:]+np.einsum('tij,pj->tpi',mat[:,2],rays)
    local=np.einsum('tkpj,tkji->tkpi',world[:,None,:,:]-pos[:,:,None,:],mat)
    projected=276*local[:,:,:,1:]/local[:,:,:,:1]
    return np.quantile(np.linalg.norm(projected[:,:,None]-projected[:,None,:],axis=-1).max(axis=(1,2)),.9,axis=1)/2
def work(out):
    original=frame_overlap();mrange=read(R/'north-star-original-motion-range-v1/results.json');threshold=mrange['train_q75_px192'];summary={};candidates={}
    for name in ['sparse3','sparse12','turnstop','dense']:
        root=R/N[name];spec=read(root/'design.json');rows=[];evidence=[]
        for route in (s['clip_id'] for s in spec['clips']):
            members=['A','B','Z'] if name=='dense' else ['positive','negative','hold']
            paths=[root/'cases'/(route+'-'+tag+('-C' if name=='turnstop' else '')) for tag in members]
            states=[read_motion(p) for p in paths];wires=[bus(p) for p in paths]
            for p,z,w in zip(paths,states,wires,strict=True):
                assert z['joints'].shape==(len(z['time']),24);assert len(w['rx'])==len(w['commands'])
                match=original.get((hashv(z['time']),hashv(z['c']),hashv(z['q'])))
                assert match is None
                one=dict(case=p.name,packets=len(w['rx']),observer_lead_ms=[round(1000*(a['apply_sim_s']-b),6) for a,b in zip(w['commands'],w['rx'])],original_GS20_path_match=match)
                if name.startswith('sparse'):
                    ledger=read(p/'sensor-packet-ledger.json')['rows'];j=[s for s in ledger if s['kind']=='joint_encoders']
                    for entry in j:
                        k=round(entry['measured_sim_s']*200);assert abs(entry['available_sim_s']-z['time'][k]-.020)<1e-9
                        v=np.r_[z['joints'][k],z['forces'][k]].astype('f4')
                        assert hashv(v)==entry['values_sha256']
                    plan=read(p/'vision/photon-stages.json')['plans']['36']
                    one.update(encoder_packets=len(j),hero_center_s=plan['center_s'],hero_lock_s=plan['lock_s'],hero_ms=plan['exposure_ms'])
                elif name=='turnstop':
                    f=read(p/'vision/camera.json')['frames'][36];one.update(hero_center_s=f['center_s'],hero_ms=f['exposure_ms'])
                else:
                    short=read(R/'north-star-dense-commands-optics-v1/scores'/(p.name+'.json'))
                    long=read(R/'north-star-requested-exposure-dev-v1/scores'/(p.name+'.json'));cs=read(p/'choices.json')['frames']
                    centers=np.array([f['center_s'] for f in cs])
                    for i,(x,y) in enumerate(zip(short['frames'],long['frames'],strict=True)):
                        assert i==x['frame']==y['frame']==cs[i]['frame_id'];assert x['center_s']==y['center_s']==centers[i]
                        for key in ('sharp_sha','depth_sha'):assert x[key]==y[key]
                        assert y['actual_call_s']<=y['gs20_open_s']+1e-10
                    ray=proxy(z['time'],z['c'],z['q'],centers)
                    win=[dict(start=f['first'],ray=float(ray[f['first']:f['first']+12].mean()),support=f['eligible']) for f in long['windows']]
                    candidates[p.name]=win
                    one.update(center_count=len(centers),same_sharp_depth=True,windows=len(win),high=sum(v['ray']>=threshold for v in win),high_supported=sum(v['ray']>=threshold and v['support']>0 for v in win),hero=long['frames'][7]['center_s'])
                evidence.append(one)
            for i,j in [(0,1),(0,2),(1,2)]:
                on=next(a['apply_sim_s'] for a,b in zip(wires[i]['commands'],wires[j]['commands']) if a['yaw_rad_s']!=b['yaw_rad_s'])
                res=prefix(states[i],states[j],on);assert all(v['identical'] for v in res.values()),(name,route,i,j,res)
                rows.append(dict(case_a=paths[i].name,case_b=paths[j].name,on_s=on,details=res))
        summary[name]=dict(path_count=len(evidence),sister_pairs=len(rows),physical_exact=sum(all(v['identical'] for v in p['details'].values()) for p in rows),witnesses=evidence,pairs=rows)
    ar=R/N['acquisition'];conf=read(ar/'design.json');cal={};known={}
    for case_root in ['cases','clock']:
        checks=[]
        for p in sorted((ar/case_root).iterdir()):
            if not p.is_dir():continue
            wire=bus(p);pack=wire['commands'][0];z=read_motion(p);assert z['joints'].shape[1]==24
            idx=p.name.split('-')[2];known.setdefault(idx,set()).add(pack['yaw_rad_s'])
            found=original.get((hashv(z['time']),hashv(z['c']),hashv(z['q'])));assert found is None
            ev=dict(case=p.name,actual_direction=pack['yaw_rad_s'],observer_lead_ms=None if not wire['rx'] else round((pack['apply_sim_s']-wire['rx'][0])*1000,6),nq=nq(z),same_original=False)
            if case_root=='cases':
                with data(p/'vision/exposure-clock.npz') as a:
                    c=a['center_native_s'];np.testing.assert_allclose(c,(a['frame_id']+.5)/30-.006,rtol=0,atol=1e-9)
                    ev['own_center36']=float(c[36]);ev['nominal_center36']=(36.5)/30;ev['frames']=len(c)
            else:assert not (p/'vision').exists()
            checks.append(ev)
        cal[case_root]=checks
    assert len(known)==12 and all(len(z)==1 for z in known.values())
    published=mrange['domains']['test/20']['stats']
    ans=dict(verified=summary,acquisition=cal,fixed_direction_by_state={k:list(v) for k,v in known.items()},dense_originalproxy= dict(threshold=threshold,windows=candidates),original_test=published)
    out.write_text(json.dumps(ans,indent=2,allow_nan=False)+'\n')
def nq(z):return z['joints'].shape[1]
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);work(ap.parse_args().out)
