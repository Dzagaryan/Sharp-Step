"""Causal GS5/GS20 geometry and matched actuation-time frontiers on standalone validation."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from evaluate import HERE, errors, features, fit, predict, split, streams
from gs_predict import PACKAGE

MODES=('S_joint','C_joint')
PHASES=(0.,.010)
WAITS=(0,5,10,20,40,80,100)
TOLERANCES=(.4,.6,.8,1.)


def track(z,k,center,span):
    t=z['time_s'];query=center[:,None]+span
    world=np.stack([np.interp(query,t,xyz) for xyz in z['camera_position_m'][k].T],axis=2)
    r=Slerp(t,Rotation.from_quat(z['camera_orientation_wxyz'][k][:,[1,2,3,0]]))(query.ravel()).as_matrix().reshape(len(center),5,3,3)
    inv=r[:,2].transpose(0,2,1)
    pos=np.einsum('bij,btj->bti',inv,world-world[:,2:3]);rv=Rotation.from_matrix((inv[:,None]@r).reshape(-1,3,3)).as_rotvec().reshape(pos.shape)
    return np.concatenate([pos,rv],axis=2)


def packed_sources():
    old=[];new=[]
    fields={'time_s','camera_orientation_wxyz','camera_position_m','imu','joints','contacts_n','body_command_m_s_rad_s','joint_target_issued_rad',
            'body_command_available_s','body_command_issued_s','joint_target_available_s','joint_target_issued_s','joint_target_applied_s'}
    for path in split()[0]:
        with np.load(path,allow_pickle=False) as store:
            z={name:store[name] for name in fields}
            for k in range(z['imu'].shape[0]):old.append((path.parent.parent.name,z,k,streams(z,k,'nominal')))
    for spec in json.loads((PACKAGE/'design.json').read_text())['clips']:
        if spec['split']!='validation':continue
        with np.load(PACKAGE/'motion'/f"{spec['clip_id']}.npz",allow_pickle=False) as store:
            z={name:v[None] if (v:=store[name]).ndim>=2 else v for name in fields}
        new.append((spec['clip_id'],z,0,streams(z,0,'nominal')))
    return old,new


def rows(sources,exposure,train):
    span=np.linspace(-exposure/2,exposure/2,5);output=[]
    for clip,z,k,ch in sources:
        frames=np.arange(16,int((z['time_s'][-1]-.16)*30)) if train else np.arange(9,145)
        for phase in PHASES:
            center=frames/30+phase+exposure/2
            gold=track(z,k,center,span)
            output.append((clip,int(1000*phase),z['joint_target_applied_s'],ch,center,gold))
    return output


def label_ms(value):return 'preopen' if value is None else str(value)


def prepared(row,exposure,wait):
    _,_,_,channels,center,gold=row
    ready=center+(-exposure/2 if wait is None else exposure/2+wait*.001)
    fv,prior=features(channels,ready)
    return fv,prior*(exposure/.020),gold


def sweep(exposure,train,val):
    train=rows(train,exposure,True);val=rows(val,exposure,False)
    scans={}
    for wait in (None,*WAITS):
        acq=[(None,[prepared(row,exposure,wait)]) for row in train]
        heads={m:fit(acq,m) for m in MODES};seedvals={}
        for row in val:
            clip,phase,*_=row;fv,prior,gold=prepared(row,exposure,wait)
            seedvals[f'{clip}/{phase}']={}
            for m in MODES:
                err=errors(predict(heads[m],fv[m],prior),gold)
                seedvals[f'{clip}/{phase}'][m]=2*err['proj_rmse_px_1.0m']
        avg={m:float(np.mean([d[m] for d in seedvals.values()])) for m in MODES}
        scans[label_ms(wait)]=dict(mean_native_projection_rmse_px=avg,by_clip_phase=seedvals)
    comp={}
    for tol in TOLERANCES:
        chosen={}
        for m in MODES:
            qualified=[w for w in (None,*WAITS) if scans[label_ms(w)]['mean_native_projection_rmse_px'][m]<=tol]
            chosen[m]=label_ms(qualified[0]) if qualified else 'unmet'
        result={'earliest_decision':chosen}
        if 'unmet' not in chosen.values():
            w={m:0 if tag=='preopen' else int(tag) for m,tag in chosen.items()}
            phasevals={}
            for phase in (0,10):
                deltas=[]
                for _,rp,ticks,_,center,_ in val:
                    if rp!=phase:continue
                    # Model post-frame work identically on both arms; this is not measured end-to-end throughput.
                    ts={m:ticks[np.searchsorted(ticks,center+exposure/2+w[m]*.001+.003-1e-12)] for m in MODES}
                    deltas.extend((ts['S_joint']-ts['C_joint'])*1000)
                d=np.asarray(deltas)
                phasevals[str(phase)]=dict(mean_ms=float(d.mean()),p95_ms=float(np.percentile(d,95)),fraction_earlier=float(np.mean(d>1e-7)))
            result.update(wait_saving_after_exposure_ms=w['S_joint']-w['C_joint'],action_difference_by_trigger_phase_ms=phasevals)
        comp[str(tol)]=result
    return dict(sweep=scans,qualified_frontiers=comp)


if __name__=='__main__':
    train,val=packed_sources();out={}
    for ms in (5,20):
        out[str(ms)]=sweep(ms/1000,train,val)
        print(ms, [(k,{m:round(v,3) for m,v in row['mean_native_projection_rmse_px'].items()}) for k,row in out[str(ms)]['sweep'].items()],flush=True)
    out['clock_analysis']={'fps':30,'recorded_control_hz':50,'identical_exposure_zero_wait_earliest_sensor_wait_advantage_ms':0,
       'short_5_vs_long_20_availability_ms_saving_by_anchor':{'trigger_at_exposure_start':15.,'center':7.5,'end':0.},
       'post_frame_decoder_scenario_ms':3.,'scored_frames_per_seed_and_phase':136,'validation_seeds':10,'phase_ms':[0,10]}
    (HERE/'latency-frontier.json').write_text(json.dumps(out,indent=2)+'\n')
