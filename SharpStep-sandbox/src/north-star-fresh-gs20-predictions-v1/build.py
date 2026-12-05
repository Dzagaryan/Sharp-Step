"""Точное применение старого GS nominal к настоящим потокам свежей физики без truth pose."""
from pathlib import Path
import argparse,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parent/'north-star-motion-dev-v1'
FRESH=ROOT.parent/'north-star-fresh-gs20-motion-dev-v1'
CORPUS=ROOT.parent/'go2-gs-corpus-v1'
sys.path.insert(0,str(SRC))
from evaluate import SPAN,streams,features,predict
LAGS=dict(imu=[0,.05,.10,.20],joint=[0,.02,.04,.08,.12],stance=[0,.02,.04,.08,.12],cmd=[0,.04,.10,.20],target=[0,.02,.04,.08,.12])
KEYS=('S_joint','C_joint')
INPUT=('time_s','imu','joints','contacts_n','body_command_m_s_rad_s','body_command_available_s','body_command_issued_s','joint_target_issued_rad','joint_target_available_s','joint_target_issued_s')
def load_input(path,reference):
    with np.load(path,allow_pickle=False) as src:
        d={k:src[k] for k in INPUT}
        if reference:
            d={k:(v[None] if v.ndim>=2 else v) for k,v in d.items()};center=src['reference_s']
        else:
            center=(np.arange(150)+.5)/30
    return d,center

def frozen(d,center):
    ready=center+.010;ch=streams(d,0,'nominal')
    earliest=max(arr[0]+max(LAGS[k]) for k,(arr,_,_) in ch.items())
    valid=ready>=earliest-1e-12
    X,gyro=features(ch,ready[valid]);models={}
    for mode in KEYS:
        with np.load(SRC/f'model-nominal-{mode}.npz',allow_pickle=False) as m:models[mode]={k:m[k] for k in m.files}
    rows={k:np.zeros((len(center),5,6),'f4') for k in (*KEYS,'gyro')}
    for k in KEYS:rows[k][valid]=predict(models[k],X[k],gyro)
    rows['gyro'][valid]=gyro
    out=dict(ref_s=center,relative_time_s=SPAN,frame_id=np.arange(len(center),dtype=np.int32),history_valid=valid,ready_s=ready,**rows)
    # For every frame physically remove all source events still in flight before re-evaluating.
    # Computation with one-row vs batched BLAS may differ in intermediate float64 rounding.
    errors={k:0. for k in KEYS};evidence={};cut_sizes={}
    for k,(arr,meas,val) in ch.items():
        idx=np.searchsorted(arr,ready[:,None]-LAGS[k]+1e-12,'right')-1
        good=idx>=0
        assert np.all(arr[idx[good]]<=(ready[:,None]-LAGS[k])[good]+1e-11)
        rec=np.full(idx.shape,np.nan);rec[good]=arr[idx[good]]
        origin=np.full(idx.shape,np.nan);origin[good]=meas[idx[good]]
        evidence[k+'_arrival_s']=rec;evidence[k+'_measured_s']=origin;evidence[k+'_index']=idx
        cut_sizes[k]=[]
    j=0
    for i,cut in enumerate(ready):
        short={}
        for k,(a,t,v) in ch.items():
            lim=np.searchsorted(a,cut+1e-12,'right');cut_sizes[k].append(int(lim));short[k]=(a[:lim].copy(),t[:lim].copy(),v[:lim].copy())
        eligible=all(len(stream[0]) and stream[0][0]+max(LAGS[k])<=cut+1e-12 for k,stream in short.items())
        assert eligible==valid[i]
        if not eligible:
            for k in rows:assert not np.any(rows[k][i])
            continue
        x,g=features(short,np.asarray([cut]))
        np.testing.assert_array_equal(g[0].astype('f4'),rows['gyro'][i])
        for k in KEYS:
            np.testing.assert_array_equal(x[k][0],X[k][j])
            v=predict(models[k],x[k],g)[0].astype('f4')
            errors[k]=max(errors[k],float(np.max(np.abs(v-rows[k][i]))))
            np.testing.assert_array_equal(v,rows[k][i])
        j+=1
    assert j==valid.sum()
    return out,evidence,dict(prefixes=len(center),valid=int(j),cold_frames=np.flatnonzero(~valid).tolist(),max_prefix_abs_difference=errors,
        feature_width={k:X[k].shape[-1] for k in KEYS},truncated_source_lengths=cut_sizes)

def main(dest):
    D=json.loads((FRESH/'design.json').read_text());outdir=dest/'predictions';tr=dest/'history';outdir.mkdir(parents=True,exist_ok=True);tr.mkdir(parents=True,exist_ok=True)
    audit={}
    for c in D['clips']:
        k=c['clip_id'];p=FRESH/'physical'/k
        d,center=load_input(p/'physics/trajectory.npz',False)
        with np.load(p/'native-events.npz') as z:
            for key,saved in [('body_command_m_s_rad_s','body_request'),('joint_target_issued_rad','joint_applied')]:np.testing.assert_array_equal(d[key][0,1:],z[saved])
            for key in ['joint_target_issued_s','body_command_issued_s']:
                np.testing.assert_allclose(d[key][1:],z['motor_s'],rtol=0,atol=1e-12)
            np.testing.assert_array_equal(d['time_s'],z['sim_s']);np.testing.assert_allclose(np.diff(z['imu_last_updated_s']),.005,rtol=0,atol=2e-6)
        with np.load(FRESH/'images'/k/'frame-clock.npz') as z:np.testing.assert_array_equal(center,z['center_s'])
        out,evidence,audit[k]=frozen(d,center)
        np.savez_compressed(outdir/(k+'.npz'),**out);np.savez_compressed(tr/(k+'.npz'),**evidence)
    d,center=load_input(CORPUS/'motion/01.npz',True)
    out,evidence,proof=frozen(d,center);arch=SRC/'gs-predictions/01.npz'
    with np.load(arch) as ref:
        for k,x in out.items():np.testing.assert_array_equal(x,ref[k])
        proof['identical_fields']=list(out);proof['archived_fields']=list(ref.files)
    (dest/'history-proof.json').write_text(json.dumps(dict(fresh=audit,original_train_01=proof),indent=1)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,default=ROOT);a=p.parse_args();main(a.destination)
