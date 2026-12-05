"""Matched pre-open and shutter-close causality experiment on the new GS validation split."""
import json
from pathlib import Path

import numpy as np
from evaluate import HERE, SPAN, errors, features, fit, history, predict, split, streams, truth
from gs_predict import PACKAGE

METHODS = ('body_only','actuation_only','sensors','all')


def inputs(channels, ready):
    joint_features, gyro_prior = features(channels, ready)
    def sequence(name, lags):
        v, age = history(channels[name],ready,lags)
        return [v.reshape(len(v),-1),age,np.diff(v,axis=1).reshape(len(v),-1)]
    body = sequence('cmd',[0,.04,.10,.20])
    low = sequence('target',[0,.02,.04,.08,.12])
    zeros=np.zeros_like(gyro_prior)
    return {'body_only':(np.column_stack(body),zeros),
            'actuation_only':(np.column_stack(body+low),zeros),
            'sensors':(joint_features['S_joint'],gyro_prior),
            'all':(joint_features['C_joint'],gyro_prior)}


def extract(z, k, center, offset, verify):
    channels=streams(z,k,'nominal');ready=center+offset
    lags={'cmd':.2,'imu':.2,'target':.12,'joint':.12,'stance':.12}
    valid=ready >= max(c[0][0]+lags[name] for name,c in channels.items())-1e-12
    data=inputs(channels,ready[valid])
    if verify:
        for ix in (len(ready[valid])//3,2*len(ready[valid])//3):
            cut=ready[valid][ix]
            cropped={n:tuple(v[a<=cut+1e-12] for v in (a,t,x)) for n,(a,t,x) in channels.items()}
            checked=inputs(cropped,np.array([cut]))
            for method in METHODS:
                for sub, full in zip(checked[method],data[method]):
                    np.testing.assert_array_equal(sub[0],full[ix])
    return data,valid,truth(z,k,center)


def train_archive(offset):
    rows={m:[] for m in METHODS}
    for path in split()[0]:
        with np.load(path,allow_pickle=False) as z:
            t=z['time_s'];center=(np.arange(int(t[-1]*30))+.5)/30
            center=center[(center>.5)&(center+.01<=t[-1])]
            for k in range(z['camera_position_m'].shape[0]):
                data,valid,gold=extract(z,k,center,offset,False)
                for m,(matrix,prior) in data.items():
                    rows[m].append((None,[({m:matrix},prior,gold[valid])]))
    return {m:fit(rows[m],m) for m in METHODS}


def score(offset):
    models=train_archive(offset)
    data={};n_ready={}
    specs=json.loads((PACKAGE/'design.json').read_text())['clips']
    for spec in specs:
        if spec['split']!='validation': continue
        clip=spec['clip_id']
        path=PACKAGE/'motion'/f'{clip}.npz'
        with np.load(path,allow_pickle=False) as store:
            z={k:(a[None] if (a:=store[k]).ndim>=2 else a) for k in store}
        features,valid,gold=extract(z,0,z['reference_s'],offset,True)
        n_ready[clip]=int(valid.sum())
        record={}
        for name,(x,prior) in features.items():
            estimate=np.zeros_like(gold)
            estimate[valid]=predict(models[name],x,prior)
            err=errors(estimate,gold)
            err['native_projection_rmse_px_at_1m']=2*err.pop('proj_rmse_px_1.0m')
            record[name]={k:err[k] for k in ('native_projection_rmse_px_at_1m','z_rmse_mm','roll_rmse_deg','pitch_rmse_deg')}
        data[clip]=record
    avg={m:{k:float(np.mean([v[m][k] for v in data.values()])) for k in next(iter(data.values()))[m]} for m in METHODS}
    return {'mean':avg,'per_clip':data,'valid_frames':n_ready}


if __name__=='__main__':
    results={label:score(offset) for label,offset in (('pre_open',-.010),('post_close',.010))}
    results['checks']={'validation_seed_count':10,'frames_per_seed':150,'prefix_decisions':40,'target_movement_time_ms':20}
    (HERE/'gs-validation-preload.json').write_text(json.dumps(results,indent=2)+'\n')
    for k in ('pre_open','post_close'):
        print(k,{m:round(row['native_projection_rmse_px_at_1m'],4) for m,row in results[k]['mean'].items()})
