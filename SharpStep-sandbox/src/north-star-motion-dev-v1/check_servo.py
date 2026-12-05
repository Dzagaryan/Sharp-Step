"""Check all history, endpoint and startup branches against independent batch estimators."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from evaluate import HERE, SPAN, features, predict, streams
from gs_predict import PACKAGE
sys.path.insert(0,str(PACKAGE.parents[1]/'control_gs'))
from servo_motion import ServoMotion


def verify(clip):
    with np.load(PACKAGE/'motion'/f'{clip}.npz',allow_pickle=False) as raw:
        z={k:(v[None] if (v:=raw[k]).ndim>=2 else v) for k in raw}
    centers=z['reference_s'];channels=streams(z,0,'nominal')
    score={};latency=[]
    for label, offset, prefix in [('open',-.01,'preopen'),('close',.01,'nominal')]:
        ready=centers+offset
        valid=ready>=.22-1e-12
        x,prior=features(channels,ready[valid]);expected={}
        for mode in ('gyro','S_joint','C_joint'):
            expected[mode]=np.zeros((len(ready),5,6),dtype=np.float32)
            if mode=='gyro': output=prior
            else:
                with np.load(HERE/f'model-{prefix}-{mode}.npz') as model:
                    output=predict(model,x[mode],prior)
            expected[mode][valid]=output
        servo=ServoMotion();idx=cmd=0;outputs={m:[] for m in expected}
        for frame,(center,cut) in enumerate(zip(centers,ready)):
            while idx<len(z['time_s']) and z['time_s'][idx]<=cut+1e-12:
                t=z['time_s'][idx];imu=z['imu'][0,idx];joint=z['joints'][0,idx]
                servo.telemetry(t,imu[:3],imu[3:],joint[:12],joint[12:],z['contacts_n'][0,idx]);idx+=1
            while cmd<len(z['body_command_issued_s']) and z['body_command_issued_s'][cmd]<=cut+1e-12:
                t=z['body_command_issued_s'][cmd];servo.issued(t,z['body_command_m_s_rad_s'][0,cmd],z['joint_target_issued_rad'][0,cmd]);cmd+=1
            for mode in expected:
                start=time.perf_counter_ns();v=servo.predict(center,cut,mode);delay=(time.perf_counter_ns()-start)/1e6
                if label=='close' and mode=='C_joint' and valid[frame]:latency.append(delay)
                outputs[mode].append(v)
                assert servo.last_valid == valid[frame]
        score[label]={}
        for mode in expected:
            observed=np.stack(outputs[mode]);delta=float(np.abs(observed-expected[mode]).max())
            np.testing.assert_allclose(observed,expected[mode],atol=1e-7,rtol=1e-6)
            score[label][mode]=delta
    return score,latency


if __name__=='__main__':
    errors={};times=[]
    for clip in ('01','03','06','41','46','50'):
        errors[clip],lat=verify(clip);times+=lat
    payload=dict(checked_clips=list(errors),predictions=len(errors)*2*150*3,max_abs_diff_by_clip=errors,
                 maximum_error=max(v for c in errors.values() for r in c.values() for v in r.values()),
                 p95_end_C_joint_ms=float(np.percentile(times,95)),
                 note='A cutoff includes packets already received by the online adapter; batch equality assumes simultaneous packets have arrived before calling predict. If a future callback shares timestamp but has not run yet, online properly excludes it.',
                 adapter_sha256=hashlib.sha256((PACKAGE.parents[1]/'control_gs/servo_motion.py').read_bytes()).hexdigest())
    (HERE/'servo-replay.json').write_text(json.dumps(payload,indent=2)+'\n');print(payload['predictions'],payload['maximum_error'],payload['p95_end_C_joint_ms'])
