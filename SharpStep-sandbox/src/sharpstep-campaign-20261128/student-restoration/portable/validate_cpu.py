"""Check the frozen port against known complete VAL images, then time actual packet-to-RGB calls."""
import argparse
from pathlib import Path
import os
import time
import numpy as np
from scorer import DIR,Scorer,causal_fields,metrics,read,stable,sha,namesha
def run(dst):
    base=DIR.parent;camp=base.parent;runs=camp.parent
    net=Scorer(threads=3);samples=[];equal=read(base/'loss-study/selection.json')
    winner=equal['winner']['name'];rgb='equal-71103-rgb' if winner.startswith('equal') else 'balanced-71103-rgb'
    checks=[]
    for j in range(41,51):
        c=f'{j:02}'
        with np.load(camp/'area-development/frames'/f'{c}.npz') as f:
            i=int(f['frame_id'][3]);x=f['noisy'][3];ref=f['sharp'][3]
        with np.load(runs/'go2-gs-corpus-v1/motion'/f'{c}.npz') as f:
            ts=f['time_s'];imu=f['imu'];t=f['reference_s'][i]
        g,num=causal_fields(ts,imu,[t])
        with np.load(base/'cache'/f'{c}.npz') as q:
            np.testing.assert_array_equal(q['gyro'][3],g[0]);tp=q['teacher'][3]
        outputs=net.predict(x,g[0])
        np.testing.assert_array_equal(tp,outputs['deepgyro'])
        saved=read(base/'loss-study/val'/f'{c}.json')[3]['metrics']
        mapname=dict(deepgyro='teacher',first_blind='first_blind',photon='photon',rgb=rgb,candidate=winner)
        for name,im in outputs.items():
            mse=float(np.square(im.astype('f8')-ref).mean())
            assert abs(mse-saved[mapname[name]]['mse'])<1e-10,(c,name,mse,saved[mapname[name]]['mse'])
        samples.append((ts,imu,t,x))
        checks.append(dict(clip=c,i=i,count=int(num[0]),rgb={n:namesha(out) for n,out in outputs.items()}))
    for ts,imu,t,x in samples[:4]:
        for method in ('candidate','deepgyro'):
            g,_=causal_fields(ts,imu,[t]);net.predict(x,g[0],(method,))
    rng=np.random.default_rng(858191);sp={m:[] for m in ('candidate','deepgyro')};raw=[]
    for repeat in range(3):
        for j in rng.permutation(len(samples)):
            ts,imu,t,x=samples[j]
            for m in rng.permutation(['candidate','deepgyro']):
                start=time.perf_counter_ns();g,n=causal_fields(ts,imu,[t]);out=net.predict(x,g[0],(m,))[m]
                ms=(time.perf_counter_ns()-start)/1e6
                assert out.shape==(216,384,3) and out.dtype==np.uint8
                sp[m].append(ms);raw.append(dict(repeat=repeat,validation_clip=int(j+41),method=m,ms=ms))
    stats={f'{m}_p{q}_ms':float(np.percentile(v,q)) for m,v in sp.items() for q in [50,95]}
    stats.update(count_per_method=30,metric='host perf_counter_ns, delivered native gyro samples through full 384x216 eight-bit RGB, includes camera-axis conversion, field construction, tensor copies, inference, output conversion and Photon for student; excludes acquisition, disk IO and actuator.',
         threads=3,affinity=sorted(os.sched_getaffinity(0)),seed=858191,old_validation_routes=list(range(41,51)),
         warmup_full_calls_per_method=4,frozen_sha256=sha(DIR/'FROZEN.json'),cpu='Intel Core i9-14900KF; 3 separately pinned P cores',raw=raw)
    stable(DIR/'port-validation.json',checks);stable(dst,stats)
    print({k:v for k,v in stats.items() if k.endswith('_ms')},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);a=p.parse_args();run(a.output)
