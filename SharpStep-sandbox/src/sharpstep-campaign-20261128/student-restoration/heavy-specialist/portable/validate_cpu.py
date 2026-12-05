"""Verify every method on old VAL, then measure the allocated CPU before fresh-cohort inference."""
import os
import time
import numpy as np
from scorer import DIR,Scorer,METHODS,CUTOFF,causal_fields,read,stable,sha,strength

HEAVY=DIR.parent;STUDY=HEAVY.parent;CAMP=STUDY.parent;RUNS=CAMP.parent
def main():
    net=Scorer(threads=3)
    old=read(HEAVY/'validation-evaluation.json')
    prior={(r['route'],r['frame']):r['mse'] for r in old['rows']}
    lookup={'candidate':'correct','continued':'continued','shuffled':'shuffled','inverse':'inverse',
            'deepgyro':'teacher','rgb_inverse':'old_rgb','first_blind':'first_blind'}
    records=[];checked=0
    for i in range(41,51):
        key=f'{i:02}'
        with np.load(CAMP/'area-development/frames'/f'{key}.npz') as f:
            ids=f['frame_id'];noisy=f['noisy'];refs=f['sharp']
        with np.load(RUNS/'go2-gs-corpus-v1/motion'/f'{key}.npz') as f:
            times=f['time_s'];motion=f['imu'];centers=f['reference_s'].reshape(-1)[ids]
        equal=read(STUDY/'loss-study/val'/f'{key}.json')
        base=read(STUDY/'val-frames'/f'{key}.json')
        with np.load(STUDY/'cache'/f'{key}.npz') as c:
            guides=c['gyro'];teacher=c['teacher']
        new,_=causal_fields(times,motion,centers)
        np.testing.assert_array_equal(new,guides)
        # All methods on one fixed optical exposure per route, then all 100 primary images during timing.
        j=3
        outputs=net.predict(noisy[j],new[j],METHODS)
        vals=prior[(key,int(ids[j]))]
        wanted={m:vals[n] for m,n in lookup.items()}
        wanted.update(photon=base[j]['methods']['photon']['mse'],equal=equal[j]['metrics']['equal-71103-gyro']['mse'],
                      rgb=equal[j]['metrics']['equal-71103-rgb']['mse'])
        for m,v in outputs.items():
            delta=np.square(v.astype('i4')-refs[j]).mean(dtype='f8')
            np.testing.assert_allclose(delta,wanted[m],rtol=0,atol=1e-12)
            checked+=1
        for j,fr in enumerate(ids):
            cutoff=np.searchsorted(times.reshape(-1),centers[j]+.010+1e-10,side='right')
            actual=motion[:cutoff] if motion.ndim==2 else motion[:,:cutoff]
            records.append((key,int(fr),noisy[j],refs[j],times.reshape(-1)[:cutoff],actual,centers[j],teacher[j]))
    def apply(m,ref):
        k,fr,img,sharp,ts,imu,center,teacher=ref
        g,_=causal_fields(ts,imu,[center])
        out=net.predict(img,g[0],(m,))[m]
        return out,g[0]
    for ix in (0,17,24,29,34,61,75,89):
        for m in ('candidate','deepgyro'):apply(m,records[ix])
    rng=np.random.default_rng(215703);logs=[]
    for ix in rng.permutation(len(records)):
        r=records[ix];k,fr,img,target,ts,imu,center,teacher=r
        for m in rng.permutation(['candidate','deepgyro']):
            t0=time.perf_counter_ns();out,guide=apply(m,r);ms=(time.perf_counter_ns()-t0)/1e6
            if m=='deepgyro':np.testing.assert_array_equal(out,teacher)
            else:
                v=np.square(out.astype('i4')-target).mean(dtype='f8')
                np.testing.assert_allclose(v,prior[(k,fr)]['correct'],atol=1e-12,rtol=0)
            logs.append(dict(method=str(m),route=k,frame=fr,ms=ms,strong=strength(guide)>=CUTOFF))
    s={}
    for name in ('candidate','deepgyro'):
        s[name]={}
        for group,entries in [('all',logs),('strong',[r for r in logs if r['strong']]),('lower',[r for r in logs if not r['strong']])]:
            a=np.array([r['ms'] for r in entries if r['method']==name])
            s[name][group]=dict(n=len(a),p50=float(np.median(a)),p95=float(np.quantile(a,.95)),within_20ms=int((a<=20).sum()))
    c,t=s['candidate']['all'],s['deepgyro']['all']
    audit=dict(old_val_count=len(records),old_val_reference_guides_equal=100,all_ten_controls_fixed_frame52=checked,
               teacher_uint8_full_exact=100,candidate_full_mse_exact=100,
               checksum=sha(DIR/'FROZEN.json'))
    stable(DIR/'validation.json',audit)
    cpu=dict(candidate_p50_ms=c['p50'],candidate_p95_ms=c['p95'],deepgyro_p50_ms=t['p50'],deepgyro_p95_ms=t['p95'],
             median_speed_ratio=t['p50']/c['p50'],summary=s,threads=3,affinity=sorted(os.sched_getaffinity(0)),
             host_clock='perf_counter_ns from received native gyro, before field creation, to full 384 x 216 uint8 pixels',
             warmups=8,n_per_method=len(records),seed=215703,host_cpu='Intel Core i9-14900KF; physical SMT pairs 11/13/15 free from campaign',
             frozen_sha256=sha(DIR/'FROZEN.json'),records=logs)
    stable(CAMP/'specialist-confirm/cpu.json',cpu)
    print(audit,s,flush=True)
if __name__=='__main__':main()
