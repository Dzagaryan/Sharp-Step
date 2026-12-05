"""Host stopwatch on the unchanged actuator selector when simulated camera pixels have already arrived."""
from pathlib import Path
import json
import os
import time
import numpy as np
from runtime import OpticalInput
from controller import H, read
D = H/'confirmation'

class Delivered(OpticalInput):
    def augment(self,t,source,start,last):
        for j in range(start,last+1):
            assert (j+.5)/30+.012 <= t+1.e-9 and j in self.frames

def case(s):
    p=D/'runs'/s['clip_id']/'zero'
    d=read(p/'decision.json')
    with np.load(p/'optical-prefix.npz') as archive:
        frames={int(k[5:]):archive[k] for k in archive.files}
    with np.load(p/'physics/trajectory.npz') as z:
        prefix = z['time_s']<=d['t']+1.e-9
        t,imu=z['time_s'][prefix],z['imu'][0,prefix]
        j=z['joints'][0,prefix];f=z['contacts_n'][0,prefix]
        tele=list(zip(t,imu[:,:3],imu[:,3:],j[:,:12],j[:,12:],f))
    assert np.isclose(t[-1],d['t'])
    actual=next(v for v in read(p/'wire.json')['events'] if v['kind']=='observer')
    wrong=next(v for v in read(p/'fault-wire.json')['wrong'] if v['kind']=='observer')
    worker=Delivered(s);worker.frames=frames
    return worker,d,tele,actual,wrong

def one(case):
    w,d,tele,correct,wrong=case
    start=time.perf_counter_ns()
    w.readout=None
    w.commit(d['readout']['lock_s'],[(d['readout']['lock_s'],)])
    locked=time.perf_counter_ns()
    votes,meta=w.act(d['t'],d['base'],None,tele,correct,wrong,None)
    finish=time.perf_counter_ns()
    assert votes==d['votes'] and meta['tracking']==d['tracking']
    assert w.readout['target_xy']==d['readout']['target_xy']
    return [(locked-start)/1e6,(finish-locked)/1e6]

def main():
    os.sched_setaffinity(0,{2})
    design=read(D/'design.json')
    families=set(design['families'][::5]);cases=[case(s) for s in design['clips'] if s['family'] in families]
    for c in cases[:2]:one(c)
    values=[one(c) for step in range(4) for c in (cases if step%2==0 else reversed(cases))]
    table=dict(cases=len(cases),passes=4,warmup=2,CPU=2,threads=1,roi_and_motor_selection_ms_quantiles_50_95_99=np.percentile(values,[50,95,99],axis=0).tolist(),
               max_ms=np.max(values,axis=0).tolist(),n=len(values),methods_voted_per_tick=9,includes='measured GS8 input to ROI/track/all nine native decisions and data checksums against unmodified acquisition callback; excludes rendering, receipt, actor or deployment, motor transport')
    (D/'delivered-time.json').write_text(json.dumps(table,indent=1)+'\n')

if __name__=='__main__':main()
