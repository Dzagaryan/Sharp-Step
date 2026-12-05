"""Profile the same frozen 12-tile path inside the native decoder."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback
from unittest.mock import patch
import numpy as np
import native
from threadpoolctl import threadpool_info

def setup():
    from decoder import Fast
    class Instrumented(Fast):
        def __init__(self,source):
            self.core,self.net,self.reg,self.selector=source.core,source.net,source.reg,source.selector
            self.trace=[]
        def apply(self,raw,previous,pose,budget):
            from decoder import filter_rgb,mean_rgb_change,ex,CENTERS,features,core_predict,add_patches
            stamps=[]
            def stamp(name):stamps.append((name,time.perf_counter_ns()))
            before=resource.getrusage(resource.RUSAGE_SELF)
            stamp('start');base=filter_rgb(raw,1000,20);stamp('photon')
            change=mean_rgb_change(raw,previous);stamp('gate')
            assert change>4
            tr=ex.paths(pose,CENTERS);stamp('projection')
            val=features(raw,previous,base,tr);stamp('selector_features')
            gain=self.selector.predict(val);stamp('selector_predict')
            ids=np.flatnonzero(gain>0);ids=ids[np.argsort(-gain[ids],kind='stable')[:budget]];stamp('rank')
            if len(ids):
                p=core_predict(self.net,self.reg,raw,base,tr,ids,halo=True,timers=stamps)
                out=add_patches(base,ids,p)
            else:out=base
            stamp('stitch')
            after=resource.getrusage(resource.RUSAGE_SELF)
            self.trace.append(dict(tiles=len(ids),wall_ms=(stamps[-1][1]-stamps[0][1])/1e6,
               proc_cpu_ms=(after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime)*1000,
               voluntary=after.ru_nvcsw-before.ru_nvcsw,involuntary=after.ru_nivcsw-before.ru_nivcsw,
               stages={k:(s2-s1)/1e6 for (_,s1),(k,s2) in zip(stamps,stamps[1:])}))
            return out,len(ids)
    return Instrumented
def instrument():
    class Diagnostics(native.factory('Accelerated')):
        def __init__(self,*args,**kw):
            super().__init__(*args,**kw);self.fast=setup()(self.fast)
        def finish(self):
            super().finish()
            with open('/proc/self/status') as f:info=[s for s in f if s.startswith(('Threads:','Cpus_allowed_list:','VmHWM:'))]
            obj=dict(pools=threadpool_info(),cpu=info,load=os.getloadavg(),env={k:os.getenv(k) for k in ('OMP_NUM_THREADS','OMP_WAIT_POLICY','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','KMP_BLOCKTIME')},
                     traces=self.fast.trace)
            (self.output/'stages.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    return Diagnostics
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',default='Accelerated')
    p.add_argument('--output',required=True,type=Path);p.add_argument('--design',type=Path,default=native.PREV/'design.json')
    p.add_argument('--clip',default='01');p.add_argument('--arm',default='fixed20-photon')
    p.add_argument('--assets',type=Path,default=native.ROOT/'assets/go2-rough')
    args=p.parse_args()
    try:
        with patch.object(native.live.photon_servo,'PhotonServo',instrument()):
            launcher=native.live.native_servo.run(args)
    except BaseException:
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();os._exit(0)
