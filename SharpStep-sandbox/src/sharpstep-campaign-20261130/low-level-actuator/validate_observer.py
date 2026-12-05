import json
import os
import sys
import time
import numpy as np
from data import HERE,PIXELS,load,ix
from observer import Observer

phase=sys.argv[1]
assert phase == "confirm", "Development predictions use leave-one-family-out refits"
observer=Observer();ms=[];calls=0;worst=0.
spec=json.loads((HERE/phase/'design.json').read_text())
with np.load(HERE/phase/'projected-points.npz') as f:
    ref={k:f[k] for k in f}
for row in spec['clips'][::2]:
    key=row['family']
    m,s=load(phase,key+'-policy')
    i=ix(s['time_s'],row['fork']);j=ix(m['time_s'],row['fork'])
    args=(m['actor_input'][j],m['previous'][j],s['imu'][0,i-8:i+1],s['joints'][0,i-4],s['contacts_n'][0,i-3:i+1],
          s['foot_position_b_m'][0,i],m['scale'],m['offset'],m['order'])
    for actual,field in [(None,'xy_common'),(m['selected'][j],'xy_nominal'),(m['previous'][j],'xy_received')]:
        for rep in range(10):
            t=time.perf_counter_ns()
            prediction=observer.forecast(*args,actual)
            points={h:observer.projected(p,PIXELS) for h,p in prediction.items()}
            ms.append((time.perf_counter_ns()-t)*1e-6);calls+=1
        for h,v in points.items():
            dest=ref[field][(ref['id']==key)&(ref['h']==h)][0]
            maxdiff=float(np.max(abs(v-dest)));worst=max(worst,maxdiff)
            np.testing.assert_allclose(v,dest,atol=1e-5,rtol=0)
r=dict(clips=len(spec['clips'])//2,horizons_ms=[20,50],timed_calls=calls,max_coordinate_discrepancy=worst,
       cpu_ms_p50_p95_p99=np.percentile(ms,[50,95,99]).tolist(),cpu_affinity=sorted(os.sched_getaffinity(0)),
       scope='Single host process, from in-memory prefix arrays through released actor, two forecasts and 90 projected points. No messaging, capture or physical delay.')
(HERE/phase/'observer-verification.json').write_text(json.dumps(r,indent=2)+'\n')
print(r)
