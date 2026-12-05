from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np

tmp = Path(sys.argv[1])
sys.path.insert(0,str(tmp))
from execution_observer import ExecutionObserver, revise_forecast

operator = ExecutionObserver()
for row in (tmp/'execution_observer/manifest.sha256').read_text().splitlines():
    digest,name = row.split('  ')
    assert hashlib.sha256((tmp/'execution_observer'/name).read_bytes()).hexdigest()==digest
offsets = [-20,0,5,10,20,40,60]
max_p = 0.
max_pose = 0.
endpoints = 0
future_tests = 0
times = []
for desc in json.loads((tmp/'jobs.json').read_text()):
    index = desc['i']
    packet = desc['packet']
    old = desc['old']
    with np.load(tmp/f'{index}.npz') as ar:
        streams = {k:{col:ar[k+'_'+col] for col in ('measured_s','received_s','values')} for k in ('imu','joints','feet','motor_echo')}
        cfg = [('sensors',False),('targets',True)]
        for j,off in enumerate(offsets):
            now = packet['apply_s']+off/1000
            for name,echo in cfg:
                start = time.perf_counter_ns()
                p = operator.probability(streams,old,packet,now,include_motor_echo=echo)
                pred = revise_forecast(ar['anchor'],ar['applied'],p)
                times.append((time.perf_counter_ns()-start)*1e-6)
                max_p = max(max_p,abs(p-ar['p_'+name][j]))
                max_pose = max(max_pose,float(np.max(abs(pred-ar['pose_'+name][j]))))
                endpoints += 1
            if j==4:
                adulterated = {}
                for k,v in streams.items():
                    val = v['values'].astype('f8')
                    # Replace every causally unavailable measurement, including delayed captures.
                    late = np.rint(v['received_s']*1e9)>round(now*1e9)
                    val[late] = np.nan
                    order = np.arange(len(val))[::-1]
                    adulterated[k] = {'values':val[order],'measured_s':v['measured_s'][order],'received_s':v['received_s'][order]}
                q = operator.probability(adulterated,old,packet,now,include_motor_echo=True)
                assert q==p
                future_tests += 1
        assert np.isfinite(ar['p_sensors']).all()
try:
    operator.probability(streams,old,packet,packet['apply_s']+.007)
    raise AssertionError
except ValueError:
    pass
invalid = dict(packet,received_s=packet['apply_s'])
try:
    operator.probability(streams,old,invalid,packet['apply_s']+.02)
    raise AssertionError
except ValueError:
    pass
assert max_p<1e-8 and max_pose<1e-7,(max_p,max_pose)
(tmp/'checks.json').write_text(json.dumps(dict(branches=future_tests,posterior_and_pose=endpoints,
    max_probability_abs_difference=max_p,max_pose_component_abs_difference=max_pose,future_and_order_checks=future_tests,
    inprocess_numpy_ms_p50_p95_p99=np.percentile(times,[50,95,99]).tolist()),indent=1)+'\n')
