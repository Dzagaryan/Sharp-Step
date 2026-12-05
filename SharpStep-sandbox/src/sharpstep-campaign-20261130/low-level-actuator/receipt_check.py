import json
import sys
import numpy as np
from data import HERE,load,ix
phase=sys.argv[1]
spec=json.loads((HERE/phase/'design.json').read_text())
deltas=[];ticks=0;writes=0
for row in spec['clips']:
    m,_=load(phase,row['clip_id'])
    j=ix(m['time_s'],row['fork'])
    actual=m['selected'][j]
    accepted=row['branch']=='policy'
    replay=m['proposal'][j] if accepted else m['previous'][j]
    np.testing.assert_array_equal(replay,actual)
    np.testing.assert_array_equal(np.tile(replay,(4,1)),m['apply_word'][4*j:4*j+4])
    ticks+=1;writes+=4
    if accepted:deltas.append(m['proposal'][j]-m['previous'][j])
d=np.asarray(deltas)
out=dict(assigned_arms=ticks,write_checks=writes,one_bit_and_shared_policy_reconstruct_all_targets=True,
         changed_nominal_families=int(np.count_nonzero(np.any(d!=0,axis=1))),
         q_step_rms_family_median_rad=float(np.median(np.sqrt(np.mean(d*d,axis=1)))),
         q_step_peak_joint_p95_rad=float(np.percentile(abs(d).max(axis=1),95)))
(HERE/phase/'receipt-check.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
