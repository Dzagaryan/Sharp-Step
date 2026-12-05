import json
import numpy as np
from measure import HERE,read,dump,q,mean
for p in (HERE/'runs').glob('*/*/vision/resource.json'):
    d=p.parent
    if not (d/'arbitration.json').exists():continue
    arb,integ,ct=[read(d/x) for x in ['arbitration.json','integration.json','controller.json']]
    acts={r['frame_id']:r for r in integ['actuations']}; host=[];inbudget=0;endby=0;full=0;model=[];ready=[]
    for a,r in zip(arb['frames'],ct['rows']):
        i=a['i']
        if i not in acts:continue
        ms=(acts[i]['host_application_ns']-a['foreground_start_ns'])/1e6
        host.append(ms)
        if 'worker_done_ns' not in a:continue
        full+=1
        model.append((r['used_s']-r['service_start_s'])*1000)
        ready.append((a['worker_modeled_end_s']-r['service_start_s'])*1000+a['copy_ns']/1e6)
        inbudget+=a['worker_modeled_end_s']+a['copy_ns']/1e9<=r['used_s']+1e-9
        endby+=a['worker_done_ns']<=acts[i]['host_application_ns']
    dump(d.parent/'timing-diagnostic.json',dict(n=full,raw_foreground_to_actual_12D_p50_ms=q(host,.5),raw_foreground_to_actual_12D_p95_ms=q(host),worker_done_before_actual_12D=int(endby),
        logical_budget_p50_ms=q(model,.5),logical_budget_p95_ms=q(model),end_if_receipt_disregarded=int(inbudget),logical_actual_compute_p50_ms=q(ready,.5)))
