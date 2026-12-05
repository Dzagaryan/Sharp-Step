"""Separate numerical-camera speedup from command attribution and from actuator deadlines."""
import json
from pathlib import Path
import numpy as np
from score_photon_wall import ROOT,ARMS,aggregate
from render import write_json


def interval(diff,seed=289674):
    a=np.array(diff);rng=np.random.default_rng(seed);return {'n':len(a),'mean':float(a.mean()),'bootstrap_95':np.percentile(rng.choice(a,(10000,len(a))).mean(axis=1),[2.5,97.5]).tolist()}


def report():
    records={};quality={}
    for mode in ('serial','parallel'):
        folder=ROOT/f'photon-tiles-{mode}';r=aggregate(folder);records[mode]=r
        qa=[json.loads(f.read_text()) for f in folder.glob('*/vision/tile-audit.json')]
        quality[mode]=dict(runs=len(qa),frames_independently_replayed=sum(x['frames'] for x in qa),noisy_bytes_matched=sum(x['all_same_noisy_bytes'] for x in qa),
                           all_done_and_passed=len(qa)==36 and all(x['passes'] for x in qa),max_mae=max((x['max_mae_vs_gs96'] for x in qa),default=None),max_p99=max((x['max_p99_vs_gs96'] for x in qa),default=None))
    avg={}
    for arm in ARMS:
        if any(arm not in records[m]['arms'] for m in records):continue
        serial,parallel=(records[m]['arms'][arm]['by_seed'] for m in ('serial','parallel'))
        ids=sorted(set(serial)&set(parallel));out={}
        getters={'emulated_sensor_p95_ms':lambda row:row['stage']['noise_emulation']['p95_ms'],
                 'center_to_enhanced_p95_ms':lambda row:row['stage']['center_to_enhanced']['p95_ms'],
                 'center_to_applied_p95_ms':lambda row:row['native']['scheduled_center_to_applied_p95_ms']}
        for name,g in getters.items():
            values=[g(serial[i])-g(parallel[i]) for i in ids if g(serial[i]) is not None and g(parallel[i]) is not None]
            out[name]=interval(values) if len(values)==len(ids) and ids else None
        avg[arm]=out
    result={'series':records,'optical_and_noise_qa':quality,'serial_minus_parallel_by_comparator':avg,
            'scope':'Latency differences are per-route paired p95 over every intended frame. Serial/parallel use identical new tile-conditioned RNG for identical optical inputs; closed-loop actions can physically diverge.'}
    write_json(ROOT/'photon-tile-results.json',result)
    for m in records:
        for k,v in records[m]['arms'].items():print(m,k,v['routes'],v['within_nominal_budget'],v['qualifying_routes'],v['p95_scheduled_center_to_apply_ms'])
    print(quality)

if __name__=='__main__':report()
