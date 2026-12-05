"""Recheck denominators, raw clocks and stated speed criterion independently."""
import json
from pathlib import Path
import statistics
import math

H=Path(__file__).resolve().parent
def load(name):
    return json.loads((H/name).read_text())
def p95(xs):
    ordered=sorted(xs)
    k=.95*(len(ordered)-1)
    return (ordered[math.floor(k)]+(ordered[math.ceil(k)]-ordered[math.floor(k)])*(k-math.floor(k)))/1e6
report=load('results.json')
counts={}
for n in (1,2,4):
    raw=load(f'timing-{n}.json')
    modes=raw['modes']
    assert len(raw['rows'])==3*27*2*len(modes)
    ref_hash={}
    for row in raw['rows']:
        assert len(row['frames'])==11 and all(f[1]>=f[0]>=0 for f in row['frames'])
        k=row['clip'],row['arm'],row['n']
        assert ref_hash.setdefault(k,row['hash'])==row['hash']
    counts[n]=dict(fingerprint_streams=len(ref_hash),timed_frame_calls=sum(len(row['frames']) for row in raw['rows']))
    for group in ['many','one']:
        sel=[row for row in raw['rows'] if (row['n']>1)==(group=='many')]
        metric={m:p95([f[0] for row in sel if row['mode']==m for f in row['frames']]) for m in modes}
        ref=min((m for m in modes if m!='batched'),key=metric.__getitem__)
        primary=report['frame_duration_comparison'][str(n)][group]
        assert ref==primary['faster_reference']
        assert abs(metric[ref]-primary['reference_p95_ms'])<1e-11
        assert abs(metric['batched']-primary['candidate_p95_ms'])<1e-11
        if group=='many':
            assert metric['batched']<.90*metric[ref]
            assert all(p95([f[0] for row in sel if row['mode']==ref and row['pass_id']==p for f in row['frames']])>p95([f[0] for row in sel if row['mode']=='batched' and row['pass_id']==p for f in row['frames']]) for p in [1,2,3])
assert sum(v['timed_frame_calls'] for v in counts.values())==14256
print(json.dumps(counts,sort_keys=True,indent=1))
