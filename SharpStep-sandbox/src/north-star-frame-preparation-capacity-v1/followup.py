"""Timing sensitivity after the stage ceilings had been opened."""
import json
from pathlib import Path
import numpy as np
from analyze import HERE, NATIVE, first_poll_for_frames, p95, read, MODES

budgets = [0, .1, .25, .5, .75, 1, 1.25, 1.5, 2, 3, 4, 5]
d = read(NATIVE/'design.json')
out={}
for mode in MODES:
    paths=[]
    for c in d['clips']:
        if c['repeat']:
            continue
        folder=NATIVE/'cases'/(c['clip_id']+'-ready-'+mode)
        ev=read(folder/'events.json')
        with np.load(folder/'wall-clock.npz') as npz:
            epoch=float(npz['epoch'])
        baseline={a['selected']:a['tick'] for a in ev['acts'] if a['selected'] is not None}
        paths.append((c['clip_id'],ev,epoch,baseline))
    out[mode]=[]
    for cost in budgets:
        durations=[]
        count=0
        for name,ev,epoch,baseline in paths:
            arrival=[f['noise']['adc_ready_s']+cost*.001 for f in ev['frames']]
            ticks=first_poll_for_frames(arrival,ev['acts'])
            for i in range(60):
                k=ticks.get(i)
                durations.append(None if k is None else 1000*(ev['acts'][k]['applied_host']-
                                                             (epoch+(i+.5)/30)))
                count+=int(k is not None and k<baseline[i])
        out[mode].append(dict(budget_ms=cost,earlier=count,p95_age_ms=p95(durations)))
(HERE/'work-budget.json').write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')

def ages(case, cost):
    name, ev, epoch, original = case
    poll_times=np.array([a['poll_host'] for a in ev['acts']])
    applied=np.array([a['applied_host'] for a in ev['acts']])
    arrival=np.array([f['noise']['adc_ready_s'] for f in ev['frames']]) + cost/1000
    ticks=np.searchsorted(poll_times, arrival, side='left')
    # In the assessed range of constant work, each ID gets its own slot.
    if not np.all(np.diff(ticks[:61])>0):
        received=first_poll_for_frames(arrival,ev['acts'])
        ticks=[received.get(i) for i in range(60)]
    return [np.inf if tick is None or tick>=len(applied) else (applied[tick]-(epoch+(i+.5)/30))*1000
            for i,tick in enumerate(ticks[:60])]


def limit(paths):
    native_ages=[(ev['acts'][original[i]]['applied_host']-(epoch+(i+.5)/30))*1000
                 for _,ev,epoch,original in paths for i in range(60)]
    target=p95(native_ages)-5
    def result(cost):
        return p95([x for path in paths for x in ages(path,cost)])
    low,high=0.,5.
    if result(low)>target:
        return {'target_ms':target,'max_constant_work_ms':None,'p95_at_zero':result(low)}
    assert result(high)>target
    for _ in range(32):
        mid=(low+high)/2
        if result(mid)<=target:
            low=mid
        else:
            high=mid
    return {'target_ms':target,'max_constant_work_ms':low,'p95_just_below':result(max(0,low-.0001)),
            'p95_just_above':result(high+.0001)}


thresholds = {}
for mode in MODES:
    paths=[]
    for c in d['clips']:
        if c['repeat']:continue
        folder=NATIVE/'cases'/(c['clip_id']+'-ready-'+mode)
        ev=read(folder/'events.json')
        with np.load(folder/'wall-clock.npz') as z:epoch=float(z['epoch'])
        paths.append((c['clip_id'],ev,epoch,{a['selected']:a['tick'] for a in ev['acts'] if a['selected'] is not None}))
    thresholds[mode]={'pooled':limit(paths),'routes':{path[0]:limit([path]) for path in paths}}
(HERE/'required-budget.json').write_text(json.dumps(thresholds,indent=2,allow_nan=False)+'\n')
