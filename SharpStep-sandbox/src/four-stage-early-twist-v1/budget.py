"""Allow a sealed prediction to use fewer packets while leaving RGB pixel values unchanged."""
import csv
import importlib.util
import json
from pathlib import Path
from statistics import mean
import numpy as np

HERE=Path(__file__).resolve().parent
RUNS=HERE.parent
spec=importlib.util.spec_from_file_location('motor_budget',RUNS/'four-stage-motor-budget-v1/budget.py')
clock=importlib.util.module_from_spec(spec);spec.loader.exec_module(clock)
records=list(csv.DictReader((HERE/'frames.csv').open()))
grid=[]
for src in clock.SOURCES:
    folder=RUNS/src;d=json.loads((folder/'design.json').read_text())
    for route,arm in d['assignments']:
        if arm.startswith('V'):continue
        case=folder/'cases'/f'{route}-{arm}'
        events=json.loads((case/'events.json').read_text())
        fr=events['frames'];act=events['acts']
        with np.load(case/'wall-clock.npz') as z:
            epoch=float(z['epoch']);tn=z['time_s'];host=(z['host_s']-epoch)*1000.
        def times(records,key):
            return np.array([r[key]-epoch for r in records])*1000
        polls=times(act,'poll_host');applied=times(act,'applied_host')
        ready=times(fr,'ready_host');raw=times(fr,'raw_host')
        closed=np.array([r['last_row_end_s'] for r in fr])*1000
        center=np.array([r['center_s'] for r in fr])*1000
        sample=host[np.searchsorted(tn,[r['closed_native_s']-1e-9 for r in fr])]
        boundary=np.maximum(sample,closed)
        sealed_at=raw.copy()
        for r in records:
            if (r['source'],r['route'],r['arm'])==(src,route,arm):
                i=int(r['id'])
                if r['stable_before_raw']=='1':sealed_at[i]=raw[i]-float(r['lead_ms'])
        for tail in np.arange(0,12.25,.25):
            # Here tail is the complete still-required work after the later prerequisite,
            # not a claimed measurement of simulation rendering or image processing.
            possible=ready.copy()
            possible[clock.IDS]=np.maximum(boundary,sealed_at)[clock.IDS]+tail
            sel=clock.replay(polls,possible)[clock.IDS]
            age=np.full(len(sel),np.inf);valid=sel>=0
            age[valid]=applied[sel[valid]]-center[clock.IDS[valid]]
            v=clock.quantile95(age)
            grid.append(dict(source=src,route=route,arm=arm,tail_ms=tail,selected=int(valid.sum()),
                       timely=int((age<=clock.TARGET+1e-8).sum()),p95_ms=v if np.isfinite(v) else None))
with (HERE/'tail-budget.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=grid[0]);w.writeheader();w.writerows(grid)
summary={}
for src in clock.SOURCES:
    for arm in sorted({r['arm'] for r in grid if r['source']==src}):
        rr=[r for r in grid if r['source']==src and r['arm']==arm]
        allowed={}
        for route in sorted({r['route'] for r in rr}):
            fits=[r['tail_ms'] for r in rr if r['route']==route and r['timely']>=57]
            allowed[route]=max(fits) if fits else None
        sections={}
        for tail in (0,2,4,6,8,10):
            g=[r for r in rr if r['tail_ms']==tail]
            sections[tail]=dict(timely=sum(r['timely'] for r in g),routes_passing=sum(r['timely']>=57 for r in g),
                        mean_p95_ms=mean(r['p95_ms'] for r in g))
        summary[src+'/'+arm]=dict(max_tail_per_route_ms=allowed,slices=sections)
(HERE/'tail-budget.json').write_text(json.dumps(summary,indent=1,allow_nan=False)+'\n')
