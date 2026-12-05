import csv,hashlib,json
from pathlib import Path
import numpy as np
from budget import H,read,save
native=read(H/'native-results.json');develop=read(H/'budget.json');workload=read(H/'comparison-workload.json');shadow=read(H/'shadow.json')
entries={}
for route,r in native['routes'].items():
    key=route+'-B-rows';case=H/'cases'/key
    files={}
    for rel in ['vision/adc14.npy','vision/frames.npz','vision/warp.npy','vision/motor-rgb.npz','actors.npz','physics/trajectory.npz','events.json','wall-clock.npz','row-events.json']:
        path=case/rel
        with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        files[rel]=dict(path=str(path.relative_to(H)),bytes=path.stat().st_size,sha256=sha)
    entries[key]=dict(frames=72,selected_primary=r['coverage'],reconstructed_full_frames=shadow[key]['verified'],files=files)
save('bytes-index.json',entries)
with (H/'frame-budgets.csv').open('w') as f:
    wr=None
    for rid,r in native['routes'].items():
        for x in r['clock']:
            y=r['frames'][str(x['id'])];row=dict(route=rid,phase_ms=r['phase'],id=x['id'],center_s=y['center_s'],deadline_tick=x['deadline_tick'],selected_tick=y['consumed_tick'],applied_ms=y['applied_ms'],threshold_ms=1000/30,timely=int(y['applied_ms'] is not None and y['applied_ms']<=1000/30+1e-6),last_poll_budget_ms=x['budget_ms'],raw_ms=x['raw_ms'],ready_ms=x['ready_ms'],post_ms=x['post_ms'],release_deficit_ms=x['required_release_gain_ms'])
            if wr is None:wr=csv.DictWriter(f,fieldnames=row.keys());wr.writeheader()
            wr.writerow(row)
with (H/'phase-budget-grid.csv').open('w') as f:
    wr=None
    for p,models in develop['scenarios'].items():
        for m,rs in models.items():
            for k,r in rs.items():
                row=dict(phase_ms=int(p),model=m,start=k,simulated_timely=r['timely'],p95_motor_ms=r['motor_p95_ms'],uniform_release_gain_for57_ms=r['gain_for57_ms'],zero_post_only=r['no_post'],ideal_raw_at_legal_tick_with_same_post=r['instant_at_phys_tick_then_same_post'])
                if wr is None:wr=csv.DictWriter(f,fieldnames=row.keys());wr.writeheader()
                wr.writerow(row)
