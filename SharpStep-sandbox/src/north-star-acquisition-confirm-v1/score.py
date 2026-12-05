"""Independent raw/float/actor replay for all 96 streams and all 144 real delay interventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
DEV=ROOT.parent/"north-star-acquisition-live-dev-v1"
sys.path.insert(0,str(DEV))
import score as frozen

D=json.loads((ROOT/"design.json").read_text())
SPECS={s['clip_id']:s for s in D['clips']}
phase=frozen.phase
for module in (frozen,frozen.previous,frozen.early,phase,phase.core):
    module.ROOT=ROOT
    module.D=D
    module.SPECS=SPECS
phase.ARM=D['arms']
read=phase.read


def geometry(folder):
    with np.load(folder/"physics/trajectory.npz") as data:
        try:
            result=phase.audit.geometry(folder,data['time_s'],data['camera_position_m'][0],data['camera_orientation_wxyz'][0])
            return dict(valid=True,**result)
        except AssertionError as error:
            return dict(valid=False,reason=str(error))


def score_one(args):
    row,mode,out,cpu=args
    os.sched_setaffinity(0,{cpu})
    tag="-".join(map(str,row))
    case=ROOT/mode/tag
    if mode=="cases":
        res=frozen.score(row)
    else:
        res=phase.core.clock_cell(row)
        res['state_hashes']=phase.full_physics(case)
    res['geometry']=geometry(case)
    phase.save(out/("scores-live" if mode=="cases" else "scores-clock")/(tag+'.json'),res)


def summarize(out):
    clocks={tuple(row):read(out/'scores-clock'/('-'.join(map(str,row))+'.json')) for row in D['calibration']}
    rows={tuple(row):read(out/'scores-live'/('-'.join(row)+'.json')) for row in D['order']}
    assert len(rows)==96 and len(clocks)==144
    for s in rows.values():
        s['budget']=phase.paired_budget(s,clocks)
    groups={}
    for arm in D['arms']:
        sub=[s for key,s in rows.items() if key[2]==arm]
        groups[arm]=phase.aggregate_arm(sub)
        for kind in ('stop','go','all'):
            rr=[s for s in sub if kind=='all' or s['kind']==kind]
            out_group=groups[arm][kind]
            out_group['stages']={k:frozen.aggregate_stage(rr,k) for k in rr[0]['stages_ms']}
            out_group['within6']={k:sum(v<=6 for s in rr for v in s['stages_ms'][k]) for k in ('final_to_publish','close_to_publish')}
            out_group['motor']={k:frozen.previous.quant([x for s in rr for x in s['measurements'][k]]) for k in ('common','center','observed','native')}
    routes={}
    for name,branch in D['assignments']:
        subset=[row for row in rows if row[0]==name]
        even={}
        for x,y in itertools.combinations(subset,2):
            dirs=[ROOT/'cases'/'-'.join(key) for key in (x,y)]
            prefix=frozen.previous.paired_prefix(*dirs,require_same_inputs=x[2].rstrip('x')==y[2].rstrip('x'))
            even['/'.join(x[2:])+' vs '+'/'.join(y[2:])]=prefix
        views={}
        for row in subset:
            s=rows[row]
            record={key:s[key] for key in ('quality','brake','budget','fallback','false_ids','geometry','assigned','acks','fps')}
            record['motor']={k:frozen.previous.quant(ages) for k,ages in s['measurements'].items()}
            record['stages']={k:frozen.previous.quant(ages) for k,ages in s['stages_ms'].items()}
            views['/'.join(row[2:])]=record
        comparisons={}
        for first,kind in itertools.product(('Sm6','Pm6'),('stop','go')):
            a,b=rows[(name,branch,first,kind)],rows[(name,branch,first+'x',kind)]
            comparisons[first+'/'+kind]=frozen.early.matched_slots(b,a)
        for kind in ('stop','go'):
            a,b=rows[(name,branch,'Sm6x',kind)],rows[(name,branch,'Pm6x',kind)]
            comparisons['Pm6x_vs_Sm6x/'+kind]=frozen.early.matched_slots(b,a)
        routes[name] = dict(state=SPECS[name],branch=branch,arms=views,matched_prefix=even,slots=comparisons)
    counts=dict(live=len(rows),clock=len(clocks),
        frames=sum(s['assigned'] for s in rows.values()), delivered=sum(s['acks'] for s in rows.values()),
        live_actor_writes=sum(s['actor_writes'] for s in rows.values()), exact_physics_twins=sum(s['budget']['exact_twin'] for s in rows.values()),
        geometry_valid_live=sum(s['geometry']['valid'] for s in rows.values()), geometry_valid_clock=sum(s['geometry']['valid'] for s in clocks.values()),
        exact_linear=sum(s['acquisition']['exact_linear'] for s in rows.values()),exact_raw=sum(s['acquisition']['exact_raw'] for s in rows.values()),
        exact_enhanced=sum(s['assigned'] for s in rows.values()), optical_samples=sum(s['acquisition']['optical_samples'] for s in rows.values()),
        noise_fallback_tiles=sum(s['acquisition']['fallback_tiles'] for s in rows.values()), programming_fallback_frames=sum(len(s['fallback']) for s in rows.values()),
        strip_groups=sum(s['acquisition']['radiance_groups'] for s in rows.values()), physically_checked_prefix_pairs=sum(len(r['matched_prefix']) for r in routes.values()))
    phase.save(out/'results.json',dict(counts=counts,groups=groups,routes=routes))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('cases','clock','summary'))
    p.add_argument('--out',type=Path,default=ROOT);p.add_argument('--cpus',default='25,27,29,31')
    args=p.parse_args();out=args.out.resolve()
    if args.mode=='summary':
        summarize(out)
    else:
        folder=out/('scores-live' if args.mode=='cases' else 'scores-clock')
        folder.mkdir(exist_ok=True,parents=True)
        cpus=[int(c) for c in args.cpus.split(',')]
        items=D['order' if args.mode=='cases' else 'calibration']
        with ProcessPoolExecutor(max_workers=len(cpus)) as pool:
            jobs=[pool.submit(score_one,(row,args.mode,out,cpus[i%len(cpus)])) for i,row in enumerate(items)]
            for job in jobs: job.result()
