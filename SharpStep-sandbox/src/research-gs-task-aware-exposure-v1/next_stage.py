"""Freeze the selected causal models and generate independently seeded, balanced new scenarios."""
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from selector import HERE,load_data,frozen,evaluation

def digest(path):return sha256(path.read_bytes()).hexdigest()


def prepare():
    decision=json.loads((HERE/'training-summary.json').read_text())['decision']
    if decision!='feasible_oracle_at_target':
        print('Registered gate closed:',decision)
        return
    base=json.loads((HERE.parent/'go2-gs-corpus-v1/design.json').read_text())
    src=[r for r in base['clips'] if r['split']=='train']
    rows=[]
    categories=[(s,p) for _ in range(2) for s in ('flat','wave','uneven') for p in ('straight','accelerate_brake','turn','lateral','changing_speed')]
    rng=np.random.default_rng(291700)
    for i,j in enumerate(rng.permutation(len(categories))):
        surface,profile=categories[j];seed=291001+i;local=np.random.default_rng(seed)
        clip=f'{i+1:02d}'
        template=next(r for r in src if r['surface']==surface and r['profile']==profile)
        mult=[1,local.uniform(.91,1.09),local.choice([-1,1])*local.uniform(.90,1.10),local.choice([-1,1])*local.uniform(.88,1.12)]
        waypoints=(np.array(template['command_waypoints'])*mult).round(6).tolist()
        rows.append({'clip_id':clip,'seed':seed,'surface':surface,'profile':profile,'split':'fresh_validation',
            'scene_seed':seed+3090000,'trajectory_group_id':f'task-aware-{seed}','command_waypoints':waypoints,
            'initial_pose':{k:float(local.uniform(-r,r)) for k,r in [('x',.30),('y',.30),('yaw',.20)]}})
    design={k:base[k] for k in ['duration_s','warmup_s','sample_hz','control_hz','observer_transport_ms','camera_offset_m','fps','width','height','readout_ms','reference_clock']}
    design.update(format='task-aware-fresh-validation-v1',clips=rows,exposures_ms=[2,8,16])
    dest=HERE/'validation';dest.mkdir(exist_ok=True)
    (dest/'design.json').write_text(json.dumps(design,indent=2)+'\n')
    frozen_paths=['registration.json','training-implementation.sha256','windows.py','selector.py','headroom.py','next_stage.py','../../control_gs/photon_restore.py','../../control_gs/render.py','../../control_gs/scene.cpp','../research-gs-active-exposure-v1/capture-fits.npz','../research-gs-active-exposure-v1/experiment.py','../research-gs-active-exposure-confirm-v1/experiment.py','training-summary.json','frozen-selector.json','validation/design.json']
    (HERE/'fresh-freeze.sha256').write_text(''.join(f'{digest(HERE/name)}  {name}\n' for name in frozen_paths))
    print('30 new physically independent seeds frozen',flush=True)


def score():
    for line in (HERE/'fresh-freeze.sha256').read_text().splitlines():
        sha,rel=line.split();assert digest(HERE/rel)==sha
    models=json.loads((HERE/'frozen-selector.json').read_text())
    report={}
    for light in (1000,100,10000):
        for output in ('photon','raw'):
            k=f'{light}/{output}';b=load_data('validation',light,output)
            actions=frozen(b,models[k]);report[k]=evaluation(b,actions,True)
            print(k,report[k]['verdict'],flush=True)
    result={'scope':'Prospective new 30-trajectory validation; only primary 1000/photon can establish success; nine directional guardrails simultaneous.',
            'decision':report['1000/photon']['verdict'],'conditions':report}
    (HERE/'fresh-validation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','score']);a=p.parse_args()
    (prepare if a.command=='prepare' else score)()
