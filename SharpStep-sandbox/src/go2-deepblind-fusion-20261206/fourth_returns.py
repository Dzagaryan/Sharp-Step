"""Generate an additional fixed set of independent worlds for rare in-exposure returns and evaluate frozen models."""
from collections import defaultdict
from pathlib import Path
import os
import sys
import time
import traceback
import numpy as np
import torch

from study_data import HERE, PREVIOUS, ARMS, FLAGS, predictor, motion_maps, save_json, write_rows
import acquisition as ac
import rare_returns
import reversal
from candidate_confirmation import subset
from data import read
from evaluate_study import metrics
from fourth_confirm import Systems
from fourth_test_design import ROOT as MAIN
from next_validation_decision import archived_routes
from rare_score import summary
from screen import configure, SEEDS
from selection import digest
from shutter_visibility import rows

DEST=HERE/'fourth-returns'
MASTER=1876206
FAMILIES=96


def design():
    from return_pilot import OFFSETS
    template=read(HERE/'maneuvers/design.json')
    old=defaultdict(list)
    for c in template['clips']:
        if c['split']=='development':
            old[c['family']].append(c)
    enrichment=HERE/'diagnostics/return-phase-coverage.csv'
    eligible=sorted(r['family'] for r in rows(enrichment) if int(r['selected_count'])>0)
    if len(eligible)!=4:
        raise ValueError('Historical selection changed')
    rng=np.random.default_rng(MASTER)
    worlds=rng.choice(np.arange(766000000,766999999),FAMILIES,replace=False)
    members=[]
    all_clips=[]
    collision={int(r[k]) for f in archived_routes() if f.parent!=DEST for r in read(f) for k in ('seed','scene')}
    for i,world in enumerate(worlds):
        family=f'return-{MASTER}-{i:03}'
        world=int(world)
        if {world,world+1000000}&collision:
            raise ValueError('Repeated world or scene')
        group='maneuver_pool' if i%2==0 else 'return_enriched'
        parent=rng.choice(sorted(old) if group=='maneuver_pool' else eligible)
        pose=dict(zip(('x','y','yaw'),map(float,rng.uniform([-.25,-.25,-.25],[.25,.25,.25]))))
        for c in old[parent]:
            key=family+'-'+c['branch']
            cc=dict(c,clip_id=key,seed=world,scene_seed=world+1000000,family=family,split='return',initial_pose=pose)
            all_clips.append(cc)
            members.append(dict(key=key,cid=key,family=family,kind=c['branch'],split='return',source='render',
                                seed=world,scene=world+1000000,development_profile=parent,stratum=group,
                                motion=str(DEST/'physical'/key/'physics/trajectory.npz')))
    doc=dict(template,master_seed=MASTER,clips=all_clips)
    for file,value in [('design.json',doc),('routes.json',members)]:
        path=DEST/file
        if path.exists() and read(path)!=value:
            raise ValueError(('Frozen rare population changed',path))
        save_json(path,value)
    sources=[HERE/'fourth_returns.py',HERE/'return_pilot.py',HERE/'rare_returns.py',enrichment,DEST/'protocol.txt',MAIN/'test-design.json']
    lock=dict(phase_choices=len(OFFSETS),families=FAMILIES,eligible_templates=eligible,
              files={str(f.relative_to(HERE)):digest(f) for f in sources})
    p=DEST/'registration.json'
    if p.exists() and read(p)!=lock:
        raise ValueError('Rare experiment changed')
    save_json(p,lock)
    return all_clips,members


def capture():
    clips,spec=design()
    ac.HERE=DEST
    ac.__file__=str(Path(__file__).resolve())
    rare_returns.ROOT=DEST
    for i in range(0,len(clips),2):
        ac.lane((11,clips[i:i+2]))
        rare_returns.build(spec[i:i+2])
    coverage=[read(p) for p in sorted((DEST/'coverage').glob('*.json'))]
    if len(coverage)!=FAMILIES:
        raise ValueError('Incomplete rare coverage')
    strata={r['family']:r['stratum'] for r in spec}
    frames=[dict(**r,stratum=strata[r['family']]) for group in coverage for r in group['frames']]
    inventory=[]
    for group in ('all','maneuver_pool','return_enriched'):
        selected=[c for c in coverage if group=='all' or strata[c['family']]==group]
        sample=[f for f in frames if group=='all' or f['stratum']==group]
        inventory.append(dict(group=group,families_recorded=len(selected),event_families=len({f['family'] for f in sample}),
                             event_frames=len(sample),event_routes=len({f['route'] for f in sample}),
                             eligible_clock_frames=sum(r['frames_total'] for c in selected for r in c['coverage'])))
    if frames:
        write_rows(DEST/'frames.csv',frames)
    write_rows(DEST/'coverage.csv',inventory)
    save_json(DEST/'complete.json',dict(families=FAMILIES,events=len(frames),roster=digest(DEST/'routes.json')))


def inputs(bundle,norm):
    s,c,g=(bundle[k] for k in ('s','c','gyro'))
    pos=predictor('feature',-1)(s,c,g,FLAGS['off'])
    finite=motion_maps(pos,False)
    rot=pos.copy()
    rot[:,:,:3]=0
    maps=np.stack((finite,motion_maps(rot,False)),1)
    sm,sd,cm,cd=norm
    def tensor(x):
        return torch.as_tensor(x,device='cuda',dtype=torch.float32)
    rgb=lambda k:tensor(bundle[k]).permute(2,0,1)[None]/255
    return (rgb('x'),tensor([[0.,0.]]),tensor(maps),tensor(np.clip((s-sm)/sd,-8,8)),tensor(np.clip((c-cm)/cd,-8,8))),rgb('y')


@torch.inference_mode()
def score():
    configure()
    lock=read(MAIN/'freeze.json')
    stats=read(DEST/'complete.json')
    if not stats['events']:
        return
    cases=rows(DEST/'frames.csv')
    with np.load(PREVIOUS.parent/'go2-deblur-multimodal-20261204/normalization.npz') as z:
        norm=[z[k].reshape(1,10,-1) for k in ('sm','sd','cm','cd')]
    selected={lock['selected'][k] for k in ('full','balanced')}
    tested=sorted({(a,t) for a in selected for t in ARMS}|{(lock['baseline_rgb'],'rgb')})
    out=[]
    for seed in SEEDS:
        systems=Systems(lock,seed)
        for case in cases:
            with np.load(DEST/case['file']) as bundle:
                pack,ref=inputs(bundle,norm)
            anchor=systems.anchor(pack)
            for a,t in tested:
                e,p,u=metrics(systems.render(a,t,subset(pack,t),anchor),ref,True)
                out.append(dict(arch=a,arm=t,seed=seed,family=case['family'],route=case['route'],frame=case['frame'],
                                stratum=case['stratum'],mse=e[0],psnr=p[0],ssim=u[0]))
    write_rows(DEST/'scores.csv',out)
    contrasts=[]
    for group in ('all','maneuver_pool','return_enriched'):
        part=[r for r in out if group=='all' or r['stratum']==group]
        if part:
            for a in sorted(selected):
                _,g=summary(part,a,lock['baseline_rgb'])
                contrasts.extend(dict(group=group,**r) for r in g)
    write_rows(DEST/'gains.csv',contrasts)
    from followup_jobs import publish
    publish()


def main():
    if len(sys.argv)>1 and sys.argv[1]=='one':
        reversal.DEST=DEST
        try:
            reversal.continuous_capture(sys.argv[2],Path(sys.argv[3]))
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    design()
    if sys.argv[1]=='design':
        return
    while not ((HERE/'balanced-development/population.csv').is_file() and (HERE/'prospective-4/cohort-check.json').is_file()):
        time.sleep(30)
    capture()
    while not (MAIN/'freeze.json').is_file():
        time.sleep(30)
    score()


if __name__=='__main__':
    main()
