"""Replay the zero-selected third generator initialization and capture every registered checkpoint."""
import numpy as np
import torch

import candidate_study as study
import choice_train as training
from candidate_repeat import FIRST,ROOT as REPEAT,locations
from choice_cohorts import mapping
from convergence_validation import compare,PAIRS
from data import read
from screen import configure,atomic_torch,SEEDS
from selection import digest
from shutter_visibility import rows
from study_data import HERE,ARMS,write_rows,save_json

ROOT=FIRST/'epoch-audit'
SEED=SEEDS[-1]
EPOCHS=(0,*study.CHECKS)


def register():
    if not (REPEAT/'weights.json').is_file():raise ValueError('Primary model not frozen')
    f=(HERE/'candidate_epoch_audit.py',ROOT/'protocol.txt',REPEAT/'weights.json',REPEAT/'three-seed-gains.csv',
       HERE/'candidate_study.py',HERE/'conditioned_candidates.py')
    lock={str(p.relative_to(HERE)):digest(p) for p in f}
    dest=ROOT/'registration.json'
    if dest.exists():
        original=read(dest)
        snapshot=ROOT/'registered-source.py'
        if lock!=original:
            source='candidate_epoch_audit.py'
            expected={**lock,source:digest(snapshot)}
            if expected!=original:raise ValueError('Registered run inputs changed')
            amendment=read(ROOT/'frame-key-correction.json')
            if amendment['source_before']!=original[source] or amendment['source_after']!=lock[source]:
                raise ValueError('Unregistered replay code change')
        return
    save_json(dest,lock)


def fit(train,val,bank,recipe,arm):
    dest=ROOT/'fits'/arm;done=dest/'replay.json'
    if done.is_file():return
    dest.mkdir(parents=True,exist_ok=True)
    net=study.create(recipe,'cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=.00035,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=study.STEPS,eta_min=1.e-5)
    rng=np.random.default_rng(SEED);drop=np.random.default_rng(SEED+40)
    resume=dest/'resume.pt'
    if resume.is_file():
        state=torch.load(resume,weights_only=False,map_location='cuda')
        net.load_state_dict(state['model']);opt.load_state_dict(state['optim']);sched.load_state_dict(state['scheduler'])
        start=state['step'];rng.bit_generator.state=state['rng'];drop.bit_generator.state=state['drop']
    else:start=0
    def record(step):
        net.eval()
        hist=study.measure(val,bank,net,arm,1)
        write_rows(dest/f'historical-{step}.csv',hist)
        atomic_torch(dest/f'weights-{step}.pt',net.state_dict())
    if not start:record(0)
    for step in range(start+1,study.STEPS+1):
        packet,a,t=train.batch(train.sample(rng),arm,training.SIDE,dropout=drop.random((training.BATCH,3))>=.05)
        net.train()
        with torch.no_grad():variants=bank(packet[0],a)
        objective=(net(packet,variants)-t).square().mean()*100
        if not objective.isfinite():raise ValueError('Nonfinite replay')
        opt.zero_grad(set_to_none=True);objective.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        opt.step();sched.step()
        if step in study.CHECKS:record(step)
        if step%100==0:atomic_torch(resume,dict(model=net.state_dict(),optim=opt.state_dict(),scheduler=sched.state_dict(),
                                             step=step,rng=rng.bit_generator.state,drop=drop.bit_generator.state))
    original=read(locations(SEED)[0]/'fits'/f'{recipe}-{arm}-{SEED}'/'done.json')
    old={r['step']:r['val_mse'] for r in original['history']}
    now={s:training.avg(rows(dest/f'historical-{s}.csv')) for s in EPOCHS}
    difference=max(abs(old[s]-now[s]) for s in EPOCHS)
    best=min(EPOCHS,key=lambda s:now[s]);valid=best==original['best_step']==0 and difference<=.02
    save_json(done,dict(arm=arm,original=old,replay=now,max_historical_mse_difference=difference,
                        replay_best_step=best,original_best_step=original['best_step'],validated=valid))
    resume.unlink(missing_ok=True)
    print(arm,'validation replay',difference,'selected',best,flush=True)


def evaluate(data,bank,recipe,arm):
    for step in EPOCHS:
        path=ROOT/'scores'/arm/(str(step)+'.csv')
        if path.exists():continue
        model=study.create(recipe,'cuda').eval()
        model.load_state_dict(torch.load(ROOT/'fits'/arm/f'weights-{step}.pt',map_location='cuda',weights_only=True))
        score=study.measure(data,bank,model,arm,1)
        if not step:
            old=mapping([r for r in rows(locations(SEED)[0]/'scores'/recipe/(arm+'.csv')) if r['condition']=='native'],'mse')
            new=mapping([dict(r,frame=str(r['frame'])) for r in score],'mse')
            if old.keys()!=new.keys() or max(abs(old[k]-new[k]) for k in old)>1.e-8:raise ValueError('Initial output differs')
        write_rows(path,score)


def summarize():
    table=[];curves=[]
    allscores={(arm,step):mapping(rows(ROOT/'scores'/arm/(str(step)+'.csv')),'mse') for arm in ARMS for step in EPOCHS}
    for arm in ARMS:
        audit=read(ROOT/'fits'/arm/'replay.json')
        for step in EPOCHS:
            now=allscores[arm,step]
            contrast=compare(allscores[arm,0],now)
            curves.append(dict(arm=arm,step=step,historical_mse=audit['replay'][str(step)],historical_replay_valid=audit['validated'],**contrast))
    for step in EPOCHS:
        for a,b in PAIRS:table.append(dict(step=step,before=a,after=b,**compare(allscores[a,step],allscores[b,step])))
    write_rows(ROOT/'input-gains.csv',table);write_rows(ROOT/'learning-curves.csv',curves)


def run():
    configure();register();chosen=read(REPEAT/'selection.json')['selected_full']
    _,bank_dir,detail=locations(SEED)
    training.ROOT=bank_dir;training.SEED=SEED;study.SEED=SEED
    study.INITIAL=detail/'fits'/f'pixel_signed-rgb-{SEED}'/'best.pt'
    train,val,data=(training.Samples(s) for s in ('train','historical','validation'))
    bank=training.load('candidate_bank','rgb')
    for arm in ARMS:fit(train,val,bank,chosen,arm)
    for arm in ARMS:evaluate(data,bank,chosen,arm)
    summarize()
    from followup_jobs import publish
    publish()


if __name__=='__main__':run()
