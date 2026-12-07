"""Refit the whole candidate pipeline at two more seeds without changing single-seed training or model selection."""
import argparse
from collections import defaultdict
import fcntl
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import torch

import choice_train as training
from campaign_models import folder,network,predict
from choice_cache import ROOT as ORIGINAL,ANCHOR,COUNTS,original
from screen import SEEDS,configure
from selection import digest
from shutter_visibility import rows
from study_data import ARMS,HERE,save_json,write_rows
from data import read

ROOT=ORIGINAL/'replication'
CONDITIONS=('native','hard','no_commands','no_sensors','no_path','donor_commands')


def register():
    files=(HERE/'choice_replication.py',ORIGINAL/'registration.json',ROOT/'protocol.txt',ORIGINAL/'event-gains.csv')
    locked=dict(files={str(f.relative_to(HERE)):digest(f) for f in files},anchor=ANCHOR,
                seed_weights={str(s):digest(folder(ANCHOR,'rgb',s)/'best.pt') for s in SEEDS},seeds=list(SEEDS))
    with (ROOT/'.registration.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        path=ROOT/'registration.json'
        if path.exists():
            earlier=read(path)
            if earlier==locked:return
            archived=ROOT/'registration-v1.json'
            if not archived.is_file() or earlier!=read(archived):raise ValueError('Replication design changed')
            old=earlier['files'].copy()
            if old.pop('choice_replication.py')!=digest(ROOT/'choice_replication-v1.py'):raise ValueError('Original source changed')
            if {k:v for k,v in locked['files'].items() if k!='choice_replication.py'}!=old or any(earlier[k]!=locked[k] for k in ('anchor','seed_weights','seeds')):
                raise ValueError('Experimental inputs changed')
        save_json(path,locked)


@torch.inference_mode()
def cache(seed,dest):
    record=read(ROOT/'registration.json')
    if digest(folder(ANCHOR,'rgb',seed)/'best.pt')!=record['seed_weights'][str(seed)]:raise ValueError('Anchor identity')
    net=network(ANCHOR,'rgb',seed)
    for split in COUNTS:
        output=dest/'cache'/split
        if (output/'complete.json').exists():continue
        d,keys=original(split);group=defaultdict(list)
        for i,j in keys:group[i].append(j)
        roster=[]
        for i,js in group.items():
            r=d.routes[i].r;sub=output/r['key'];sub.mkdir(exist_ok=True,parents=True)
            if not (sub/'frames.csv').exists():
                scratch=sub/'rgb.partial.npy'
                images=np.lib.format.open_memmap(scratch,mode='w+',dtype='u1',shape=(len(js),216,384,3))
                records=[]
                for off in range(0,len(js),2):
                    batch=js[off:off+2]
                    args,target=d.batch([(i,j,0,0) for j in batch],'rgb')
                    y=predict(ANCHOR,net,args).clamp(0,1).mul(255).round()
                    loss=(y-target.mul(255).round()).double().square().mean((1,2,3))
                    images[off:off+len(batch)]=y.byte().permute(0,2,3,1).cpu().numpy()
                    for n,(j,mse) in enumerate(zip(batch,loss.tolist(),strict=True)):
                        records.append(dict(family=r['family'],route=r['key'],frame=r['ids'][j],ordinal=off+n,mse=mse))
                images.flush();del images;scratch.replace(sub/'rgb.npy');write_rows(sub/'frames.csv',records)
            roster.extend(rows(sub/'frames.csv'))
            print(seed,split,r['key'],len(js),flush=True)
        reference=rows(ORIGINAL/'cache'/split/'frames.csv')
        key=lambda r:(r['family'],r['route'],r['frame'],r['ordinal'])
        if len(roster)!=COUNTS[split] or [key(r) for r in reference]!=[key(r) for r in roster]:raise ValueError('Wrong cache population')
        write_rows(output/'frames.csv',roster);save_json(output/'complete.json',dict(seed=seed,frames=len(roster),weights=record['seed_weights'][str(seed)]))
        del d


def phase(seed,action):
    configure();register();dest=ROOT/str(seed)
    if action=='cache':cache(seed,dest);return
    # In this isolated worker the unchanged first-seed trainer resolves weights, fit paths and data caches at these two globals.
    training.SEED=seed;training.ROOT=dest
    if action=='train':
        tr=training.Samples('train');val=training.Samples('historical')
        training.fit('candidate_bank','rgb',tr,val);bank=training.load('candidate_bank','rgb')
        for arm in ARMS:training.fit('choice_router',arm,tr,val,bank)
        return
    data=training.Samples('validation');bank=training.load('candidate_bank','rgb')
    for arm in ARMS:
        path=dest/'validation'/(arm+'.csv')
        if not path.exists():
            scores=training.measure(bank,training.load('choice_router',arm),data,arm,CONDITIONS if arm=='full' else ('native',))
            write_rows(path,scores)
        expected=len(CONDITIONS) if arm=='full' else 1
        if len(rows(path))!=1155*expected:raise ValueError((seed,arm,'incomplete inference'))


def summarize():
    labels={(r['family'],r['route'],r['frame']):r for r in rows(HERE/'groups/maneuvers-development.csv') if int(r['strong'])}
    runs=[]
    for seed in SEEDS:
        dest=ORIGINAL if seed==SEEDS[0] else ROOT/str(seed);res={}
        for arm in ARMS:
            records=rows(dest/'validation'/(arm+'.csv'))
            for cond in CONDITIONS if arm=='full' else ('native',):
                rr=[r for r in records if r['condition']==cond]
                key=lambda r:(r['family'],r['route'],r['frame'])
                res[arm,cond]={key(r):float(r['mse']) for r in rr}
                if arm=='full' and cond=='native':res['anchor','native']={key(r):float(r['anchor_mse']) for r in rr}
        runs.append(res)
    keys=set(runs[0]['full','native'])
    if len(keys)!=1155 or any(set(v)!=keys for r in runs for v in r.values()):raise ValueError('Mispaired routes or starts')
    contrasts=[('strong_rgb','anchor','native','full','native'),('matched_rgb','rgb','native','full','native'),
           ('trajectory','rgb','native','path','native'),('commands_after_path','path','native','path_commands','native'),
           ('raw_after_commands','path_commands','native','full','native'),('commands_after_raw','path_sensors','native','full','native')]
    contrasts += [(key,'full',key,'full','native') for key in ('no_commands','donor_commands','no_sensors','no_path')]
    summary=[];per_seed=[];raw=[]
    for cohort in ('strong','cmd_response','cmd_near_contact'):
        kk=sorted(k for k in keys if int(labels[k][cohort]));fams=sorted({k[0] for k in kk})
        rng=np.random.default_rng(126206);draws=rng.integers(len(fams),size=(20000,len(fams)));sd=rng.integers(3,size=(20000,3))
        for name,a,ca,b,cb in contrasts:
            if cohort!='strong' and name not in ('no_commands','donor_commands'):continue
            val=np.array([[[np.mean([r[q][k] for k in kk if k[0]==f]) for q in ((a,ca),(b,cb))] for f in fams] for r in runs])
            def gain(x):return 100*(1-x[...,1]/x[...,0])
            z=val.mean((0,1));by_seed=gain(val.mean(1))
            family=gain(val.mean(0)[draws].mean(1));cross=gain(val[sd[:,:,None],draws[:,None,:]].mean((1,2)))
            lo,hi=np.quantile(family,[.025,.975]);cl,ch=np.quantile(cross,[.025,.975])
            summary.append(dict(cohort=cohort,comparison=name,frames=len(kk),routes=len({k[1] for k in kk}),families=len(fams),starts=3,
                     mse_base=z[0],mse_new=z[1],gain=gain(z),low=lo,high=hi,crossed_low=cl,crossed_high=ch,positive_starts=int((by_seed>0).sum())))
            for i,seed in enumerate(SEEDS):
                per_seed.append(dict(cohort=cohort,comparison=name,seed=seed,gain=by_seed[i]))
                raw.extend(dict(cohort=cohort,comparison=name,seed=seed,family=f,mse_base=val[i,j,0],mse_new=val[i,j,1]) for j,f in enumerate(fams))
    write_rows(ROOT/'seed-effects.csv',per_seed);write_rows(ROOT/'family-effects.csv',raw);write_rows(ROOT/'three-seed-gains.csv',summary)


def queue():
    for seed in SEEDS[1:]:
        dest=ROOT/str(seed);dest.mkdir(exist_ok=True)
        for action in ('cache','train','score'):
            while True:
                available=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
                if available<4400:time.sleep(20);continue
                with (dest/(action+'.log')).open('a+') as out:
                    pos=out.tell()
                    worker=subprocess.run([sys.executable,'-Bu',__file__,action,'--seed',str(seed)],stdout=out,stderr=subprocess.STDOUT)
                    out.seek(pos);log=out.read()
                if worker.returncode==0:break
                if 'torch.OutOfMemoryError' not in log:raise RuntimeError((seed,action,worker.returncode))
                time.sleep(20)
    summarize()
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('register','queue','cache','train','score','summarize'));p.add_argument('--seed',type=int,choices=SEEDS[1:])
    a=p.parse_args()
    if a.action=='register':register()
    elif a.action=='queue':register();queue()
    elif a.action=='summarize':summarize()
    elif a.seed is None:p.error('Supply --seed')
    else:phase(a.seed,a.action)
