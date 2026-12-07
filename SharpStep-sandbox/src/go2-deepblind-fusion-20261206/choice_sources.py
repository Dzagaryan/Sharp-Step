"""Separate directly delivered controller fields from their path through predicted motion in all three frozen candidate routers."""
import argparse
import subprocess
import sys
from time import sleep
import numpy as np
import torch

import choice_train as training
from choice_cache import ROOT as BANK
from data import read
from detail_audit import counterfactuals
from screen import configure,SEEDS
from selection import digest
from sharp_choices import render
from shutter_visibility import rows
from study_data import HERE,FLAGS,motion_maps,predictor,save_json,write_rows

ROOT=BANK/'replication'
PAIRS={'body':('no_body','native'),'joint_targets':('no_joint_targets','native'),'plan':('no_plan','native'),
       'timely_plan':('late_plan','native'),'correct_trajectory':('donor_path','native'),
       'direct_commands':('no_commands','native'),'commands_in_path_only':('no_commands','command_path_only'),
       'commands_in_path_when_direct_present':('native','command_both'),'direct_when_in_path':('command_path_only','command_both'),
       'both_paths':('no_commands','command_both')}


def register():
    files=(HERE/'choice_sources.py',ROOT/'controller-protocol.txt',ROOT/'registration.json',HERE/'detail_audit.py')
    lock={str(p.relative_to(HERE)):digest(p) for p in files}
    if (ROOT/'controller-registration.json').is_file() and read(ROOT/'controller-registration.json')!=lock:
        raise ValueError('Controller study registration changed')
    save_json(ROOT/'controller-registration.json',lock)


@torch.inference_mode()
def measure(seed):
    dest=BANK if seed==SEEDS[0] else ROOT/str(seed);out=ROOT/'controller-frames'/f'{seed}.csv'
    if out.is_file():return
    training.ROOT=dest;training.SEED=seed
    data=training.Samples('validation');bank=training.load('candidate_bank','rgb');model=training.load('choice_router','full')
    delayed,donors=counterfactuals(data)
    paths={}
    for i in sorted({i for i,j in data.keys}):
        r=data.data.routes[i]
        pose=predictor('feature',-1)(r.s,r.c,r.g,FLAGS['on'])
        finite=motion_maps(pose,False)
        rot=pose.copy();rot[:,:,:3]=0
        paths[i]=np.stack((finite,motion_maps(rot,False)),axis=1)
    fixed={(r['route'],int(r['frame']),r['condition']):float(r['mse']) for r in rows(dest/'validation/full.csv')}
    records=[]
    for start in range(0,len(data.keys),3):
        keys=data.keys[start:start+3];args,anchor,target=data.batch([(*key,0,0) for key in keys],'full')
        x,xy,p,s,c=args;v=bank(x,anchor)
        new=torch.as_tensor(np.asarray([paths[i][j] for i,j in keys]),device=p.device)
        foreign=[donors[k] for k in keys]
        other=torch.as_tensor(np.asarray([[data.data.paths[i][j],data.data.rotation[i][j]] for i,j in foreign]),device=p.device)
        late=torch.as_tensor(np.asarray([delayed[i][j] for i,j in keys]),device=c.device)
        zero=torch.zeros_like(c)
        modes={'native':(p,c),'no_commands':(p,zero),'command_path_only':(new,zero),'command_both':(new,c),
               'late_plan':(p,late),'donor_path':(other,c)}
        for mode,sl in [('no_body',slice(0,4)),('no_joint_targets',slice(4,17)),('no_plan',slice(17,21))]:
            masked=c.clone();masked[:,:,sl]=0;modes[mode]=(p,masked)
        one=[dict(**meta) for meta in data.metadata(keys)]
        for mode,(path,command) in modes.items():
            y=render(v,model(x,anchor,v,xy,path,s,command)).clamp(0,1).mul(255).round()
            mse=(y-target.mul(255).round()).double().square().mean((1,2,3)).tolist()
            for value,r in zip(mse,one,strict=True):
                if mode in ('native','no_commands'):
                    np.testing.assert_allclose(value,fixed[r['route'],r['frame'],mode],rtol=0,atol=1.e-9)
                r[mode]=value
        records.extend(one)
    write_rows(out,records)


def summarize():
    seeds=[rows(ROOT/'controller-frames'/f'{seed}.csv') for seed in SEEDS]
    key=lambda r:(r['family'],r['route'],r['frame'])
    keys=[key(r) for r in seeds[0]]
    if len(set(keys))!=1155 or any([key(r) for r in data]!=keys for data in seeds):raise ValueError('Mispaired routes')
    labels={key(r):r for r in rows(HERE/'groups/maneuvers-development.csv')}
    fam=np.array([k[0] for k in keys]);event=np.array([int(labels[k]['cmd_near_contact']) for k in keys],dtype=bool)
    families=sorted(set(fam));out=[];events=[];per_seed=[]
    rng=np.random.default_rng(126206);draw=rng.integers(len(families),size=(20000,len(families)));sdraw=rng.integers(3,size=(20000,3))
    for label,(a,b) in PAIRS.items():
        risks=np.array([[[float(r[k]) for k in (a,b)] for r in records] for records in seeds])
        contrasts=[]
        for cohort,mask in [('strong',np.ones(len(fam),dtype=bool)),('cmd_near_contact',event),('remaining',~event)]:
            if any(not (mask&(fam==f)).any() for f in families):raise ValueError('Incomplete paired event families')
            m=np.stack([risks[:,mask&(fam==f)].mean(1) for f in families],axis=1)
            mean=m.mean((0,1))
            gain=lambda x:100*(1-x[...,1]/x[...,0])
            point=gain(mean);boots=gain(m.mean(0)[draw].mean(1))
            cross=gain(m[sdraw[:,:,None],draw[:,None,:]].mean((1,2)))
            lo,hi=np.quantile(boots,[.025,.975]);lc,hc=np.quantile(cross,[.025,.975])
            single=gain(m.mean(1))
            out.append(dict(comparison=label,cohort=cohort,frames=int(mask.sum()),families=len(families),starts=3,mse_base=mean[0],mse_new=mean[1],
                            gain=point,low=lo,high=hi,crossed_low=lc,crossed_high=hc,positive_starts=int((single>0).sum())))
            per_seed.extend(dict(comparison=label,cohort=cohort,seed=seed,gain=g) for seed,g in zip(SEEDS,single,strict=True))
            if cohort!='strong':contrasts.append((point,boots,cross))
        pnorm,bnorm,cnorm=contrasts[1];pe,be,ce=contrasts[0]
        l,h=np.quantile(be-bnorm,[.025,.975]);lc,hc=np.quantile(ce-cnorm,[.025,.975])
        events.append(dict(comparison=label,event_minus_other_pp=pe-pnorm,low=l,high=h,crossed_low=lc,crossed_high=hc))
    write_rows(ROOT/'controller-seeds.csv',per_seed);write_rows(ROOT/'controller-interactions.csv',events);write_rows(ROOT/'controller-gains.csv',out)


def run():
    register()
    for seed in SEEDS:
        dest=BANK if seed==SEEDS[0] else ROOT/str(seed)
        while not (dest/'validation/full.csv').is_file():sleep(10)
        subprocess.run([sys.executable,'-Bu',__file__,'worker','--seed',str(seed)],check=True)
    summarize()
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','worker','summarize'));p.add_argument('--seed',type=int,choices=SEEDS)
    a=p.parse_args();configure()
    if a.action=='run':run()
    elif a.action=='worker':measure(a.seed)
    else:summarize()
