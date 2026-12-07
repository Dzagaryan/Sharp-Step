"""Confirm replicated generators on untouched third-series routes using the validation-selected RGB comparator."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch

from campaign_models import folder,network,predict,source as extended_input
from candidate_repeat import ANCHOR,FIRST,ROOT as REPEAT,locations
from choice_train import Samples
from conditioned_candidates import ConditionedCandidates
from confirm import picture
from data import read
from detail_mixture import DetailMixture
from evaluate_study import metrics
from optical_stream import OpticalStream
from screen import configure,SEEDS
from selection import digest
from sharp_choices import CandidateBank
from shutter_visibility import rows
from study_data import HERE,PREVIOUS,ARMS,write_rows,save_json

ROOT=FIRST/'independent'
COHORT='prospective-3'
FORMAL=HERE/'round3'
ROSTER=HERE/'groups'/(COHORT+'.csv')
GROUPS=('strong','quiet','all','strong_cmd_near_contact')


def register():
    file=ROOT/'registration.json'
    source=HERE/COHORT/'routes.json'
    targets=read(source);checks={}
    if file.exists():
        old=[Path(s) for s in read(file)['other_cohorts']]
    else:
        old=[p for p in sorted(HERE.glob('*/routes.json')) if p!=source]
        old.extend((PREVIOUS/'routes.json',PREVIOUS/'reversal/routes.json',PREVIOUS.parent/'go2-deblur-multimodal-20261204/routes.json'))
    for p in old:
        others=read(p)
        for k in ('family','seed','scene'):
            if {r[k] for r in targets}&{r[k] for r in others}:raise ValueError(('Overlapping populations',p,k))
        checks[str(p)]=dict(routes=len(others),sha256=digest(p))
    sources=(HERE/'candidate_confirmation.py',HERE/'candidate_repeat.py',REPEAT/'protocol.txt',REPEAT/'selection.json',ROSTER,source)
    lock=dict(files={str(p.relative_to(HERE)):digest(p) for p in sources},other_cohorts=checks,groups=list(GROUPS))
    if file.exists() and read(file)!=lock:raise ValueError('Supplemental test registration changed')
    if not file.exists() and list((FORMAL/COHORT).glob('*/native.csv')):raise ValueError('Main test already opened')
    save_json(file,lock)


def decision():
    local=read(REPEAT/'weights.json');official=read(FORMAL/'freeze.json')
    if local['seeds']!=official['seeds']:raise ValueError('Different seed roster')
    core=official['baseline_rgb'];rgb={core:official['rgb_selection'][core]}
    candidates=local['validation_rgb']
    for name in candidates[str(SEEDS[0])]:
        rgb[name]=float(np.mean([candidates[str(seed)][name] for seed in SEEDS]))
    selected=min(rgb,key=lambda name:(rgb[name],name!=core,name))
    scores=dict(core=core,full=local['architecture'],rgb=selected,validation_mse=rgb,
                pilot_weights=digest(REPEAT/'weights.json'),formal_freeze=digest(FORMAL/'freeze.json'),
                registration=digest(ROOT/'registration.json'))
    dest=ROOT/'freeze.json'
    if dest.exists() and read(dest)!=scores:raise ValueError('Independent comparison changed')
    save_json(dest,scores)
    return scores


def subset(packet,arm):
    x,xy,p,s,c=packet;path,cmd,sens=ARMS[arm]
    motion=p if path else torch.eye(3,dtype=p.dtype,device=p.device).expand_as(p)
    return x,xy,motion,s if sens else torch.zeros_like(s),c if cmd else torch.zeros_like(c)


def load_model(model,path,checks):
    if checks is not None and digest(path)!=checks[str(path.relative_to(HERE))]:raise ValueError(('Weights changed',path))
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return model.cuda().eval()


class Restorers:
    def __init__(self,seed,design,checks=None):
        fit,bank,detail=locations(seed)
        if checks is not None:
            base=folder(ANCHOR,'rgb',seed)/'best.pt'
            if digest(base)!=checks[str(base.relative_to(HERE))]:raise ValueError('Changed base RGB')
        self.base=network(ANCHOR,'rgb',seed)
        self.bank=load_model(CandidateBank(),bank/'fits'/f'candidate_bank-rgb-{seed}'/'best.pt',checks)
        self.models={}
        for arm in ARMS:
            name=design['full'];weights=fit/'fits'/f'{name}-{arm}-{seed}'/'best.pt'
            self.models[arm]=load_model(ConditionedCandidates(name),weights,checks)
        if design['rgb'] in ('pixel_bounded','pixel_signed'):
            name=design['rgb']
            self.models['selected_rgb']=load_model(DetailMixture(name),detail/'fits'/f'{name}-rgb-{seed}'/'best.pt',checks)

    def inputs(self,packet):
        rgb=subset(packet,'rgb')
        base=predict(ANCHOR,self.base,rgb).clamp(0,1).mul(255).round()/255
        return self.bank(packet[0],base)

    def render(self,packet,variants,tag):
        arm='rgb' if tag=='selected_rgb' else tag
        return self.models[tag](subset(packet,arm),variants)


@torch.inference_mode()
def development_check():
    data=Samples('validation');key=data.keys[0]
    packet,anchor,target=data.batch([(*key,0,0)],'full')
    meta=data.metadata([key])[0]
    pick=read(REPEAT/'selection.json')['selected_full']
    design=dict(full=pick,rgb='pixel_bounded')
    rest=Restorers(SEEDS[0],design);variants=rest.inputs(packet)
    errors={}
    for arm in rest.models:
        actual_arm=arm if arm!='selected_rgb' else 'rgb'
        native,_,_=data.batch([(*key,0,0)],actual_arm)
        for lhs,rhs in zip(subset(packet,actual_arm),native,strict=True):torch.testing.assert_close(lhs,rhs,rtol=0,atol=0)
        out=rest.render(packet,variants,arm)
        e,_,_=metrics(out,target,True)
        path=(FIRST/'scores'/pick/(arm+'.csv') if arm!='selected_rgb' else HERE/'detail-mixture/scores/pixel_bounded/rgb.csv')
        row=next(r for r in rows(path) if r['condition']=='native' and r['route']==meta['route'] and int(r['frame'])==meta['frame'])
        delta=abs(float(e[0])-float(row['mse']))
        if delta>.015:raise ValueError(('Independent entry point disagrees with development replay',arm,delta))
        errors[arm]=delta
    save_json(ROOT/'development-check.json',dict(**meta,max_mse_discrepancy=max(errors.values()),per_arm=errors))


@torch.inference_mode()
def score(seed,design):
    dest=ROOT/str(seed);complete=dest/'complete.json'
    if complete.is_file():return
    manifest=read(REPEAT/'weights.json')
    rest=Restorers(seed,design,manifest['files']);stream=OpticalStream(COHORT)
    with ROSTER.open() as f:
        import csv
        labels={(r['route'],int(r['frame'])):r for r in csv.DictReader(f)}
    if len(labels)!=len(stream.keys) or len(stream.keys)!=7200:raise ValueError('Incomplete test roster')
    ex=min((r['route'],int(r['frame'])) for r in labels.values() if r['strong']=='1')
    profile=[]
    packet,_=stream.numbered_batch([stream.keys[120]],'full','native',True)
    for tag in rest.models:
        times=[]
        for i in range(12):
            torch.cuda.synchronize();start=time.perf_counter()
            rest.render(packet,rest.inputs(packet),tag)
            torch.cuda.synchronize()
            if i>=3:times.append((time.perf_counter()-start)*1000)
        params=sum(p.numel() for m in (rest.base,rest.bank,rest.models[tag]) for p in m.parameters())
        profile.append(dict(arm=tag,parameters=params,ms=np.median(times),trials=len(times),
                            definition='GPU RGB through final image, including shared DeepBlind and RGB candidates, precomputed causal geometry'))
    write_rows(dest/'profile.csv',profile)
    for i,route in enumerate(stream.routes):
        r=route.r;key=r['key'];out=dest/'routes'/(key+'.csv')
        if out.is_file():continue
        output=[]
        for j in r['ids']:
            packet,target=stream.numbered_batch([(i,j)],'full','native',True)
            if j in (r['ids'][0],r['ids'][-1]):
                for arm in ARMS:
                    check,_=stream.numbered_batch([(i,j)],arm,'native',True)
                    for a,b in zip(subset(packet,arm),check,strict=True):torch.testing.assert_close(a,b,rtol=0,atol=0)
            variants=rest.inputs(packet)
            for tag in rest.models:
                pred=rest.render(packet,variants,tag);mse,psnr,ssim=metrics(pred,target,True)
                if seed==SEEDS[0] and (key,j)==ex:
                    images=ROOT/'examples';images.mkdir(exist_ok=True)
                    for name,img in [('input',packet[0]),('sharp',target),(tag,pred)]:
                        p=images/(name+'.png')
                        if not p.exists():picture(img[0]).save(p)
                    if design['rgb']==design['core'] and not (images/'selected_rgb.png').is_file():
                        model=design['core'];path=folder(model,'rgb',seed)/'best.pt'
                        official=read(FORMAL/'freeze.json')
                        if digest(path)!=official['files'][str(path)]:raise ValueError('Example RGB baseline changed')
                        args,_=stream.numbered_batch([(i,j)],'rgb','native',extended_input(model))
                        comparator=network(model,'rgb',seed)
                        picture(predict(model,comparator,args)[0]).save(images/'selected_rgb.png')
                        del comparator
                    save_json(images/'coordinates.json',dict(route=key,frame=j,x=100,y=48,width=185,height=118))
                output.append(dict(family=r['family'],route=key,frame=j,arm=tag,mse=mse[0],psnr=psnr[0],ssim=ssim[0]))
        if len(output)!=150*len(rest.models):raise ValueError('Incomplete route')
        write_rows(out,output);print(seed,key,flush=True)
    save_json(complete,dict(routes=len(stream.routes),frames=len(stream.keys),models=list(rest.models),freeze=digest(ROOT/'freeze.json')))


def calculate(design):
    rows_by_seed=[]
    labels={(r['family'],r['route'],int(r['frame'])):r for r in rows(ROSTER)}
    tags=[*ARMS]
    if design['rgb']!=design['full']:tags.append('selected_rgb')
    for seed in SEEDS:
        case={k:{} for k in tags}
        def put(tag,r):
            k=r['family'],r['route'],int(r['frame'])
            if k not in labels or k in case[tag]:raise ValueError(('Unmatched frame',seed,tag,k))
            case[tag][k]=[float(r[field]) for field in ('mse','psnr','ssim')]
        for p in (ROOT/str(seed)/'routes').glob('*.csv'):
            for r in rows(p):put(r['arm'],r)
        if design['rgb']==design['core']:
            p=FORMAL/COHORT/f'{design["core"]}-rgb-{seed}'/'native.csv'
            if not p.exists():return False
            for r in rows(p):put('selected_rgb',r)
        if any(set(labels)!=set(v) for v in case.values()):raise ValueError('Incomplete all-route score')
        rows_by_seed.append(case)
    metrics_out=[];effects=[];family_rows=[]
    locked=[('rgb','path'),('path','path_commands'),('path_commands','full'),('path_sensors','full'),('rgb','full')]
    if 'selected_rgb' in tags:locked.append(('selected_rgb','full'))
    for group in GROUPS:
        def belongs(r):
            if group=='all':return True
            if group=='strong_cmd_near_contact':return r['strong']=='1' and r['cmd_near_contact']=='1'
            return r[group]=='1'
        selected=sorted(k for k,r in labels.items() if belongs(r));families=sorted({k[0] for k in selected})
        if not families:continue
        idx={f:[k for k in selected if k[0]==f] for f in families}
        stats=dict(group=group,frames=len(selected),routes=len({k[1] for k in selected}),families=len(families),seeds=len(SEEDS))
        means={}
        for tag in tags:
            v=np.array([[np.mean([s[tag][k] for k in idx[f]],axis=0) for f in families] for s in rows_by_seed])
            means[tag]=v
            m,p,u=v.mean((0,1))
            metrics_out.append(dict(**stats,arm=tag,mse=m,psnr=p,ssim=u))
            for i,seed in enumerate(SEEDS):
                for j,fam in enumerate(families):
                    family_rows.append(dict(group=group,arm=tag,seed=seed,family=fam,mse=v[i,j,0],psnr=v[i,j,1],ssim=v[i,j,2]))
        rng=np.random.default_rng(126206);draw=rng.integers(len(families),size=(20000,len(families)));starts=rng.integers(3,size=(20000,3))
        for a,b in locked:
            v0=means[a][:,:,0];v1=means[b][:,:,0]
            m0=v0.mean();m1=v1.mean()
            lo=hi=lc=hc=''
            if len(families)>1:
                lo,hi=np.quantile(100*(1-v1.mean(0)[draw].mean(1)/v0.mean(0)[draw].mean(1)),(.025,.975))
                lc,hc=np.quantile(100*(1-v1[starts[:,:,None],draw[:,None,:]].mean((1,2))/v0[starts[:,:,None],draw[:,None,:]].mean((1,2))),(.025,.975))
            effects.append(dict(**stats,before=a,after=b,mse_base=m0,mse_new=m1,gain=100*(1-m1/m0),low=lo,high=hi,crossed_low=lc,crossed_high=hc))
    write_rows(ROOT/'families.csv',family_rows);write_rows(ROOT/'metrics.csv',metrics_out);write_rows(ROOT/'gains.csv',effects)
    return True


def queue():
    register();development_check()
    while not ((REPEAT/'weights.json').is_file() and (FORMAL/'freeze.json').is_file()):time.sleep(30)
    pick=decision()
    for seed in SEEDS:score(seed,pick)
    while not calculate(pick):time.sleep(45)
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('queue','check','summarize'));a=p.parse_args();configure()
    if a.action=='queue':queue()
    elif a.action=='check':development_check()
    else:calculate(read(ROOT/'freeze.json'))
