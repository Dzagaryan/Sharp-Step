"""Test whether chronological auxiliary images make telemetry more useful for the central RGB output."""
import argparse
import numpy as np
import torch

from campaign_models import folder
from choice_cache import ROOT as BANK,ANCHOR,SEED
from choice_cohorts import mapping
from choice_train import Samples,BATCH,SIDE,avg
from convergence_validation import compare,PAIRS
from data import read
from detail_study import measure,MODES
from exposure_targets import ROOT
from latent_exposure import LatentExposure,loss,sample_grid,pull
from screen import atomic_torch,configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE,ARMS,write_rows,save_json

PROGRAMS=('center_only','time_ordered','order_free')
STEPS=1600
CHECKS=(400,900,STEPS)


def baseline(image,anchor):
    return anchor


class Targets:
    def __init__(self,data):
        self.data=data
        self.sides={};self.ordinal={}
        for i,j in data.keys:
            if i in self.sides:continue
            key=data.data.routes[i].r['key']
            dest=ROOT/data.split/key
            self.sides[i]=np.load(dest/'sides.npy',mmap_mode='r')
            self.ordinal[i]={int(r['frame']):int(r['ordinal']) for r in rows(dest/'frames.csv')}

    def batch(self,picks,side=None):
        items=[]
        for i,j,x,y in picks:
            frame=self.data.data.routes[i].r['ids'][j]
            n=self.ordinal[i][int(frame)]
            items.append(self.sides[i][n,:,y:y+side if side else None,x:x+side if side else None])
        return torch.as_tensor(np.asarray(items),device='cuda').permute(0,1,4,2,3).float()/255


def register():
    paths=(HERE/'latent_exposure.py',HERE/'latent_study.py',ROOT/'protocol.txt',ROOT/'targets-registration.json',
           ROOT/'targets.json',BANK/'anchor.json',HERE/'coefficient-teacher/equivalent/paired-input-interaction.csv')
    lock={str(p.relative_to(HERE)):digest(p) for p in paths}
    record=ROOT/'registration.json'
    if record.is_file() and read(record)!=lock:raise ValueError('Latent-exposure study changed')
    save_json(record,lock)


def smoke():
    torch.manual_seed(SEED)
    x=torch.rand(2,3,24,32);anchor=torch.rand_like(x)
    maps=torch.eye(3).repeat(2,2,9,1,1);s=torch.randn(2,10,50,requires_grad=True);c=torch.randn(2,10,21,requires_grad=True)
    origin=torch.tensor([[0.,0.],[48.,72.]])
    m=LatentExposure()
    y,pair=m.views((x,origin,maps,s,c),anchor)
    torch.testing.assert_close(y,anchor,rtol=0,atol=0)
    torch.testing.assert_close(pair,anchor[:,None].expand_as(pair),rtol=0,atol=4.e-6)
    moved=maps[:,0,(0,8)].clone();moved[:,:,0,2]=1.
    grid=sample_grid(moved,origin,24,32)
    image=anchor[:,None].expand(-1,2,-1,-1,-1)
    warped=pull(image,grid);torch.testing.assert_close(warped[:,:,:,:,:-1],image[:,:,:,:,1:],atol=4.e-6,rtol=0)
    with torch.no_grad():m.center[-1].weight.normal_(std=.03)
    y,pair=m.views((x,origin,maps,s,c),anchor);truth=torch.rand_like(pair)
    a=loss(y,pair,anchor,truth,'order_free');b=loss(y,pair,anchor,truth.flip(1),'order_free')
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    gs,gc=torch.autograd.grad(y.square().mean(),(s,c))
    if min(gs.norm(),gc.norm())<=0:raise ValueError('Missing direct-input path to central RGB')
    save_json(ROOT/'smoke.json',dict(fresh_center_matches_rgb=True,identity_endpoints_match=True,known_displacement_px=1,
               order_free_reversal_error=float((a-b).detach().abs()),sensor_gradient=float(gs.norm()),command_gradient=float(gc.norm())))


def fit(train,validation,targets,program,arm):
    dest=ROOT/'fits'/f'{program}-{arm}-{SEED}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'done.json').exists():return
    torch.manual_seed(SEED);net=LatentExposure().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=STEPS,eta_min=1.e-5)
    rng=np.random.default_rng(SEED);drop=np.random.default_rng(SEED+40)
    resume=dest/'resume.pt'
    if resume.is_file():
        state=torch.load(resume,weights_only=False,map_location='cuda')
        net.load_state_dict(state['model']);opt.load_state_dict(state['optim']);sched.load_state_dict(state['scheduler'])
        start=state['step'];best=state['best'];history=state['history'];rng.bit_generator.state=state['rng'];drop.bit_generator.state=state['drop']
    else:
        start=0;net.eval()
        initial=measure(validation,baseline,net,arm,1);best=(avg(initial),0)
        np.testing.assert_allclose(best[0],avg(rows(BANK/'cache/historical/frames.csv')),atol=1.e-8,rtol=0)
        history=[dict(step=0,val_mse=best[0])]
        atomic_torch(dest/'best.pt',net.state_dict());write_rows(dest/'validation.csv',initial)
    for step in range(start+1,STEPS+1):
        picks=train.sample(rng)
        packet,anchor,target=train.batch(picks,arm,SIDE,dropout=drop.random((BATCH,3))>=.05)
        target_views=None if program=='center_only' else targets.batch(picks,SIDE)
        net.train()
        center,sides=net.views(packet,anchor)
        objective=loss(center,sides,target,target_views,program)
        if not objective.isfinite():raise ValueError((program,arm,step,'nonfinite'))
        opt.zero_grad(set_to_none=True);objective.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        opt.step();sched.step()
        if step in CHECKS:
            net.eval();measured=measure(validation,baseline,net,arm,1);mse=avg(measured)
            history.append(dict(step=step,val_mse=mse))
            if mse<best[0]:
                best=(mse,step);atomic_torch(dest/'best.pt',net.state_dict());write_rows(dest/'validation.csv',measured)
            print(program,arm,step,round(mse,5),flush=True)
        if step%200==0:
            atomic_torch(resume,dict(model=net.state_dict(),optim=opt.state_dict(),scheduler=sched.state_dict(),
                        step=step,best=best,history=history,rng=rng.bit_generator.state,drop=drop.bit_generator.state))
    count=sum(p.numel() for p in net.parameters())
    save_json(dest/'done.json',dict(architecture=program,arm=arm,seed=SEED,trainable_parameters=count,
              parameters=count+read(folder(ANCHOR,'rgb',SEED)/'done.json')['parameters'],steps=STEPS,best=best[0],best_step=best[1],history=history))
    resume.unlink(missing_ok=True)


@torch.inference_mode()
def evaluate(data,targets,program,arm):
    path=ROOT/'scores'/program/(arm+'.csv');extra=ROOT/'endpoint-scores'/program/(arm+'.csv')
    if path.exists() and extra.exists():return
    net=LatentExposure().cuda().eval()
    net.load_state_dict(torch.load(ROOT/'fits'/f'{program}-{arm}-{SEED}'/'best.pt',map_location='cuda',weights_only=True))
    if not path.exists():write_rows(path,measure(data,baseline,net,arm,1,MODES if arm=='full' else ('native',)))
    expected=mapping([r for r in rows(path) if r['condition']=='native'],'mse')
    records=[]
    for start in range(0,len(data.keys),3):
        keys=data.keys[start:start+3];picks=[(*k,0,0) for k in keys]
        packet,anchor,ref=data.batch(picks,arm);truth=targets.batch(picks).mul(255).round()
        center,pair=net.views(packet,anchor);pair=pair.mul(255).round()
        good=(pair-truth).double().square().mean((1,2,3,4)).tolist()
        flipped=(pair-truth.flip(1)).double().square().mean((1,2,3,4)).tolist()
        error=(center.mul(255).round()-ref.mul(255).round()).double().square().mean((1,2,3)).tolist()
        for meta,proper,reverse,m in zip(data.metadata(keys),good,flipped,error,strict=True):
            np.testing.assert_allclose(m,expected[meta['family'],meta['route'],str(meta['frame'])],atol=1.e-9,rtol=0)
            records.append(dict(**meta,center=m,ordered=proper,reversed=reverse))
    write_rows(extra,records)


def summarize():
    table=[];interactions=[];program_scores={}
    for prog in PROGRAMS:
        centers={};sides={}
        for arm in ARMS:
            file=ROOT/'endpoint-scores'/prog/(arm+'.csv')
            if not file.exists():continue
            data=rows(file);centers[arm]=mapping(data,'center');sides[arm]=mapping(data,'ordered')
            table.append(dict(program=prog,output='endpoint_order',before='reversed',after=arm,**compare(mapping(data,'reversed'),sides[arm])))
            if arm=='full':
                original=rows(ROOT/'scores'/prog/'full.csv')
                for cond in MODES[1:]:
                    counter=mapping([r for r in original if r['condition']==cond],'mse')
                    table.append(dict(program=prog,output='center',before=cond,after='full',**compare(counter,centers[arm])))
        for output,arm_scores in [('center',centers),('endpoints',sides)]:
            for a,b in PAIRS:
                if a in arm_scores and b in arm_scores:table.append(dict(program=prog,output=output,before=a,after=b,**compare(arm_scores[a],arm_scores[b])))
        if set(centers)==set(ARMS):program_scores[prog]=centers
    for base,new in [('center_only','time_ordered'),('center_only','order_free'),('order_free','time_ordered')]:
        if base not in program_scores or new not in program_scores:continue
        keys=sorted(program_scores[base]['rgb']);families=sorted({k[0] for k in keys})
        if len(keys)!=1155 or any(set(keys)!=set(ars[a]) for ars in program_scores.values() for a in ARMS):raise ValueError('Unequal RGB cohorts')
        means=np.array([[[np.mean([program_scores[m][a][k] for k in keys if k[0]==f]) for a in ('rgb','full')] for m in (base,new)] for f in families])
        def effect(v):
            gains=100*(1-v[...,1]/v[...,0])
            return gains[...,1]-gains[...,0]
        draw=np.random.default_rng(126206).integers(len(families),size=(20000,len(families)))
        low,high=np.quantile(effect(means[draw].mean(1)),(.025,.975))
        interactions.append(dict(base=base,new=new,frames=len(keys),families=len(families),difference_pp=effect(means.mean(0)),low_pp=low,high_pp=high))
    if table:write_rows(ROOT/'validation-gains.csv',table)
    if interactions:write_rows(ROOT/'paired-input-interaction.csv',interactions)


def run():
    from time import sleep
    while not (ROOT/'targets.json').is_file():sleep(10)
    smoke();register()
    train,val,data=(Samples(s) for s in ('train','historical','validation'))
    tr=Targets(train);dev=Targets(data)
    for mode in PROGRAMS:
        for arm in ARMS:fit(train,val,tr,mode,arm)
        for arm in ARMS:evaluate(data,dev,mode,arm)
        summarize()
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('run','smoke','summarize'));a=p.parse_args();configure()
    if a.action=='run':run()
    elif a.action=='smoke':smoke()
    else:summarize()
