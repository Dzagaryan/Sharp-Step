"""Measure and distil recoverable detail in a convex hull of sharp training exemplars."""
from argparse import ArgumentParser
import numpy as np
import torch

from exemplar_model import Gallery, K, MemorySelector, NTILES, SEED
from exemplar_study import BATCH,CHECKS,STEPS,QuerySet,atomic_weights,flags
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import ARMS,HERE,save_json,write_rows
from data import read
from convergence_validation import compare,PAIRS

ROOT=HERE/'exemplar-projection'
MEMORY=HERE/'exemplar-memory'
REGIMES=('ordinary','distilled')
ITERATIONS=24


def candidates(anchor,residuals):
    return torch.cat((anchor[:,None],(anchor[:,None]+residuals).clamp(0,255)),1)


@torch.inference_mode()
def project(vertex, target, iterations=ITERATIONS):
    # Translate to the anchor to avoid subtracting two large nearly equal absolute brightness energies.
    delta=vertex-vertex[:,:1]
    truth=target-vertex[:,0]
    gram=(delta @ delta.transpose(1,2))/target.shape[-1]
    dot=(delta @ truth.unsqueeze(-1)).squeeze(-1)/target.shape[-1]
    weights=torch.zeros_like(dot)
    weights[:,0]=1
    ids=torch.arange(len(weights),device=target.device)
    for _ in range(iterations):
        inner=(gram @ weights.unsqueeze(-1)).squeeze(-1)
        slope=dot-inner
        chosen=slope.argmax(1)
        gap=(slope[ids,chosen]-(weights*slope).sum(1)).clamp_min(0)
        length=(gram[ids,chosen,chosen]-2*inner[ids,chosen]+(weights*inner).sum(1)).clamp_min(1.e-10)
        step=(gap/length).clamp(0,1)
        weights=weights*(1-step[:,None])
        weights[ids,chosen]+=step
    # Recompute the certificate in float64 using actual vertices, without relying on search arithmetic.
    # A vertex convex combination can be reconstructed in float64 to make the lower bound independent of fp32 rounding.
    normalized=weights.double()/weights.double().sum(1,keepdim=True)
    feasible=(normalized[:,None] @ vertex.double()).squeeze(1)
    err=target.double()-feasible
    f=err.square().mean(1)
    gap=(2*((vertex.double()-feasible[:,None])*err[:,None]).mean(2)).max(1).values.clamp_min(0)
    lower=(f-gap).clamp_min(0)
    quant_low=(lower.sqrt()-.5).clamp_min(0).square()
    hard=(vertex-target[:,None]).square().mean(2).min(1).values
    mixed=(feasible.round()-target).square().mean(1)
    achieved=torch.minimum(hard.double(),mixed)
    if (quant_low>achieved+1e-8).any():raise ValueError('Invalid RGB8 oracle certificate')
    return weights,hard,achieved,quant_low


def forward(model,batch,mask):
    v,nv,q,keys,residual,anchor=batch
    w=model(v,nv,q,keys,mask)
    output=(w[:,None]@candidates(anchor,residual)).squeeze(1).clamp(0,255)
    return output,w


def smoke():
    rng=torch.Generator().manual_seed(SEED)
    a=torch.randint(5,250,(19,192),generator=rng).float();truth=a.clone()
    another=(a+10).clamp(0,255);mid=(a+another)/2
    v=torch.stack((a,another),1)
    w,h,near,low=project(v,mid)
    torch.testing.assert_close(w[:,0],torch.full((19,),.5),atol=2e-6,rtol=0)
    torch.testing.assert_close(near,(mid.round()-mid).double().square().mean(1),atol=1e-9,rtol=0)
    for target in (truth,another):
        w,h,near,low=project(v,target);assert near.max()==0 and low.max()==0
    far=another+12
    _,_,near,low=project(v,far)
    torch.testing.assert_close(near,torch.full_like(near,144))
    torch.testing.assert_close(low,torch.full_like(low,11.5**2))
    save_json(ROOT/'smoke.json',dict(known_exact_interior=True,known_vertex=True,known_outside_segment=True,certified_rounding=True))


def register():
    files=(HERE/'exemplar_projection.py',ROOT/'protocol.txt',MEMORY/'registration.json',MEMORY/'gallery.npz')
    lock=dict(files={str(p.relative_to(HERE)):digest(p) for p in files},iterations=ITERATIONS,loss_weight=.30,
              historical_selection={arm:read(MEMORY/'fits'/arm/'done.json')['step'] for arm in ARMS})
    if (ROOT/'registration.json').exists() and read(ROOT/'registration.json')!=lock:raise ValueError('Projection protocol changed')
    save_json(ROOT/'registration.json',lock)


def reference(data,split):
    weights_path=ROOT/'train-allocations.npy'
    if split=='train' and weights_path.exists():return
    if split=='validation' and (ROOT/'oracle-gains.csv').exists():return
    if split=='train':
        tmp=ROOT/'train-allocations.partial.npy'
        allocations=np.lib.format.open_memmap(tmp,mode='w+',dtype='f4',shape=(len(data.f),K+1))
    records=[]
    for f,meta in enumerate(data.meta):
        base=f*data.count;end=base+data.count
        scores=[]
        for start in range(base,end,256):
            section=slice(start,min(start+256,end))
            anchor=torch.as_tensor(data.a[section].astype('f4'))
            residual=torch.as_tensor(data.gallery.data['residual'][data.neighbors[section]],dtype=torch.float32)
            target=torch.as_tensor(data.target[section].astype('f4'))
            w,h,near,low=project(candidates(anchor,residual),target)
            if split=='train':allocations[section]=w.numpy()
            else:
                scores.append(torch.stack(((anchor-target).double().square().mean(1),h.double(),near,low),1).numpy())
        if split=='validation':
            m=np.concatenate(scores).mean(0)
            records.append(dict(**meta,anchor_mse=m[0],hard_mse=m[1],achieved_mse=m[2],certified_lower_mse=m[3]))
    if split=='train':
        allocations.flush();tmp.replace(weights_path)
    else:
        write_rows(ROOT/'oracle-frames.csv',records)
        def risk(field):return {(r['family'],r['route'],r['frame']):r[field] for r in records}
        scores=[dict(prediction=name,**compare(risk('anchor_mse'),risk(name))) for name in ('hard_mse','achieved_mse','certified_lower_mse')]
        write_rows(ROOT/'oracle-gains.csv',scores)


@torch.inference_mode()
def score(model,arm,data,step,condition='native'):
    result=[]
    for f,meta in enumerate(data.meta):
        start=f*data.count;end=start+data.count
        errors=[]
        for pos in range(start,end,256):
            section=slice(pos,min(pos+256,end))
            target=torch.from_numpy(data.target[section].astype('f4'))
            if step==0:pred=torch.from_numpy(data.a[section].astype('f4'))
            else:
                batch=data.batch(section,condition)
                pred=forward(model,batch,flags(arm,len(target),condition))[0].round()
            errors.append((pred-target).square().double().flatten())
        result.append(dict(**meta,mse=torch.cat(errors).mean().item()))
    return result


def fit(regime,arm,tr,va,teacher):
    dest=ROOT/'fits'/regime/arm;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'done.json').exists():return
    rng=np.random.default_rng(SEED);drop=np.random.default_rng(SEED+50);torch.manual_seed(SEED)
    model=MemorySelector();optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=STEPS,eta_min=1e-5)
    path=dest/'resume.pt';start=0
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model']);optim.load_state_dict(state['optim']);scheduler.load_state_dict(state['schedule'])
        rng.bit_generator.state=state['rng'];drop.bit_generator.state=state['masks']
        best,history,start,trained=state['best'],state['history'],state['step'],state['trained']
    else:
        base=read(MEMORY/'fits'/arm/'history.json')[0]['mse'];best=(base,0);trained=(float('inf'),0)
        history=[dict(step=0,mse=base)];atomic_weights(dest/'best.pt',model.state_dict())
    for step in range(start+1,STEPS+1):
        ids=tr.draw(rng);batch=tr.batch(ids,'native')
        allowed=flags(arm,BATCH,'native')
        keep=torch.from_numpy(drop.random((BATCH,3))>=.05)
        target=torch.from_numpy(tr.target[ids].astype('f4'))
        pred,weights=forward(model,batch,allowed&keep)
        loss=(pred-target).square().mean()/100
        if regime=='distilled':
            active=(keep|~allowed).all(1)
            label=torch.from_numpy(teacher[ids])
            ce=-(label*weights.clamp_min(1e-12).log()).sum(1)
            loss=loss+.30*ce[active].mean()
        if not loss.isfinite():raise ValueError((regime,arm,step))
        optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2)
        optim.step();scheduler.step()
        if step in CHECKS:
            result=score(model,arm,va,step)
            value=va.mean([r['mse'] for r in result])
            history.append(dict(step=step,mse=value))
            if value<trained[0]:
                trained=(value,step);atomic_weights(dest/'best-trained.pt',model.state_dict())
            if value<best[0]:
                best=(value,step);atomic_weights(dest/'best.pt',model.state_dict())
                write_rows(dest/'selected-frames.csv',result)
            save_json(dest/'history.json',history)
            if step<STEPS:
                atomic_weights(path,dict(model=model.state_dict(),optim=optim.state_dict(),schedule=scheduler.state_dict(),rng=rng.bit_generator.state,
                    masks=drop.bit_generator.state,step=step,history=history,best=best,trained=trained))
            print(regime,arm,step,value,flush=True)
    if best[1]==0:
        write_rows(dest/'selected-frames.csv',score(model,arm,va,0))
    save_json(dest/'done.json',dict(step=best[1],selection_mse=best[0],trained_step=trained[1],trained_mse=trained[0],
              updates=STEPS,selector_parameters=sum(p.numel() for p in model.parameters())))
    path.unlink(missing_ok=True)


def evaluate(g):
    data=QuerySet('validation',g);reference(data,'validation')
    cache={}
    for regime in REGIMES:
        for arm in ARMS:
            dest=ROOT/'fits'/regime/arm;info=read(dest/'done.json')
            conditions=('native','no_commands','no_sensors','no_path','donor_commands') if arm=='full' else ('native',)
            for trained in ((False,True) if info['step']==0 else (False,)):
                name=regime+('-best-trained' if trained else '')
                step=info['trained_step' if trained else 'step']
                m=MemorySelector();m.load_state_dict(torch.load(dest/('best-trained.pt' if trained else 'best.pt'),map_location='cpu',weights_only=True));m.eval()
                for cond in conditions:
                    path=ROOT/'scores'/name/(arm+'-'+cond+'.csv')
                    if not path.exists():write_rows(path,score(m,arm,data,step,cond))
                    cache[name,arm,cond]={(r['family'],r['route'],r['frame']):float(r['mse']) for r in rows(path)}
    anchor={(r['family'],r['route'],r['frame']):float(r['anchor_mse']) for r in rows(ROOT/'oracle-frames.csv')}
    cache['anchor','rgb','native']=anchor
    pairs=[(('ordinary',arm,'native'),('distilled',arm,'native')) for arm in ARMS]
    for regime in REGIMES:
        pairs += [((regime,a,'native'),(regime,b,'native')) for a,b in PAIRS]
        pairs.append((('anchor','rgb','native'),(regime,'full','native')))
        for name in (regime,regime+'-best-trained'):
            if (name,'full','native') not in cache:continue
            for cond in ('no_commands','no_sensors','no_path','donor_commands'):
                pairs.append(((name,'full',cond),(name,'full','native')))
        for arm in ARMS:
            if (regime+'-best-trained',arm,'native') in cache:
                pairs.append(((regime,arm,'native'),(regime+'-best-trained',arm,'native')))
    write_rows(ROOT/'validation-gains.csv',[dict(before_recipe=a[0],before_arm=a[1],before_condition=a[2],
               after_recipe=b[0],after_arm=b[1],after_condition=b[2],**compare(cache[a],cache[b])) for a,b in pairs])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('stage',choices=('register','smoke','train','evaluate'));stage=p.parse_args().stage
    configure()
    if stage=='smoke':smoke()
    else:
        register()
        if stage in ('train','evaluate'):
            g=Gallery(MEMORY/'gallery.npz')
            if stage=='evaluate':evaluate(g)
            else:
                tr=QuerySet('train',g);va=QuerySet('historical',g);reference(tr,'train')
                teacher=np.load(ROOT/'train-allocations.npy',mmap_mode='r')
                for regime in REGIMES:
                    for arm in ARMS:fit(regime,arm,tr,va,teacher)
