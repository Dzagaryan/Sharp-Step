"""Fit the context selector for each direct input set with family-balanced squared colour error."""
import time
import numpy as np
import torch

from campaign_models import folder
from choice_cache import ANCHOR, SEED
from choice_cohorts import mapping
from choice_train import avg
from context_cache import ContextData, ROOT
from context_gate import ContextGate, GROUPS, blend, features, inner
from convergence_validation import compare, PAIRS
from detail_study import measure, MODES
from latent_study import baseline
from screen import atomic_torch, configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows
from data import read

RECIPE='context_gate'
PENALTIES=(0.,.0001,.001,.01,.1)


class PairedSamples(ContextData):
    def batch(self,picks,arm,side=None,dropout=None,device='cuda'):
        if side or any(x or y for _,_,x,y in picks):
            raise ValueError('Context selection operates on complete frames')
        packet,tiled,target=super().batch(picks,arm,side,dropout,device)
        native=self.restored([(i,j) for i,j,_,_ in picks])
        return packet,torch.cat((tiled,native),dim=1),target


def register():
    files=(HERE/'context_gate.py', HERE/'context_study.py', ROOT/'training.txt', ROOT/'cache-design.json',
           HERE/'exposure_operator.py', HERE/'edge-profile/combined/validation/donors.csv')
    design={str(f.relative_to(HERE)):digest(f) for f in files}
    path=ROOT/'training-design.json'
    if path.exists() and read(path)!=design:
        raise ValueError('Changed context selector or cohort')
    save_json(path,design)


def gram(data):
    dimension=len(GROUPS)
    stats=torch.zeros((dimension,dimension+1),dtype=torch.float64,device='cuda')
    for off in range(0,len(data.keys),3):
        keys=data.keys[off:off+3]
        packet,pair,target=data.batch([(*k,0,0) for k in keys],'full')
        tiled,native=pair.chunk(2,dim=1)
        delta=native-tiled
        energy=inner(delta,delta)
        alignment=inner(target-tiled,delta)
        design=features(packet,pair)
        if design.shape[1]!=dimension:
            raise ValueError('Unexpected number of selector inputs')
        family=design.new_tensor([len(data.by_family[r['family']]) for r in data.metadata(keys)])
        scale=1/(family[:,None,None,None]*energy.shape[2]*energy.shape[3]*len(data.families))
        flat=design.permute(0,2,3,1).reshape(-1,dimension).double()
        weighted=(energy*scale).flatten().double()
        rhs=(alignment*scale).flatten().double()
        stats[:,:-1]+=flat.T@(flat*weighted[:,None])
        stats[:,-1]+=flat.T@rhs
    result=stats.cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite training equations')
    return result


def fit(stats,data,arm):
    dest=ROOT/'fits'/f'{RECIPE}-{arm}-{SEED}'
    if (dest/'done.json').is_file():
        return
    groups=np.array(GROUPS)
    path,cmd,sensor=ARMS[arm]
    allowed=np.array([True,path,sensor,cmd])[groups]
    active=groups[allowed]
    presence=np.where(active==0,1.,.95)
    joint=np.where(active[:,None]==active[None,:],presence[:,None],presence[:,None]*presence[None,:])
    square=stats[:,:-1][np.ix_(allowed,allowed)]*joint
    cov=stats[allowed,-1]*presence
    model=ContextGate().cuda()
    curve=[]
    best=None
    for price in PENALTIES:
        coef=np.zeros(len(GROUPS),'f4')
        if price:
            coef[allowed]=np.linalg.solve(square+price*np.diag(np.maximum(square.diagonal(),1.e-12)),cov)
        model.coef.copy_(torch.from_numpy(coef))
        rec=measure(data,baseline,model,arm,1)
        mse=avg(rec)
        write_rows(dest/f'penalty-{price}.csv',rec)
        curve.append(dict(penalty=price,val_mse=mse))
        if best is None or mse<best[0]:
            best=mse,price
            atomic_torch(dest/'best.pt',model.state_dict())
            write_rows(dest/'validation.csv',rec)
    base=read(folder(ANCHOR,'rgb',SEED)/'done.json')['parameters']
    save_json(dest/'done.json',dict(architecture=RECIPE,arm=arm,seed=SEED,best=best[0],penalty=best[1],
              best_step=int(best[1]>0),parameters=base+len(GROUPS),trainable_parameters=len(GROUPS),history=curve))
    print(arm,'selected',best,flush=True)


def donor_check(data,model):
    ref={(r['route'],int(r['frame'])):(r['donor_route'],int(r['donor_frame']))
         for r in rows(HERE/'edge-profile/combined/validation/donors.csv')}
    lookup={(r['route'],int(r['frame'])):k for k,r in zip(data.keys,data.metadata(data.keys),strict=True)}
    out=[]
    for off in range(0,len(data.keys),3):
        keys=data.keys[off:off+3]
        packet,pair,target=data.batch([(*k,0,0) for k in keys],'full')
        meta=data.metadata(keys)
        other=[lookup[ref[r['route'],int(r['frame'])]] for r in meta]
        maps=torch.as_tensor(np.stack([np.stack((data.data.paths[i][j],data.data.rotation[i][j])) for i,j in other]),device='cuda')
        prediction=model((*packet[:2],maps,*packet[3:]),pair)
        mse=(prediction.mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3))
        out.extend(dict(**r,condition='donor_path',mse=e) for r,e in zip(meta,mse.tolist(),strict=True))
    return out


def diagnostic(data,constant):
    rec=[]
    for offset in range(0,len(data.keys),3):
        keys=data.keys[offset:offset+3]
        _,pair,target=data.batch([(*k,0,0) for k in keys],'rgb')
        tile,native=pair.chunk(2,dim=1)
        direction=native-tile
        energy=inner(direction,direction)
        exact=inner(target-tile,direction)/energy.clamp_min(1.e-16)
        for tag,out in [('tiled',tile),('native',native),('constant',blend(pair,torch.full_like(exact,constant))),
                        ('target_per_tile',blend(pair,exact))]:
            vals=(out.mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3)).tolist()
            rec.extend(dict(**r,condition=tag,mse=m) for r,m in zip(data.metadata(keys),vals,strict=True))
    dest=ROOT/'diagnostic'/data.split
    write_rows(dest/'frames.csv',rec)
    scores={tag:mapping([r for r in rec if r['condition']==tag],'mse') for tag in {r['condition'] for r in rec}}
    write_rows(dest/'gains.csv',[dict(before=b,after=a,**compare(scores[b],scores[a])) for b,a in
                              [('tiled','native'),('tiled','constant'),('constant','target_per_tile')]])


@torch.inference_mode()
def main():
    configure()
    while not (ROOT/'cache/validation/complete.json').exists():
        time.sleep(10)
    register()
    train,historical,dev=(PairedSamples(split) for split in ('train','historical','validation'))
    stat=ROOT/'training-moments.npy'
    if not stat.is_file():
        temp=stat.with_suffix('.partial.npy')
        np.save(temp,gram(train))
        temp.replace(stat)
    stats=np.load(stat)
    constant=float(np.clip(stats[0,-1]/stats[0,0],0,1))
    save_json(ROOT/'constant.json',dict(alpha=constant,frames=len(train.keys),families=len(train.families)))
    scores={}
    for dataset in (historical,dev):
        if not (ROOT/'diagnostic'/dataset.split/'gains.csv').is_file():
            diagnostic(dataset,constant)
    for arm in ARMS:
        fit(stats,historical,arm)
        path=ROOT/'scores'/RECIPE/(arm+'.csv')
        if not path.is_file():
            model=ContextGate().cuda().eval()
            model.load_state_dict(torch.load(ROOT/'fits'/f'{RECIPE}-{arm}-{SEED}'/'best.pt',weights_only=True))
            rec=measure(dev,baseline,model,arm,1,MODES if arm=='full' else ('native',))
            if arm=='full':
                rec.extend(donor_check(dev,model))
            write_rows(path,rec)
        rec=rows(path)
        for tag in {r['condition'] for r in rec}:
            scores[arm if tag=='native' else tag]=mapping([r for r in rec if r['condition']==tag],'mse')
    pairs=[*PAIRS,('path','path_sensors'),*((m,'full') for m in (*MODES[1:],'donor_path'))]
    write_rows(ROOT/'validation-gains.csv',[dict(before=b,after=a,**compare(scores[b],scores[a])) for b,a in pairs])
    from luminance_groups import run
    run(ROOT,RECIPE,ROOT/'event-contrasts.csv')
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    main()
