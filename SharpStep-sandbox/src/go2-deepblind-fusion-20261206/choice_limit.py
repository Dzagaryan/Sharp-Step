"""Bound RGB8 error for the exact five learned sharp candidates, with and without shared tile weights."""
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
import torch

from choice_cache import ROOT, SEED
from choice_cohorts import EVENTS, mapping
from choice_train import Samples, load
from convergence_validation import compare
from data import read
from screen import configure
from selection import digest
from sharp_choices import TILE
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows

DEST=ROOT/'mixture-limit'
ITERATIONS=48
# RGB8 units. Covers float32 softmax normalization and five bounded products/sums.
EPS=0.0005


def blocks(values):
    b,k,c,h,w=values.shape
    return values.reshape(b,k,c,h//TILE,TILE,w//TILE,TILE).permute(0,3,5,1,4,6,2).reshape(-1,k,TILE*TILE*3)


def evaluate_tiles(vertices,target):
    v=vertices.double()
    y=target.double()
    centered=v-v[:,:1]
    signal=y-v[:,0]
    gram=(centered@centered.transpose(1,2))/y.shape[1]
    dot=(centered@signal.unsqueeze(-1)).squeeze(-1)/y.shape[1]
    weights=torch.zeros_like(dot)
    weights[:,0]=1.
    ids=torch.arange(len(weights),device=y.device)
    for _ in range(ITERATIONS):
        inner=(gram@weights.unsqueeze(-1)).squeeze(-1)
        slope=dot-inner
        chosen=slope.argmax(1)
        gap=(slope[ids,chosen]-(weights*slope).sum(1)).clamp_min(0)
        curvature=(gram[ids,chosen,chosen]-2*inner[ids,chosen]+(weights*inner).sum(1)).clamp_min(1.e-16)
        step=(gap/curvature).clamp(0,1)
        weights*=1-step[:,None]
        weights[ids,chosen]+=step
    weights/=weights.sum(1,keepdim=True)
    feasible=(weights[:,None]@v).squeeze(1)
    residual=y-feasible
    loss=residual.square().mean(1)
    gap=(2*((v-feasible[:,None])*residual[:,None]).mean(2)).amax(1).clamp_min(0)
    lower=(loss-gap-1.e-9).clamp_min(0)
    rounded_lower=(lower.sqrt()-.5-EPS).clamp_min(0).square()
    discrete=(v.round()-y[:,None]).square().mean(2)
    hard=discrete.amin(1)
    achieved=torch.minimum(hard,(feasible.round()-y).square().mean(1))
    # Best possible value along the continuous interval of colors in each channel.
    bottom,top=v.amin(1),v.amax(1)
    channel_floor=(y-y.clamp(min=bottom.round(),max=top.round())).square().mean(1)
    guarded_floor=(y-y.clamp(min=(bottom-EPS).round(),max=(top+EPS).round())).square().mean(1)
    certified=torch.maximum(rounded_lower,guarded_floor)
    pixels=v.reshape(len(v),v.shape[1],-1,3)
    truth=y.reshape(len(y),-1,3)
    best=(pixels.round()-truth[:,None]).square().mean(3).amin(1)
    for a,b in combinations(range(v.shape[1]),2):
        start=pixels[:,a]
        delta=pixels[:,b]-start
        alpha=(((truth-start)*delta).sum(2)/delta.square().sum(2).clamp_min(1.e-16)).clamp(0,1)
        mixed=(start+alpha[:,:,None]*delta).round()
        best=torch.minimum(best,(truth-mixed).square().mean(2))
    pixel_pair=best.mean(1)
    if (certified>achieved+1.e-8).any() or (guarded_floor>pixel_pair+1.e-8).any():
        raise ValueError('Oracle ordering violated')
    return dict(anchor_mse=discrete[:,0],single=hard,tile_mixture=achieved,tile_lower=certified,
                pixel_pair=pixel_pair,channel_optimum=channel_floor,channel_guarded=guarded_floor),gap


def independent(vertex,target):
    d=vertex-vertex[0]
    y=target-vertex[0]
    gram=d@d.T/len(y)
    dot=d@y/len(y)
    scale=max(1.,np.max(np.diag(gram)))
    k=len(vertex)
    result=minimize(lambda w:(w@gram@w-2*w@dot)/scale,np.full(k,1/k),
                    jac=lambda w:2*(gram@w-dot)/scale,method='SLSQP',bounds=[(0,1)]*k,
                    constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],
                    options=dict(ftol=1.e-13,maxiter=500))
    if not result.success:raise ValueError(result.message)
    w=result.x.clip(0,1)
    image=(w/w.sum())@vertex
    residual=target-image
    kkt=max(0.,2*((vertex-image)@residual/len(target)).max())
    return np.mean(residual**2),np.mean((target-image.round())**2),kkt


@torch.inference_mode()
def main():
    configure()
    files=(HERE/'choice_limit.py',DEST/'protocol.txt',ROOT/'anchor.json',ROOT/'registration.json',
           ROOT/'fits'/f'candidate_bank-rgb-{SEED}'/'best.pt')
    lock={str(p.relative_to(HERE)):digest(p) for p in files}
    if (DEST/'registration.json').is_file() and read(DEST/'registration.json')!=lock:
        raise ValueError('Mixture study registration changed')
    save_json(DEST/'registration.json',lock)
    data=Samples('validation')
    bank=load('candidate_bank','rgb')
    stored={(r['route'],int(r['frame'])):r for r in rows(ROOT/'validation/full.csv') if r['condition']=='native'}
    records=[];checks=[];seen=set()
    for start in range(0,len(data.keys),3):
        keys=data.keys[start:start+3]
        (image,*_),anchor,sharp=data.batch([(*key,0,0) for key in keys],'rgb')
        # Match the bank's working convention: floats in [0,1], just one final RGB8 rounding.
        candidates=blocks(bank(image,anchor).double()*255)
        target=blocks(sharp[:,None].mul(255).round())[:,0]
        scores,gaps=evaluate_tiles(candidates,target)
        n=len(target)//len(keys)
        frame_values={name:score.reshape(len(keys),n).mean(1).tolist() for name,score in scores.items()}
        for i,meta in enumerate(data.metadata(keys)):
            r=dict(**meta,**{name:values[i] for name,values in frame_values.items()})
            saved=stored[r['route'],int(r['frame'])]
            for name,base in [('single','best_single_tile_mse'),('anchor_mse','anchor_mse')]:
                if abs(r[name]-float(saved[base]))>.002:raise ValueError((r['route'],r['frame'],name,r[name],saved[base]))
            records.append(r)
            if r['route'] in seen:continue
            seen.add(r['route'])
            for tile in (0,n//2,n-1):
                ix=i*n+tile
                v=candidates[ix].double().cpu().numpy();y=target[ix].double().cpu().numpy()
                opt,feasible,kkt=independent(v,y)
                if kkt>.003 or float(scores['tile_lower'][ix])>feasible+1.e-8:
                    raise ValueError(('independent optimizer',meta,tile,kkt))
                checks.append(dict(**meta,tile=tile,float_optimum=opt,independent_feasible_rgb8=feasible,
                                   kkt_gap=kkt,shared_weight_lower=float(scores['tile_lower'][ix]),fw_gap=float(gaps[ix])))
        if start%90==0:print(start+len(keys),len(data.keys),flush=True)
    if len(records)!=len(stored) or len(checks)!=3*len(seen):raise ValueError('Incomplete frames or independent checks')
    write_rows(DEST/'frames.csv',records)
    write_rows(DEST/'independent-checks.csv',checks)
    labels={(r['route'],int(r['frame'])):r for r in rows(HERE/'groups/maneuvers-development.csv')}
    gains=[]
    for cohort in ('strong',*EVENTS):
        selected=[r for r in records if int(labels[r['route'],int(r['frame'])][cohort])]
        for name in ('single','tile_mixture','tile_lower','pixel_pair','channel_optimum','channel_guarded'):
            gains.append(dict(cohort=cohort,estimate=name,routes=len({r['route'] for r in selected}),
                              **compare(mapping(selected,'anchor_mse'),mapping(selected,name))))
    write_rows(DEST/'gains.csv',gains)


if __name__=='__main__':main()
