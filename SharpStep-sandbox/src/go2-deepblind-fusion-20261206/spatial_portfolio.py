"""Bound spatial selection and convex combinations of five finished DeepBlind outputs on the same recorded RGB."""
import numpy as np
import torch

from choice_cache import ROOT as BANK, SEED
from choice_cohorts import mapping
from choice_train import load
from conditioned_candidates import ConditionedCandidates
from context_gate import ContextGate
from context_study import PairedSamples
from convergence_validation import compare, PAIRS
from data import read
from screen import configure
from selection import digest
from shutter_likelihood import Likelihood
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

ROOT=HERE/'shutter-selection'
DEST=ROOT/'spatial'


def register():
    findings=read(ROOT/'result.json')
    names=sorted(findings['oracle_counts'],key=lambda n:(-findings['oracle_counts'][n],n))[:5]
    scorefiles=read(ROOT/'roster.json')['methods']
    sources=[HERE/'spatial_portfolio.py',ROOT/'spatial-protocol.txt',ROOT/'source-hashes.json',ROOT/'result.json',
             BANK/'fits'/f'candidate_bank-rgb-{SEED}'/'best.pt',HERE/'context-selection/cache/validation/complete.json']
    for n in names:
        for a in ARMS:
            sources.extend(HERE/p for p in scorefiles[n][a][1:3])
    hashes={str(p.relative_to(HERE)):digest(p) for p in sources}
    reg=dict(models=names,source=hashes,reference=findings['historical_selection']['rgb'],arms=list(ARMS))
    path=DEST/'design.json'
    if path.exists() and read(path)!=reg:
        raise ValueError('Different model portfolio')
    if not path.exists():
        save_json(path,reg)
    return reg


def quality(outputs,target):
    # The portfolio consists of actual integer RGB8 outputs of the finished pipelines.
    error=(outputs-target[:,None]).square()
    b,k,c,h,w=outputs.shape
    scores={'mean':(outputs.mean(1).round()-target).double().square().mean((1,2,3)),
            'whole_image':error.double().mean((2,3,4)).amin(1)}
    for side in (24,8,1):
        block=error.reshape(b,k,c,h//side,side,w//side,side)
        scores['tile_'+str(side)]=block.double().mean((2,4,6)).amin(1).mean((1,2))
    lower,upper=outputs.amin(1),outputs.amax(1)
    scores['channel_range']=(target.clamp(min=lower,max=upper)-target).double().square().mean((1,2,3))
    order=['whole_image','tile_24','tile_8','tile_1','channel_range']
    for a,b in zip(order,order[1:]):
        if torch.any(scores[b]>scores[a]+1.e-10):
            raise ValueError(('Invalid nesting',a,b))
    return scores,error.double().mean((2,3,4))


def check():
    x=torch.zeros(1,2,3,24,24)
    x[:,1]=100
    truth=x[:,0].clone()
    truth[:,:,::2]=25
    truth[:,:,1::2]=75
    result,_=quality(x,truth)
    assert result['channel_range']==0 and result['mean']==625 and result['tile_1']==625
    assert result['whole_image']>result['tile_1']


def assess(data,reg,arm):
    path=DEST/(arm+'-frames.csv')
    if path.exists():
        return
    specs=read(ROOT/'roster.json')['methods']
    bank=load('candidate_bank','rgb')
    systems={}
    expected={}
    for name in reg['models']:
        repo,recipe=name.split('/')
        if repo=='context-selection':
            with torch.inference_mode():
                model=ContextGate().cuda().eval()
                model.load_state_dict(torch.load(HERE/specs[name][arm][2],weights_only=True))
        else:
            if repo=='conditioned-candidates':
                model=ConditionedCandidates(recipe)
            elif repo=='shutter-likelihood':
                model=Likelihood(recipe)
            else:
                raise ValueError(repo)
            model=model.cuda().eval()
            model.load_state_dict(torch.load(HERE/specs[name][arm][2],weights_only=True))
        systems[name]=model
        expected[name]=mapping([r for r in rows(HERE/specs[name][arm][1]) if r['condition']=='native'],'mse')
    results=[]
    with torch.inference_mode():
        for off in range(0,len(data.keys),3):
            ks=data.keys[off:off+3]
            packet,pair,target=data.batch([(*key,0,0) for key in ks],arm)
            # Original selector scores used the 3-channel cached tiled output with its original memory layout.
            tile=pair[:,:3].contiguous(memory_format=torch.channels_last)
            alternatives=bank(packet[0],tile)
            predictions=[]
            for name,m in systems.items():
                group=name.split('/')[0]
                auxiliary=alternatives if group=='conditioned-candidates' else pair if group=='context-selection' else tile
                predictions.append(m(packet,auxiliary).mul(255).round())
            scores,original=quality(torch.stack(predictions,1),target.mul(255).round())
            original=original.tolist()
            for i,r in enumerate(data.metadata(ks)):
                k=(r['family'],r['route'],str(r['frame']))
                for j,name in enumerate(systems):
                    np.testing.assert_allclose(original[i][j],expected[name][k],rtol=0,atol=1.e-8,
                                               err_msg=f'{arm} {name} {k}')
                results.append(dict(**r,**{tag:float(v[i]) for tag,v in scores.items()}))
    write_rows(path,results)


def summarize(reg):
    source={}
    for arm in ARMS:
        f=DEST/(arm+'-frames.csv')
        if not f.exists():
            continue
        rec=rows(f)
        for tag in ('whole_image','tile_24','tile_8','tile_1','channel_range','mean'):
            source[arm,tag]=mapping(rec,tag)
    specs=read(ROOT/'roster.json')['methods']
    ref=mapping([r for r in rows(HERE/specs[reg['reference']]['rgb'][1]) if r['condition']=='native'],'mse')
    out=[]
    for arm in ('rgb','full'):
        for tag in ('whole_image','mean','tile_24','tile_8','tile_1','channel_range'):
            if (arm,tag) in source:
                out.append(dict(base_arm='selected_rgb',arm=arm,method=tag,**compare(ref,source[arm,tag])))
    for a,b in PAIRS:
        if (a,'mean') in source and (b,'mean') in source:
            out.append(dict(base_arm=a,arm=b,method='compare_means',**compare(source[a,'mean'],source[b,'mean'])))
    if out:
        write_rows(DEST/'gains.csv',out)


def main():
    configure()
    check()
    reg=register()
    data=PairedSamples('validation')
    for arm in ('full','rgb','path','path_commands','path_sensors'):
        assess(data,reg,arm)
        summarize(reg)
        print(arm,'verified',flush=True)
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    main()

