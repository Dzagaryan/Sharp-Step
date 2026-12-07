"""Evaluate learned data fidelity with a global control and a spatially misaligned weight intervention."""
import argparse
import time
import torch

from choice_cache import ROOT as BANK, SEED
from choice_cohorts import mapping
from choice_train import Samples
from convergence_validation import compare, PAIRS
from data import read
from detail_study import measure, MODES
from latent_study import baseline
from local_shutter import expand, FINE
from matched_shutter_training import fit
from screen import configure
from selection import digest
from shutter_likelihood import Likelihood, RECIPES, estimate, shift_inside_tiles
from shutter_visibility import rows
from study_data import HERE, ARMS, save_json, write_rows

ROOT=HERE/'shutter-likelihood'


def verify():
    torch.manual_seed(SEED)
    b,h,w=2,24,48
    fields=.1*torch.randn(b,9,h,w,dtype=torch.float64)
    ref=torch.tensor([.7,-.1,-.45],dtype=fields.dtype)[None,:,None,None].expand(b,-1,h//FINE,w//FINE)
    res=(fields.reshape(b,3,3,h,w)*expand(ref,FINE)[:,:,None]).sum(1)
    weights=.05+torch.rand(b,3,h,w,dtype=fields.dtype)
    recovered=estimate(res,fields,weights,torch.zeros_like(ref),torch.full_like(ref[:,:1],1.e-14))
    torch.testing.assert_close(recovered,ref,rtol=0,atol=1.e-9)
    torch.testing.assert_close(shift_inside_tiles(shift_inside_tiles(weights)),weights,rtol=0,atol=0)
    observed=torch.rand(b,3,h,w)
    anchor=observed.roll(3,dims=-1)
    sensors=torch.randn(b,10,50,requires_grad=True)
    commands=torch.randn(b,10,21,requires_grad=True)
    maps=torch.eye(3).repeat(b,2,9,1,1)
    maps[:,:,:,1,2]=torch.linspace(-2,3,9)
    packet=(observed,torch.zeros(b,2),maps,sensors,commands)
    m=Likelihood(RECIPES[1])
    for recipe in RECIPES:
        torch.testing.assert_close(m.restore(packet,anchor,recipe),anchor,rtol=0,atol=0)
    with torch.no_grad():
        m.parameters_map[-1].weight.normal_(std=.2)
        m.precision[-2].weight.normal_(std=.4)
    spatial=m(packet,anchor)
    grads=torch.autograd.grad(spatial.square().mean(),(sensors,commands,m.precision[-2].weight))
    norms=[float(g.norm()) for g in grads]
    diffs={rule:float((m.restore(packet,anchor,rule)-spatial).detach().abs().max())
           for rule in ('precision_global','shifted','uniform')}
    if not all(0 < n < float('inf') for n in [*norms,*diffs.values()]):
        raise ValueError((norms,diffs))
    return dict(synthetic_solve_max_error=float((recovered-ref).abs().max()),equal_initial_rgb=True,
                trainable_parameters=sum(p.numel() for p in m.parameters()),gradient_norms=norms,max_changes=diffs)


def register():
    deps=(HERE/'shutter_likelihood.py', HERE/'shutter_likelihood_study.py', HERE/'matched_shutter_training.py',
          HERE/'local_shutter.py', HERE/'local-shutter/design.json', ROOT/'protocol.txt', BANK/'anchor.json',
          HERE/'frame_adaptation.py', HERE/'detail_study.py', HERE/'choice_train.py',
          HERE/'local-shutter/scores/local_independent/full.csv')
    lock={str(p.relative_to(HERE)):digest(p) for p in deps}
    dest=ROOT/'design.json'
    if dest.exists():
        if read(dest)!=lock:
            raise ValueError('Different likelihood experiment')
    else:
        save_json(dest,lock)


def assess(data,recipe,arm):
    dest=ROOT/'scores'/recipe/(arm+'.csv')
    if dest.is_file():
        return
    m=Likelihood(recipe).cuda().eval()
    m.load_state_dict(torch.load(ROOT/'fits'/f'{recipe}-{arm}-{SEED}'/'best.pt',weights_only=True))
    scores=measure(data,baseline,m,arm,1,MODES if arm=='full' else ('native',))
    if arm in ('rgb','full'):
        rules=['uniform']
        if recipe=='precision_spatial':
            rules+=['shifted','precision_global']
        for rule in rules:
            extra=measure(data,baseline,lambda p,a:m.restore(p,a,rule),arm,1)
            scores.extend(dict(r,condition=rule) for r in extra)
    write_rows(dest,scores)


def summarize():
    source={}
    for recipe in RECIPES:
        for arm in ARMS:
            dest=ROOT/'scores'/recipe/(arm+'.csv')
            if not dest.is_file():
                continue
            rec=rows(dest)
            for tag in {r['condition'] for r in rec}:
                source[recipe,arm,tag]=mapping([r for r in rec if r['condition']==tag],'mse')
    output=[]
    def add(before,after):
        if before in source and after in source:
            output.append(dict(before_model=before[0],after_model=after[0],before=before[1],after=after[1],
                        before_condition=before[2],after_condition=after[2],**compare(source[before],source[after])))
    for recipe in RECIPES:
        for before,after in (*PAIRS,('path','path_sensors')):
            add((recipe,before,'native'),(recipe,after,'native'))
        for condition in MODES[1:]:
            add((recipe,'full',condition),(recipe,'full','native'))
        for arm in ('rgb','full'):
            for tag in ('uniform','shifted','precision_global'):
                add((recipe,arm,tag),(recipe,arm,'native'))
    for arm in ARMS:
        add((RECIPES[0],arm,'native'),(RECIPES[1],arm,'native'))
    if output:
        write_rows(ROOT/'validation-gains.csv',output)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','train','audit'])
    action=parser.parse_args().action
    configure()
    if action=='prepare':
        register()
        save_json(ROOT/'synthetic.json',verify())
        return
    if not (ROOT/'synthetic.json').exists():
        raise ValueError('Run prepare first')
    register()
    data=Samples('validation')
    from followup_jobs import publish
    if action=='train':
        from luminance_groups import run
        train,val=Samples('train'),Samples('historical')
        for recipe in RECIPES:
            for arm in ARMS:
                fit(train,val,recipe,arm,ROOT,Likelihood)
                assess(data,recipe,arm)
                summarize()
            run(ROOT,recipe,ROOT/'events'/(recipe+'.csv'))
            publish()
    else:
        from candidate_quality import audit
        from shutter_likelihood_restore import LikelihoodRestorer
        for recipe in RECIPES:
            while not (ROOT/'events'/(recipe+'.csv')).exists():
                time.sleep(20)
            audit(data,recipe,ROOT,LikelihoodRestorer,inference_weights=False)
            publish()


if __name__=='__main__':
    main()

