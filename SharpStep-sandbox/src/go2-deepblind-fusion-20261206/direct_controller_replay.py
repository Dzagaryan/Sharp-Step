"""Test body speed, joint targets and timely turn plans on the same weights and registered validation frames."""
import time
import numpy as np
import torch

from context_cache import ROOT as CONTEXT
from context_gate import ContextGate
from context_study import PairedSamples
from convergence_validation import compare
from choice_cache import SEED
from choice_cohorts import mapping
from detail_audit import counterfactuals
from edge_profile_cache import ProfileData, ROOT as EDGE
from edge_profiles import EdgeProfile, RECIPES
from nested_edge_model import NestedData, NestedEdge
from nested_edge_study import ROOT as NESTED
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE,save_json,write_rows
from data import read

ROOT=HERE/'direct-controller-replay'
SOURCES={'body':slice(0,4),'joint_targets':slice(4,17),'plan':slice(17,21)}


def register(root,name):
    files=(HERE/'direct_controller_replay.py',ROOT/'protocol.txt',HERE/'detail_audit.py',HERE/'groups/thresholds.json',
           HERE/'groups/maneuvers-development.csv',root/'fits'/f'{name}-full-{SEED}'/'best.pt',root/'scores'/name/'full.csv')
    design={str(p.relative_to(HERE)):digest(p) for p in files}
    out=ROOT/name/'registration.json'
    if out.exists() and read(out)!=design:
        raise ValueError('Direct-source study registration changed')
    save_json(out,design)


def score(root,name,data):
    register(root,name)
    dest=ROOT/name/'frames.csv'
    if dest.exists():
        return
    delayed,_=counterfactuals(data)
    with torch.inference_mode(name=='context_gate'):
        model=(ContextGate() if name=='context_gate' else NestedEdge() if name=='nested_edge' else EdgeProfile(name)).cuda().eval()
        model.load_state_dict(torch.load(root/'fits'/f'{name}-full-{SEED}'/'best.pt',weights_only=True))
    expected={(r['route'],int(r['frame'])):float(r['mse']) for r in rows(root/'scores'/name/'full.csv') if r['condition']=='native'}
    records=[]
    with torch.inference_mode():
        for off in range(0,len(data.keys),3):
            keys=data.keys[off:off+3]
            picks=[(*k,0,0) for k in keys]
            packet,pair,target=data.batch(picks,'full')
            image,origin,path,sensors,cmd=packet
            geometries=None if name=='context_gate' else data.profiles(picks,['path']*len(keys))
            different={key:cmd.clone() for key in SOURCES}
            for key,channels in SOURCES.items():
                different[key][:,:,channels]=0
            late=torch.as_tensor(np.asarray([delayed[i][j] for i,j in keys]),device=cmd.device)
            torch.testing.assert_close(cmd[:,:,:17],late[:,:,:17],rtol=0,atol=0)
            different.update(late_plan=late,native=cmd)
            rec=data.metadata(keys)
            for source,control in different.items():
                args=(image,origin,path,sensors,control)
                out=model(args,pair) if name=='context_gate' else model.decode(args,pair,geometries)
                changed=(cmd!=control).flatten(1).any(1).int().tolist()
                mse=(out.mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3))
                for r,e,change in zip(rec,mse.tolist(),changed,strict=True):
                    r[source]=e
                    if source=='native':
                        np.testing.assert_allclose(e,expected[r['route'],r['frame']],atol=1.e-8,rtol=0)
                    else:
                        r[source+'_input_changed']=change
            records.extend(rec)
    write_rows(dest,records)


def summarize(name):
    rec=rows(ROOT/name/'frames.csv')
    labels={(r['route'],r['frame']):r for r in rows(HERE/'groups/maneuvers-development.csv')}
    out=[]
    for group in ('strong','cmd_response','cmd_near_contact','plan_changed_by_delay'):
        group_data=[r for r in rec if int(r['late_plan_input_changed'] if group=='plan_changed_by_delay' else
                                          labels[r['route'],r['frame']][group])]
        for source in (*SOURCES,'late_plan'):
            if group=='plan_changed_by_delay' and source!='late_plan':
                continue
            if not group_data:
                continue
            c=compare(mapping(group_data,source),mapping(group_data,'native'))
            if c['families']<2:
                c.update(low='',high='')
            changed=sum(int(r[source+'_input_changed']) for r in group_data)
            out.append(dict(model=name,group=group,intervention=source,routes=len({r['route'] for r in group_data}),
                            frames_with_changed_input=changed,frames_with_identical_input=len(group_data)-changed,**c))
    write_rows(ROOT/name/'gains.csv',out)
    print(name,len(rec),flush=True)


if __name__=='__main__':
    configure()
    for root,name,cls in [(EDGE,RECIPES[0],ProfileData),(NESTED,'nested_edge',NestedData),
                          (EDGE,RECIPES[1],ProfileData),(CONTEXT,'context_gate',PairedSamples)]:
        while not (root/'scores'/name/'full.csv').is_file():
            time.sleep(10)
        if not (ROOT/name/'gains.csv').is_file():
            score(root,name,cls('validation'))
            summarize(name)
    from followup_jobs import publish
    publish()
