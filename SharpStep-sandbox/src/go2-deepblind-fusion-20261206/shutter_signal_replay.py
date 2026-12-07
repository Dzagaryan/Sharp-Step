"""Cross correct and donor controller and trajectory inputs, while retaining actual sensor history and RGB."""
import time
import numpy as np
import torch

from calibrated_exposure import CalibratedExposure, RECIPES as CALIBRATED
from choice_cache import SEED
from choice_cohorts import mapping
from choice_train import Samples, get_donors
from convergence_validation import compare
from data import read
from detail_audit import counterfactuals
from direct_controller_replay import SOURCES
from local_shutter import LocalShutter, PROGRAMS
from screen import configure
from selection import digest
from shutter_likelihood import Likelihood, RECIPES as LIKELIHOOD
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows

ROOT=HERE/'shutter-signal-replay'
SETS=[('local-shutter',LocalShutter,PROGRAMS),('shutter-likelihood',Likelihood,LIKELIHOOD),
      ('calibrated-exposure',CalibratedExposure,CALIBRATED)]
CHANGES=(*SOURCES,'late_plan','donor_commands','donor_path','both_separately_matched','paired_path','paired_both')


def register(folder,name):
    f=HERE/folder
    paths=[HERE/'shutter_signal_replay.py',ROOT/'protocol.txt',HERE/'detail_audit.py',HERE/'choice_train.py',
           HERE/'groups/maneuvers-development.csv',f/'design.json',
           f/'fits'/f'{name}-full-{SEED}'/'best.pt',f/'scores'/name/'full.csv']
    lock={str(p.relative_to(HERE)):digest(p) for p in paths}
    dest=ROOT/name/'registration.json'
    if dest.exists() and read(dest)!=lock:
        raise ValueError('Different weights or cohort in intervention')
    save_json(dest,lock)


def assess(data,folder,factory,name,late,path_donors,cmd_donors):
    dest=ROOT/name/'frames.csv'
    if dest.is_file():
        return
    f=HERE/folder
    m=factory(name).cuda().eval()
    m.load_state_dict(torch.load(f/'fits'/f'{name}-full-{SEED}'/'best.pt',weights_only=True))
    expected={(r['route'],int(r['frame']),r['condition']):float(r['mse'])
              for r in rows(f/'scores'/name/'full.csv') if r['condition'] in ('native','donor_commands')}
    all_records=[]
    with torch.inference_mode():
        for off in range(0,len(data.keys),3):
            ks=data.keys[off:off+3]
            packet,anchor,target=data.batch([(*key,0,0) for key in ks],'full')
            x,origin,path,sensors,c=packet
            def load_paths(donors):
                return torch.as_tensor(np.asarray([[data.data.paths[i][j],data.data.rotation[i][j]] for i,j in donors]),device=x.device)
            cmd_keys=[cmd_donors[k] for k in ks]
            path_keys=[path_donors[k] for k in ks]
            cc=torch.as_tensor(np.asarray([data.data.commands[i][j] for i,j in cmd_keys]),device=x.device)
            pp=load_paths(cmd_keys)
            nearest=load_paths(path_keys)
            delayed=torch.as_tensor(np.asarray([late[i][j] for i,j in ks]),device=c.device)
            torch.testing.assert_close(c[:,:,:17],delayed[:,:,:17],rtol=0,atol=0)
            choices={'native':(path,c),'late_plan':(path,delayed),'donor_commands':(path,cc),
                     'donor_path':(nearest,c),'both_separately_matched':(nearest,cc),
                     'paired_path':(pp,c),'paired_both':(pp,cc)}
            for tag,sl in SOURCES.items():
                masked=c.clone()
                masked[:,:,sl]=0
                choices[tag]=(path,masked)
            rec=data.metadata(ks)
            for original,dc,dp in zip(rec,data.metadata(cmd_keys),data.metadata(path_keys),strict=True):
                if original['family'] in (dc['family'],dp['family']):
                    raise ValueError('Donor from same family')
                original.update(cmd_donor_route=dc['route'],cmd_donor_frame=dc['frame'],
                                path_donor_route=dp['route'],path_donor_frame=dp['frame'])
            for tag,(motion,control) in choices.items():
                pred=m((x,origin,motion,sensors,control),anchor)
                mse=(pred.mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3))
                same=(motion==path).flatten(1).all(1)&(control==c).flatten(1).all(1)
                for r,e,s in zip(rec,mse.tolist(),same.tolist(),strict=True):
                    r[tag]=e
                    if tag!='native':
                        r[tag+'_input_changed']=int(not s)
                    if tag in ('native','donor_commands'):
                        np.testing.assert_allclose(e,expected[r['route'],r['frame'],tag],rtol=0,atol=1.e-8)
            all_records.extend(rec)
    write_rows(dest,all_records)


def summarize(name):
    rec=rows(ROOT/name/'frames.csv')
    labels={(r['route'],r['frame']):r for r in rows(HERE/'groups/maneuvers-development.csv')}
    gains=[]
    interaction=[]
    for group in ('strong','cmd_response','cmd_near_contact','plan_changed_by_delay'):
        selected=[r for r in rec if int(r['late_plan_input_changed'] if group=='plan_changed_by_delay'
                                      else labels[r['route'],r['frame']][group])]
        for tag in (('late_plan',) if group=='plan_changed_by_delay' else CHANGES):
            effect=compare(mapping(selected,tag),mapping(selected,'native'))
            gains.append(dict(model=name,group=group,intervention=tag,routes=len({r['route'] for r in selected}),
                         frames_changed=sum(int(r[tag+'_input_changed']) for r in selected),**effect))
        if group=='plan_changed_by_delay':
            continue
        families=sorted({r['family'] for r in selected})
        # Both correctness effects use the same denominator. Positive interaction
        # means the correct command is more useful with the correct camera path.
        fields=('native','donor_commands','paired_path','paired_both')
        a=np.array([[np.mean([float(r[k]) for r in selected if r['family']==fam]) for k in fields] for fam in families])
        def diff(v):
            return 100*((v[...,1]-v[...,0])-(v[...,3]-v[...,2]))/v[...,0]
        draws=np.random.default_rng(126206).integers(len(a),size=(20000,len(a)))
        lo,hi=np.quantile(diff(a[draws].mean(1)),(.025,.975))
        interaction.append(dict(model=name,group=group,frames=len(selected),families=len(a),
                           extra_command_effect_pp=diff(a.mean(0)),low_pp=lo,high_pp=hi))
    write_rows(ROOT/name/'gains.csv',gains)
    write_rows(ROOT/name/'interaction.csv',interaction)


def main():
    configure()
    data=Samples('validation')
    late,path_donors=counterfactuals(data)
    cmd_donors=get_donors(data)
    pending=[(folder,cls,name) for folder,cls,names in SETS for name in names]
    while pending:
        for folder,cls,name in list(pending):
            if not (HERE/folder/'scores'/name/'full.csv').is_file():
                continue
            register(folder,name)
            if not (ROOT/name/'interaction.csv').is_file():
                assess(data,folder,cls,name,late,path_donors,cmd_donors)
                summarize(name)
            print(name,'checked',flush=True)
            pending.remove((folder,cls,name))
        if pending:
            time.sleep(20)
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    main()

