"""Verify packet-to-RGB operation and measure direct controller sources of each detail-mixture candidate."""
import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter,sleep
import numpy as np
import torch

from choice_cache import SEED
from choice_cohorts import EVENTS,mapping
from choice_quality import montage,rgb
from choice_train import Samples,load
from coldstart import padded
from convergence_validation import compare
from data import command_history,read
from detail_mixture import RECIPES
from detail_restore import DetailRestorer
from detail_study import ROOT
from evaluate_study import metrics
from screen import configure
from shutter_visibility import rows
from study_data import ARMS,HERE,PREVIOUS,save_json,write_rows


def counterfactuals(data):
    with np.load(PREVIOUS.parent/'go2-deblur-multimodal-20261204/normalization.npz') as z:
        mean=z['cm'].reshape(1,10,21);std=z['cd'].reshape(1,10,21)
    delayed={};strength=[];families=[]
    rays=np.array([(x,y,1.) for y in np.linspace(0,215,7) for x in np.linspace(0,383,9)]).T
    for i,j in data.keys:
        r=data.data.routes[i]
        if i not in delayed:
            rec=padded(r.r);event=deepcopy(rec.event);event['sim_s']+=.25
            t=(np.arange(len(r.c))+.5)/30+.01
            np.testing.assert_array_equal(command_history(rec.z,t,rec.event),r.c)
            late=command_history(rec.z,t,event)
            np.testing.assert_array_equal(late[:,:,:17],r.c[:,:,:17])
            delayed[i]=np.clip((late-mean)/std,-8,8).astype('f4')
        xy=data.data.paths[i][j]@rays
        path=xy[:,:2]/xy[:,2:]
        strength.append(np.linalg.norm(np.diff(path,axis=0),axis=1).sum(0).mean())
        families.append(r.r['family'])
    strength=np.asarray(strength);families=np.asarray(families)
    donors={}
    for n,key in enumerate(data.keys):
        diff=np.abs(strength-strength[n]);diff[families==families[n]]=np.inf
        donors[key]=data.keys[int(np.argmin(diff))]
    return delayed,donors


@torch.inference_mode()
def audit(data,recipe,delayed,donors):
    out=ROOT/'audit'/recipe
    if (out/'quality.csv').is_file():return
    out.mkdir(parents=True,exist_ok=True)
    first=min(data.keys,key=lambda k:(data.data.routes[k[0]].r['key'],data.data.routes[k[0]].r['ids'][k[1]]))
    sample={};checks=[];summary=[];trials=9
    extra_modes=('late_plan','donor_path','no_body','no_joint_targets','no_plan')
    effects=[]
    for arm in ARMS:
        model=DetailRestorer(recipe,arm)
        fitted=read(ROOT/'fits'/f'{recipe}-{arm}-{SEED}'/'done.json')
        archival={(r['route'],int(r['frame'])):float(r['mse']) for r in rows(ROOT/'scores'/recipe/(arm+'.csv')) if r['condition']=='native'}
        records=[];changes=[]
        for start in range(0,len(data.keys),3):
            keys=data.keys[start:start+3]
            packet,anchor,target=data.batch([(*key,0,0) for key in keys],arm)
            image,xy,motion,s,c=packet
            bank=model.bank(image,anchor) if model.step else None
            prediction=model.model(packet,bank) if model.step else anchor
            mse,psnr,ssim=metrics(prediction,target,True)
            metas=data.metadata(keys)
            for n,(key,meta) in enumerate(zip(keys,metas,strict=True)):
                np.testing.assert_allclose(mse[n],archival[meta['route'],meta['frame']],rtol=0,atol=1.e-8)
                records.append(dict(**meta,mse=mse[n],psnr=psnr[n],ssim=ssim[n]))
                if key==first:
                    sample.update(raw=rgb(image[n]),target=rgb(target[n]),anchor=rgb(anchor[n]));sample[arm]=rgb(prediction[n])
                if key in (first,data.keys[len(data.keys)//2],data.keys[-1]):
                    i,j=key;r=data.data.routes[i];motion_file=Path(r.r['motion']);rec=model.open(motion_file,motion_file.parents[1]/'wire.json')
                    live_packet=model.prepare(r.x[j],rec,(j+.5)/30)
                    for actual,orig in zip(live_packet,packet,strict=True):torch.testing.assert_close(actual,orig[n:n+1],rtol=0,atol=2.e-5)
                    live=model(r.x[j],rec,(j+.5)/30)
                    error=np.abs(live.astype('i2')-rgb(prediction[n]))
                    if error.max()>1:raise ValueError((recipe,arm,meta,'packet RGB',error.max()))
                    checks.append(dict(**meta,arm=arm,changed_channels=int(np.count_nonzero(error)),max_rgb8_difference=int(error.max())))
            if arm!='full':continue
            for mode in extra_modes:
                p=motion;cc=c
                if mode=='donor_path':
                    borrowed=[donors[k] for k in keys]
                    maps=np.stack([[data.data.paths[i][j],data.data.rotation[i][j]] for i,j in borrowed])
                    p=torch.as_tensor(maps,device=motion.device)
                elif mode=='late_plan':cc=torch.as_tensor(np.asarray([delayed[i][j] for i,j in keys]),device=c.device)
                else:
                    cc=c.clone()
                    cc[:,:,{'no_body':slice(0,4),'no_joint_targets':slice(4,17),'no_plan':slice(17,21)}[mode]]=0
                output=model.model((image,xy,p,s,cc),bank) if model.step else anchor
                scores=(output.mul(255).round()-target.mul(255).round()).double().square().mean((1,2,3)).tolist()
                changes.extend(dict(**meta,mode=mode,mse=value) for meta,value in zip(metas,scores,strict=True))
        if changes:
            write_rows(out/'controller-frames.csv',changes)
            groups={(r['route'],int(r['frame'])):r for r in rows(HERE/'groups/maneuvers-development.csv')}
            for cohort in ('strong',*EVENTS):
                def subset(data):return [r for r in data if int(groups[r['route'],int(r['frame'])][cohort])]
                native=mapping(subset(records),'mse')
                for mode in extra_modes:
                    effects.append(dict(cohort=cohort,replaced=mode,**compare(mapping(subset([r for r in changes if r['mode']==mode]),'mse'),native)))
        write_rows(out/(arm+'-frames.csv'),records)
        i,j=first;r=data.data.routes[i];motion_file=Path(r.r['motion']);rec=model.open(motion_file,motion_file.parents[1]/'wire.json')
        durations=[]
        for k in range(trials+3):
            torch.cuda.synchronize();t0=perf_counter();model(r.x[j],rec,(j+.5)/30);torch.cuda.synchronize()
            if k>=3:durations.append(1000*(perf_counter()-t0))
        fam=sorted({r['family'] for r in records})
        def mean(key):return np.mean([np.mean([r[key] for r in records if r['family']==f]) for f in fam])
        summary.append(dict(arm=arm,frames=len(records),families=len(fam),mse=mean('mse'),psnr=mean('psnr'),ssim=mean('ssim'),
                            parameters=fitted['parameters'],selected_step=model.step,median_packet_ms=np.median(durations),timed_trials=trials))
        print(recipe,arm,'verified',flush=True)
    montage(sample,data.metadata([first])[0],out)
    write_rows(out/'source-gains.csv',effects);write_rows(out/'packet-replay.csv',checks);write_rows(out/'quality.csv',summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--recipe',choices=RECIPES);a=p.parse_args()
    configure();data=Samples('validation');delayed,donors=counterfactuals(data)
    for recipe in ([a.recipe] if a.recipe else RECIPES):
        while not all((ROOT/'scores'/recipe/(arm+'.csv')).is_file() for arm in ARMS):sleep(10)
        audit(data,recipe,delayed,donors)
    from followup_jobs import publish
    publish()
