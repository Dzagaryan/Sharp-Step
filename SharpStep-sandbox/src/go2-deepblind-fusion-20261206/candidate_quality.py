"""Check all learned candidate-generator variants against stored errors and working robot packet inputs."""
from pathlib import Path
from itertools import groupby
from time import perf_counter,sleep
import numpy as np
import torch

from candidate_restore import CandidateRestorer
from candidate_study import ROOT,RECIPES,SEED
from choice_quality import montage,rgb
from choice_train import Samples
from data import read
from evaluate_study import metrics
from screen import configure
from shutter_visibility import rows
from study_data import ARMS,write_rows


@torch.inference_mode()
def audit(data,recipe,root=ROOT,restorer_type=CandidateRestorer,*,inference_weights=True,by_route=False):
    out=root/'audit'/recipe
    if (out/'quality.csv').is_file():return
    out.mkdir(parents=True,exist_ok=True)
    first=min(data.keys,key=lambda key:(data.data.routes[key[0]].r['key'],data.data.routes[key[0]].r['ids'][key[1]]))
    checked={first,data.keys[len(data.keys)//2],data.keys[-1]}
    sample={};summaries=[];tests=[]
    groups=[list(v) for _,v in groupby(data.keys,key=lambda k:k[0])] if by_route else [data.keys]
    batches=[group[start:start+3] for group in groups for start in range(0,len(group),3)]
    for arm in ARMS:
        # Match model allocation in the reference scorer. Inference-only convolution
        # weights and ordinary weights can round a component on opposite sides of 0.5.
        with torch.inference_mode(inference_weights):
            restorer=restorer_type(recipe,arm)
        original={(r['route'],int(r['frame'])):float(r['mse']) for r in rows(root/'scores'/recipe/(arm+'.csv')) if r['condition']=='native'}
        record=[]
        for keys in batches:
            packet,anchor,target=data.batch([(*key,0,0) for key in keys],arm)
            output=restorer.model(packet,restorer.bank(packet[0],anchor))
            e,p,s=metrics(output,target,True)
            for n,(key,meta) in enumerate(zip(keys,data.metadata(keys),strict=True)):
                expected=original[meta['route'],meta['frame']]
                np.testing.assert_allclose(e[n],expected,atol=1.e-8,rtol=0)
                record.append(dict(**meta,mse=e[n],psnr=p[n],ssim=s[n]))
                if key in checked:
                    i,j=key;r=data.data.routes[i];motion=Path(r.r['motion']);rec=restorer.open(motion,motion.parents[1]/'wire.json')
                    observed=restorer.prepare(r.x[j],rec,(j+.5)/30)
                    for x,y in zip(observed,packet,strict=True):torch.testing.assert_close(x,y[n:n+1],atol=2.e-5,rtol=0)
                    frame=restorer(r.x[j],rec,(j+.5)/30)
                    difference=np.abs(frame.astype('i2')-rgb(output[n]))
                    if difference.max()>1:raise ValueError((recipe,arm,meta,'packet reconstruction',difference.max()))
                    tests.append(dict(**meta,arm=arm,max_rgb8_difference=int(difference.max()),changed_channels=int(np.count_nonzero(difference))))
                if key==first:
                    sample.update(raw=rgb(packet[0][n]),anchor=rgb(anchor[n,:3]),target=rgb(target[n]));sample[arm]=rgb(output[n])
        write_rows(out/(arm+'-frames.csv'),record)
        i,j=first;r=data.data.routes[i];motion=Path(r.r['motion']);rec=restorer.open(motion,motion.parents[1]/'wire.json')
        times=[]
        for trial in range(12):
            torch.cuda.synchronize();t=perf_counter();restorer(r.x[j],rec,(j+.5)/30);torch.cuda.synchronize()
            if trial>=3:times.append((perf_counter()-t)*1000)
        fit=read(root/'fits'/f'{recipe}-{arm}-{SEED}'/'done.json')
        def mean(field):return np.mean([np.mean([r[field] for r in record if r['family']==f]) for f in data.families])
        summaries.append(dict(arm=arm,frames=len(record),families=len(data.families),mse=mean('mse'),psnr=mean('psnr'),ssim=mean('ssim'),
                              parameters=fit['parameters'],selected_step=restorer.step,median_packet_ms=np.median(times),timed_trials=len(times)))
        print(recipe,arm,'verified',flush=True)
    montage(sample,data.metadata([first])[0],out)
    write_rows(out/'packet-replay.csv',tests);write_rows(out/'quality.csv',summaries)


if __name__=='__main__':
    configure();data=Samples('validation')
    for recipe in RECIPES:
        while not all((ROOT/'scores'/recipe/(arm+'.csv')).is_file() for arm in ARMS):sleep(10)
        audit(data,recipe)
    from followup_jobs import publish
    publish()
