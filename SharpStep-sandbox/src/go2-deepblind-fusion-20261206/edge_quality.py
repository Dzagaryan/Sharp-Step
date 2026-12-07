"""Verify edge-group predictions against their RGB8 frame scores and actual shutter-close packets."""
from pathlib import Path
from time import perf_counter,sleep
import numpy as np
import torch

from choice_cache import SEED
from choice_quality import montage,rgb
from choice_train import Samples
from data import read
from edge_groups import GROUPS
from edge_restore import EdgeRestorer
from edge_study import Dataset,RECIPES,ROOT,flags_for
from evaluate_study import metrics
from screen import configure
from shutter_visibility import rows
from study_data import ARMS,write_rows


@torch.inference_mode()
def audit(src,cached,recipe):
    dest=ROOT/'audit'/recipe
    if (dest/'quality.csv').is_file():return
    dest.mkdir(parents=True,exist_ok=True)
    sample={};checks=[];summary=[]
    first=min(range(len(src.keys)),key=lambda n:(cached.meta[n]['route'],int(cached.meta[n]['frame'])))
    check={first,len(src.keys)//2,len(src.keys)-1}
    for arm in ARMS:
        restorer=EdgeRestorer(recipe,arm);records=[]
        scores={(r['route'],int(r['frame'])):float(r['mse']) for r in rows(ROOT/'scores'/recipe/(arm+'.csv')) if r['condition']=='native'}
        for start in range(0,len(src.keys),6):
            ids=slice(start,min(start+6,len(src.keys)));keys=src.keys[ids]
            old=cached.packet(ids,'cuda',('visual','path','sensor','command','count','residuals','anchor','groups','truth'))
            n=len(keys);anchor=old['anchor'].float()/255
            c=restorer.selector(old,flags_for(arm,n,'cuda')) if restorer.step else torch.zeros(n,GROUPS,4,device='cuda')
            weights=c.gather(1,old['groups'].long().flatten(1)[:,:,None].expand(-1,-1,4)).transpose(1,2).reshape(n,4,*anchor.shape[-2:])
            image=(anchor+(weights[:,:,None]*old['residuals']).sum(1)).clamp(0,1)
            err,psnr,ssim=metrics(image,old['truth'].float()/255,True)
            for b,(i,j) in enumerate(keys):
                meta=src.metadata([(i,j)])[0]
                np.testing.assert_allclose(err[b],scores[meta['route'],meta['frame']],atol=1.e-8,rtol=0)
                records.append(dict(**meta,mse=err[b],psnr=psnr[b],ssim=ssim[b]))
                if start+b not in check:continue
                r=src.data.routes[i];motion=Path(r.r['motion']);rec=restorer.open(motion,motion.parents[1]/'wire.json')
                packet=restorer.prepare(r.x[j],rec,(j+.5)/30)
                ref,_,_=src.batch([(i,j,0,0)],arm)
                for actual,saved in zip(packet,ref,strict=True):torch.testing.assert_close(actual,saved,rtol=0,atol=2.e-5)
                live=restorer(r.x[j],rec,(j+.5)/30)
                diff=np.abs(live.astype('i2')-rgb(image[b]))
                if diff.max()>1:raise ValueError((recipe,arm,meta,diff.max()))
                checks.append(dict(**meta,arm=arm,max_rgb8_difference=int(diff.max()),changed_channels=int(np.count_nonzero(diff))))
                if start+b==first:
                    sample.update(raw=r.x[j],anchor=rgb(anchor[b]),target=r.y[j]);sample[arm]=rgb(image[b])
        write_rows(dest/(arm+'-frames.csv'),records)
        i,j=src.keys[first];r=src.data.routes[i];motion=Path(r.r['motion']);rec=restorer.open(motion,motion.parents[1]/'wire.json')
        times=[]
        for k in range(12):
            torch.cuda.synchronize();t=perf_counter();restorer(r.x[j],rec,(j+.5)/30);torch.cuda.synchronize()
            if k>=3:times.append((perf_counter()-t)*1000)
        def mean(key):return np.mean([np.mean([r[key] for r in records if r['family']==f]) for f in cached.families])
        fit=read(ROOT/'fits'/f'{recipe}-{arm}-{SEED}'/'done.json')
        summary.append(dict(arm=arm,frames=len(records),families=len(cached.families),mse=mean('mse'),psnr=mean('psnr'),ssim=mean('ssim'),
                            parameters=fit['parameters'],selected_step=restorer.step,median_packet_ms=np.median(times),timed_trials=len(times)))
        print(recipe,arm,'verified',flush=True)
    montage(sample,src.metadata([src.keys[first]])[0],dest)
    write_rows(dest/'packet-replay.csv',checks);write_rows(dest/'quality.csv',summary)


if __name__=='__main__':
    configure();src=Samples('validation');cached=Dataset('validation')
    for recipe in RECIPES:
        while not all((ROOT/'scores'/recipe/(arm+'.csv')).is_file() for arm in ARMS):sleep(10)
        audit(src,cached,recipe)
    from followup_jobs import publish
    publish()
