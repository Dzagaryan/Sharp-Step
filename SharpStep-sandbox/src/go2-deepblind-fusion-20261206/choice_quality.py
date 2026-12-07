"""Audit RGB8 image metrics and packet-to-image timing for all learned sharp-candidate selectors."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch

from choice_cache import ROOT
from choice_train import Samples,load
from choice_restore import WorkingRestorer
from evaluate_study import metrics
from screen import configure
from sharp_choices import render
from shutter_visibility import rows
from study_data import ARMS,save_json,write_rows

LABELS={'rgb':'Картинка','path':'Картинка + траектория камеры','path_commands':'Картинка + траектория + команды',
        'path_sensors':'Картинка + траектория + датчики','full':'Картинка + траектория + команды + датчики'}


def rgb(t):return t.clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()


def montage(images,meta,output=ROOT):
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    panel=Image.new('RGB',(800,480),'white');pen=ImageDraw.Draw(panel)
    assembled=[('Смазанная картинка',images['raw']),('Резкий эталон',images['target']),('Сильный исходный RGB',images['anchor'])]
    assembled.extend((LABELS[k],images[k]) for k in ARMS)
    for n,(name,pic) in enumerate(assembled):
        row,col=divmod(n,4);x=col*200;y=row*240
        # Identical zoom of the central 96x96 crop in each image.
        z=pic[60:156,144:240].astype('f4')/255
        z=np.where(z<=.0031308,12.92*z,1.055*z**(1/2.4)-.055)
        view=Image.fromarray(np.round(z.clip(0,1)*255).astype('u1')).resize((192,192),resample=Image.Resampling.NEAREST)
        panel.paste(view,(x+4,y));parts=name.split(' + ')
        label=name if len(name)<=24 else ' + '.join(parts[:2])+'\n+ '+' + '.join(parts[2:]) if len(parts)>2 else name.replace(' + ','\n+ ')
        pen.multiline_text((x+4,y+194),label,font=font,fill='black',spacing=1)
    panel.save(output/'same-crops.png');save_json(output/'same-crops.json',dict(**meta,xywh=[144,60,96,96],conversion='linear RGB8 metrics, sRGB display'))


@torch.inference_mode()
def run():
    configure();data=Samples('validation');bank=load('candidate_bank','rgb')
    location=min(data.keys,key=lambda k:(data.data.routes[k[0]].r['key'],data.data.routes[k[0]].r['ids'][k[1]]))
    sample={};summary=[];metadata=data.metadata([location])[0]
    for arm in ARMS:
        path=ROOT/'quality'/(arm+'.csv');route=data.data.routes[location[0]]
        router=load('choice_router',arm);record=[]
        known={(r['route'],r['frame']):float(r['mse']) for r in rows(ROOT/'validation'/(arm+'.csv')) if r['condition']=='native'}
        for i in range(0,len(data.keys),3):
            ks=data.keys[i:i+3];args,anchor,target=data.batch([(*key,0,0) for key in ks],arm)
            x,xy,p,s,c=args
            candidates=bank(x,anchor);y=render(candidates,router(x,anchor,candidates,xy,p,s,c))
            losses,psnr,ssim=metrics(y,target,True)
            for b,(key,r) in enumerate(zip(ks,data.metadata(ks),strict=True)):
                np.testing.assert_allclose(losses[b],known[r['route'],str(r['frame'])],rtol=0,atol=1e-8)
                record.append(dict(**r,mse=losses[b],psnr=psnr[b],ssim=ssim[b]))
                if key==location:
                    sample.update(raw=rgb(x[b]),target=rgb(target[b]),anchor=rgb(anchor[b]))
                    sample[arm]=rgb(y[b])
        write_rows(path,record)
        model=WorkingRestorer(arm)
        i,j=location;motion=Path(route.r['motion']);rec=model.open(motion,motion.parents[1]/'wire.json')
        times=[]
        for trial in range(12):
            torch.cuda.synchronize();start=perf_counter();model(route.x[j],rec,(j+.5)/30);torch.cuda.synchronize()
            if trial>=3:times.append((perf_counter()-start)*1000)
        families=sorted({r['family'] for r in record})
        def avg(k):return np.mean([np.mean([r[k] for r in record if r['family']==f]) for f in families])
        pars=sum(p.numel() for net in (model.base,model.bank,model.router) for p in net.parameters())
        summary.append(dict(arm=arm,frames=len(record),families=len(families),mse=avg('mse'),psnr=avg('psnr'),ssim=avg('ssim'),
                            parameters=pars,median_packet_to_rgb_ms=np.median(times),p95_ms=np.percentile(times,95),timed_trials=len(times)))
        print(arm,summary[-1],flush=True)
        del model
    montage(sample,metadata);write_rows(ROOT/'absolute-quality.csv',summary)


if __name__=='__main__':run()
