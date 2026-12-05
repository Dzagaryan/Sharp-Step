"""Apply frozen acceleration to common repaired RGB inputs and identical 12-frame tracks."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t
from skimage.metrics import structural_similarity
from decoder import *
from train_validate import psnr
sys.path.insert(0,str(ROOT/'restoration'))
from evaluate_feature_tracks import grayscale,follow_tracks
CAMPAIGN=HERE.parent
RGB=CAMPAIGN/'rgb-confirm'
TRACK=CAMPAIGN/'track-confirm'
sys.path.insert(0,str(ROOT/'runs/north-star-motion-dev-v1'))
import sealed_inputs

def get_json(path):
    return json.loads(path.read_text())

def metrics(image,ref):
    return dict(psnr=psnr(image,ref),crop=psnr(image[8:-8,8:-8],ref[8:-8,8:-8]),
        ssim=float(structural_similarity(image,ref,channel_axis=2,data_range=255)),
        mse=float(np.mean(np.square(image.astype('f4')-ref))))

def interval(v):
    a=np.asarray(v);mean=float(a.mean())
    hw=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
    return [mean,mean-hw,mean+hw]

def rgb(route,fast,budget):
    affected=get_json(RGB/'clearance-repair/affected.json')
    src=RGB/'clearance-repair' if route in affected else RGB
    z=np.load(src/'frames'/f'{route}.npz')
    lookup={int(i):j for j,i in enumerate(z['frame_id'])}
    raw,sharp=z['raw_noisy'],z['sharp']
    sealed_inputs.PACKAGE=RGB
    pose=sealed_inputs.prepare(route)['C_joint']
    scores={int(r['i']):r['metrics'] for r in get_json(src/'scores'/f'{route}.json') if r['noisy']}
    records=[]
    for i in get_json(RGB/'design.json')['frame_ids']:
        j,pj=lookup[i],lookup[i-1]
        out,used=fast.apply(raw[j],raw[pj],pose[i],budget)
        a=metrics(out,sharp[j])
        methods={'accelerated':a}
        for k,name in [('original','c_aware'),('Photon','photon')]:
            s=scores[i][name]
            methods[k]=dict(psnr=s['psnr'],crop=s['crop8'],ssim=s['ssim'],mse=s['sse']/s['n'])
        records.append(dict(i=i,used=used,methods=methods))
    return records

def track(route,fast,budget):
    with np.load(TRACK/'observations'/f'{route}.npz') as z:
        frames=z['noisy'];ids=z['frame_ids'];poses=z['C_joint']
    lookup={int(i):j for j,i in enumerate(ids)}
    existing=get_json(TRACK/'tracks'/f'{route}.json')
    windows=[]
    for row in existing['windows']:
        start=row['start']; visible=row['visible']; outputs=[]
        for i in range(start,start+12):
            j=lookup[i]
            out,_=fast.apply(frames[j],frames[lookup[i-1]],poses[j],budget)
            outputs.append(out)
        with np.load(TRACK/'points'/f'{route}-{start}.npz') as z:
            ref=z['reference_uv']
        assert visible==ref.shape[1]
        if visible:
            held,err=follow_tracks(grayscale(np.stack(outputs)),ref,2.)
            invalid=~np.isfinite(err[-1]);epe=np.where(invalid,2.,np.minimum(2.,err[-1]*.5)).sum(dtype='f8')
            hh=int(held[-1].sum());fail=int(invalid.sum())
        else:epe=hh=fail=0
        methods={'accelerated':dict(held=hh,flow_invalid=fail,epe_sum=float(epe)),
                 'original':row['methods']['noisy_c'],'Photon':row['methods']['photon']}
        windows.append(dict(start=start,visible=visible,methods=methods))
    return windows

def report(routes):
    route={}
    for k in routes:
        rgb_rows=routes[k]['rgb'];windows=routes[k]['tracks']
        n=sum(r['visible'] for r in windows);assert n>0
        by={}
        for m in ('Photon','original','accelerated'):
            rr=[r['methods'][m] for r in rgb_rows];wt=[r['methods'][m] for r in windows]
            by[m]=dict(psnr=np.mean([r['psnr'] for r in rr]),crop8=np.mean([r['crop'] for r in rr]),
                ssim=np.mean([r['ssim'] for r in rr]),pool=-10*np.log10(np.mean([r['mse'] for r in rr])/255**2),
                epe=sum(r['epe_sum'] for r in wt)/n,retention=100*sum(r['held'] for r in wt)/n)
        route[k]=by
    stats={}
    for metric in next(iter(route.values()))['Photon']:
        by={m:np.array([r[m][metric] for r in route.values()]) for m in ('Photon','original','accelerated')}
        stats[metric]=dict(means={m:float(a.mean()) for m,a in by.items()},
               accel_minus_original=interval(by['accelerated']-by['original']),
               accel_minus_photon=interval(by['accelerated']-by['Photon']))
    return dict(route_means=route,stats=stats,anchors=sum(r['visible'] for rr in routes.values() for r in rr['tracks']))

if __name__=='__main__':
    torch.set_num_threads(3);fast=Fast();fast.load_selector()
    budget=get_json(HERE/'selection.json')['budget']
    docs={}
    dest=HERE/'optics'
    dest.mkdir(exist_ok=True)
    for spec in get_json(RGB/'design.json')['clips']:
        k=spec['clip_id'];p=dest/f'{k}.json'
        if not p.is_file():
            d=dict(rgb=rgb(k,fast,budget),tracks=track(k,fast,budget))
            p.write_text(json.dumps(d,allow_nan=False)+'\n')
        docs[k]=get_json(p)
    (HERE/'optics.json').write_text(json.dumps(report(docs),indent=2,allow_nan=False)+'\n')
