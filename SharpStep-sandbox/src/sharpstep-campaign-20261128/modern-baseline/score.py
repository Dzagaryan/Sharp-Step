"""Execute the exact author topology only with the supplied official checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import t
from skimage.metrics import structural_similarity
import torch

from inputs import HERE,RGB,Route,images
from verify_inputs import build_model
from fetch_checkpoint import NAME

def metric(img,ref):
    d=np.square(img.astype('f8')-ref)
    db=lambda v: float(-10*np.log10(max(float(v.mean()),1e-12)/255**2))
    return dict(psnr=db(d),crop8=db(d[8:-8,8:-8]),ssim=float(structural_similarity(img,ref,channel_axis=2,data_range=255)),
                mse=float(d.mean()))
def save(p,obj):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False)+'\n');tmp.replace(p)
def load(p):return json.loads(p.read_text())
def ci(vals):
    vals=np.array(vals);m=vals.mean();delta=t.ppf(.975,len(vals)-1)*vals.std(ddof=1)/np.sqrt(len(vals))
    return [float(m),float(m-delta),float(m+delta)]
def summarize(folder):
    specs=load(RGB/'design.json')['clips'];rows={}
    for c in specs:
        key=c['clip_id'];p=folder/f'{key}.json'
        if not p.is_file():continue
        obj=load(p);rr=obj['records'];stats={}
        for noisy in [False,True]:
            for profile in ('nominal','fast'):
                group=[r for r in rr if r['profile']==profile and r['noisy']==noisy]
                assert len(group)==15
                stats[str(noisy),profile]={}
                for m in group[0]['methods']:
                    by=[r['methods'][m] for r in group]
                    stats[str(noisy),profile][m]={k:float(np.mean([a[k] for a in by])) for k in ('psnr','ssim','crop8')}
                    stats[str(noisy),profile][m]['pooled_psnr']=float(-10*np.log10(np.mean([a['mse'] for a in by])/255**2))
        rows[key]={f'{n}-{p}':x for (n,p),x in stats.items()}
    if len(rows)!=15:return
    contrasts={}
    for condition,rmap in next(iter(rows.values())).items():
        contrasts[condition]={base:{m:ci([r[condition]['author'][m]-r[condition][base][m] for r in rows.values()])
                   for m in ('psnr','pooled_psnr','ssim','crop8')} for base in rmap if base!='author' and base!='author_rounded'}
    save(folder/'paired.json',dict(route_count=len(rows),routes=rows,author_minus_references=contrasts))

@torch.inference_mode()
def run(args):
    p=args.checkpoint
    if not p.is_file():
        raise SystemExit(f'Official checkpoint required: {p}. Use fetch_checkpoint.py on a networked host or stage the original file here.')
    with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    src=HERE/'checkpoint-provenance.json'
    manifest=load(src) if src.exists() else dict(provenance='locally supplied original; SHA recorded; upstream Git verification not present')
    if 'sha256' in manifest:assert sha==manifest['sha256']
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    net=build_model()
    weights=torch.load(p,map_location='cpu',weights_only=True)
    net.load_state_dict(weights,strict=True);net.eval()
    out=HERE/'scores'/sha[:16];out.mkdir(parents=True,exist_ok=True)
    design=load(RGB/'design.json');affected=load(RGB/'clearance-repair/affected.json')
    for spec in design['clips']:
        clip=spec['clip_id'];dest=out/f'{clip}.json'
        if (args.clips and clip not in args.clips) or dest.is_file():continue
        ids,clean,noisy,ref=images(clip);motion=Route(clip);rec=[]
        root=RGB/'clearance-repair' if clip in affected else RGB
        archive={(v['i'],v['noisy']):v['metrics'] for v in load(root/'scores'/f'{clip}.json')}
        legacy={}
        for label in ('blind','gyro','adapted'):
            legacy[label]={(v['frame'],v['noisy']):v for v in load(HERE.parent/'published-optics/records'/f'{label}-{clip}.json')['rows']}
        for j,i in enumerate(ids):
            for profile in ('nominal','fast'):
                cmf,r=motion.guide(i,profile)
                gyro=torch.from_numpy(cmf).permute(2,0,1).unsqueeze(0)
                for noise,img in ((False,clean[j]),(True,noisy[j])):
                    x=torch.from_numpy(img).permute(2,0,1).unsqueeze(0).float()/255
                    start=time.perf_counter_ns()
                    y=net(x,gyro,gyro,100)[0].clamp(0.,1.).permute(1,2,0).numpy()
                    ms=(time.perf_counter_ns()-start)/1e6
                    assert y.shape==img.shape and np.isfinite(y).all()
                    methods={'author':metric((y*255).astype('u1'),ref[j]),
                             'author_rounded':metric(np.rint(y*255).astype('u1'),ref[j])}
                    base=archive[i,noise]
                    for name in ['raw','photon']+(['c_aware','s_aware_gate4'] if noise and profile=='nominal' else ['c','s_gate4'] if profile=='nominal' else []):
                        v=base[name];methods[name]={k:v[k] for k in ('psnr','crop8','ssim')};methods[name]['mse']=v['sse']/v['n']
                    if profile=='nominal':
                        for name,ds in legacy.items():
                            v=ds[i,noise]
                            assert v['samples']==r['arrived_count']
                            methods['published_'+name]={k:v[k] for k in ('psnr','crop8','ssim')}
                            methods['published_'+name]['mse']=v['sse']/v['n']
                    assert np.isclose(methods['raw']['mse'],np.square(img.astype('f8')-ref[j]).mean(),atol=1e-10,rtol=0)
                    rec.append(dict(i=i,profile=profile,noisy=noise,cpu_forward_ms=ms,input=r,methods=methods))
        save(dest,dict(clip=clip,weights_sha256=sha,manifest=manifest,threads=args.threads,device='cpu',records=rec))
    summarize(out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,default=HERE/NAME)
    p.add_argument('--threads',type=int,default=3);p.add_argument('--clips',nargs='+')
    run(p.parse_args())
