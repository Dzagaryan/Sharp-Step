"""A byte-verified recipe for every selected passing output, with materialized exemplars."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from capacity import H,B,CLIPS,SCHEDULES,read,write,refs,passes,threshold,permitted
d=read(H/'results.json')['capacity']; rows=np.stack([np.load(H/'scores'/(s+'.npy')) for s in CLIPS])
bank={s:{k:np.load(B/'images'/s/f'photon{k}.npy',mmap_mode='r') for k in (2,8,10,20)} for s in CLIPS}
out=H/'witnesses';out.mkdir(exist_ok=True)
def record(ids,materialize=False):
    label=hashlib.sha256(str(ids).encode()).hexdigest()[:20];streams=[]
    for n,j in zip(CLIPS,ids):
        pattern=SCHEDULES[j];frames=np.stack([bank[n][m][i] for i,m in enumerate(pattern)]);sha=hashlib.sha256(frames).hexdigest()
        streams.append(dict(clip=n,index=j,exposures_ms=pattern,total_ms=sum(pattern),rgb_sha256=sha))
        if materialize:
            path=out/(label+'-'+n+'.npy')
            if not path.exists():np.save(path,frames)
    dest=out/(label+'.json')
    if not dest.exists():write(dest,streams)
    return str(dest.relative_to(H))
index={};both={}
for cap,items in d.items():
    values,averages,best,*_=refs(cap)
    for kind,v in items['tests'].items():
        for comp,ch in v['mean_comparisons'].items():
            for mode,x in [('shared',ch['shared']),('oracle',ch['oracle']['solution'])]:
                if x is None or not x['passes_epe']:continue
                index[f'{cap}_{kind}_{comp}_{mode}']=record(x['indices'],materialize=(cap=='dose96' and kind=='two' and ((comp=='fixed_reference' and mode=='shared') or (comp=='photo_guard' and mode=='oracle'))))
    ids=np.array([i for i,s in enumerate(SCHEDULES) if permitted(s,cap)])
    ref0,ref1=averages[best],averages['photon8'];mean=rows.mean(axis=0)
    good=ids[passes(mean[ids],np.maximum(threshold(ref0),threshold(ref1))) & (mean[ids,0]<=min(ref0[0],ref1[0])-.020+1e-10)]
    j=int(good[np.argmin(mean[good,0])]) if len(good) else None
    both[cap]=dict(n=len(good),winner=j,metrics=mean[j,:4].tolist() if j is not None else None,
        witness=record([j]*9,materialize=(cap=='dose96')) if j is not None else None)
write(H/'witnesses.json',dict(passing_optima=index,both_strongest_and_F8Photon=both))
