"""Aggregate the matched-aperture RGB and tracking outcomes by independent start."""
import json
from pathlib import Path
import numpy as np
from summarize_calibration import paired,stats

HERE=Path(__file__).resolve().parent
DST=HERE/'matched-aperture'
ROUTES=sorted((DST/'routes').glob('*.json'))
assert len(ROUTES)==15
rows=[json.loads(p.read_text())['windows'] for p in ROUTES]
assert all(len(r)==3 for r in rows)
comparison={}
means={}
for arm in rows[0][0]['methods']:
    vals={'frozen':{},'redetected':{},'photo':{}}
    for g in ('frozen','redetected'):
        per=[stats([w['methods'][arm][g] for w in route]) for route in rows]
        vals[g]={k:[r[k] for r in per] for k in ('epe','retained','forward','backward','cycle','drift')}
    if arm in rows[0][0]['photo']:
        for metric in ('psnr','crop8','ssim','pooled_psnr'):
            arr=[]
            for route in rows:
                records=[x for w in route for x in w['photo'][arm]]
                value=np.mean([v[metric] for v in records]) if metric!='pooled_psnr' else 10*np.log10(sum(v['n'] for v in records)*255**2/max(.25,sum(v['sse'] for v in records)))
                arr.append(float(value))
            vals['photo'][metric]=arr
    means[arm]=vals
for a,b in [('clean_c','raw'),('clean_c','clean_s4'),('clean_c','clean_blind'),('sharp','raw'),('raw_smooth','raw'),
            ('clean_c_smooth','raw_smooth'),('noisy_c','photon'),('noisy_c','noisy_blind'),('noisy_c','noisy_s4')]:
    groups={}
    for g in means[a]:
        metrics={}
        for k in set(means[a][g]) & set(means[b][g]):
            d=np.array(means[a][g][k])-np.array(means[b][g][k])
            metrics[k]=paired(d if g=='photo' or k=='retained' else -d)
        groups[g]=metrics
    comparison[a+'-'+b]=groups
con=[json.loads(p.read_text()) for p in sorted((DST/'convergence').glob('*.json'))]
assert len(con)==15
result=dict(routes=15,windows=45,
            frozen_visible=sum(w['original_visible'] for r in rows for w in r),
            detected_aa=sum(w['redetected'] for r in rows for w in r),
            visible_aa=sum(w['redetected_visible'] for r in rows for w in r),
            convergence={s:{k:float(np.mean([r[s][k] for r in con])) for k in con[0][s]} for s in ('4','8')},
            means={a:{g:{k:float(np.mean(v)) for k,v in m.items()} for g,m in d.items()} for a,d in means.items()},
            contrasts=comparison)
(DST/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
