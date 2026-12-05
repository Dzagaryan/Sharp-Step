"""Summarize complete case coverage and per-start paired pose errors."""
import json
import sys
from pathlib import Path
import numpy as np
from summarize_calibration import paired

HERE=Path(__file__).resolve().parent/'pose-diagnostic'
def summarize(kind):
    windows=[json.loads(p.read_text()) for p in sorted((HERE/kind).glob('*.json'))]
    assert len(windows)==15 and all(len(r)==3 for r in windows)
    result={'methods':{},'contrasts':{}}
    for mode in ('native','common'):
        for arm in windows[0][0]['methods']:
            all_cases=[w['methods'][arm][mode] for rows in windows for w in rows]
            valid=[v for v in all_cases if v['success']]
            means={k:float(np.mean([v[k] for v in valid])) for k in ('position_error_cm','rotation_error_deg','inliers','live')}
            quantiles={k:np.quantile([v[k] for v in valid],[.5,.95,1.]).tolist()
                       for k in ('position_error_cm','rotation_error_deg')}
            result['methods'][mode+'/'+arm]=dict(covered=len(valid),mean=means,median_p95_max=quantiles)
        for a,b in [('clean_c','raw'),('clean_c','clean_s4'),('noisy_c','photon'),('sharp','raw')]:
            total=0
            groups=[]
            for rows in windows:
                pairs=[(w['methods'][a][mode],w['methods'][b][mode]) for w in rows]
                pairs=[(x,y) for x,y in pairs if x['success'] and y['success']]
                if pairs:
                    total+=len(pairs)
                    groups.append(dict((k,float(np.mean([y[k]-x[k] for x,y in pairs]))) for k in ('position_error_cm','rotation_error_deg')))
            vals={k:paired(np.array([g[k] for g in groups])) for k in ('position_error_cm','rotation_error_deg')} if len(groups)>1 else {}
            result['contrasts'][mode+'/'+a+'-'+b]=dict(coverage=total,starts=len(groups),**vals)
    result['oracle_max_position_cm']=max(w['oracle']['position_error_cm'] for r in windows for w in r)
    result['oracle_max_rotation_deg']=max(w['oracle']['rotation_error_deg'] for r in windows for w in r)
    result['true_displacement_range_cm']=list(map(float,np.quantile([w['true_displacement_cm'] for r in windows for w in r],[0,.5,1])))
    result['true_rotation_range_deg']=list(map(float,np.quantile([w['true_rotation_deg'] for r in windows for w in r],[0,.5,1])))
    (HERE/(kind+'-results.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    for name in sys.argv[1:] or ('point','area'):
        summarize(name)
