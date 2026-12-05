"""Equal weight per path, then per 12-frame window, then per named point."""
import argparse,json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import t

METHODS=('lk','affine','fusion','support')
def mean_ci(values):
    v=np.asarray(values,dtype=float)
    mean=float(v.mean());half=float(t.ppf(.975,len(v)-1)*np.std(v,ddof=1)/np.sqrt(len(v)))
    return dict(mean=mean,ci=[mean-half,mean+half],values=v.tolist())

def group(routes):
    totals=Counter()
    counts=Counter()
    for route in routes:
        counts['receipts']+=route['motor_receipts']
        for w in route['windows']:
            counts['windows']+=1
            counts['supported_windows']+=w['common']>0
            for k in ('initial','common','own'):counts[k]+=w[k]
            totals.update(w['identity'])
    output={}
    for scale in ('width192','calibrated'):
        output[scale]={}
        for cohort in ('common','all_assigned'):
            vals={}
            for method in METHODS:
                values=[]
                for r in routes:
                    windows=[w['scales'][scale][method][cohort] for w in r['windows'] if w['initial']]
                    values.append(np.mean([v for v in windows if v is not None],axis=0))
                vals[method]=np.array(values)
            absolute={k:dict(epe=float(v[:,0].mean()),retention=float(v[:,1].mean())) for k,v in vals.items()}
            contrast={}
            for base in METHODS[:-1]:
                delta=vals[base][:,0]-vals['support'][:,0]
                retention=100*(vals['support'][:,1]-vals[base][:,1])
                e=mean_ci(delta);p=mean_ci(retention)
                contrast[base]=dict(gain_epe=e,retention_pp=p,pass_quality=bool(e['ci'][0]>=.020 and p['ci'][0]>=-3))
            output[scale][cohort]=dict(absolute=absolute,contrast=contrast)
    return dict(routes=[r['name'] for r in routes],counts=dict(counts),identity=dict(totals),results=output,
                photo={k:np.mean([r['photo'][k] for r in routes]) for k in ('full','crop8')})
def main(folder):
    rows=[json.loads(p.read_text()) for p in sorted((folder/'scores').glob('*.json'))]
    results={}
    for name,n in [('fusion',12),('dense',6)]:
        paths=[r for r in rows if r['group']==name]
        assert len(paths)==n
        results[name]=group(paths)
    (folder/'results.json').write_text(json.dumps(results,sort_keys=True,indent=2,allow_nan=False)+'\n')
    for name,v in results.items():
        print(name,v['counts'])
        print(v['identity'])
        for method,z in v['results']['width192']['common']['contrast'].items():
            print(method,round(z['gain_epe']['mean'],6),z['gain_epe']['ci'],round(z['retention_pp']['mean'],3),z['retention_pp']['ci'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);main(p.parse_args().out)
