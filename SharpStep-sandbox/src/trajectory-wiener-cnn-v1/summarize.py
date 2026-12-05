"""Paired whole-trajectory inference. Positive differences favor the first arm."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
D=Path(__file__).resolve().parent

def summary(rows,base):
    names=list(rows[0]['metrics'])
    groups=sorted({r['route'] for r in rows})
    by=np.array([[np.mean([r['metrics'][k] for r in rows if r['route']==group],axis=0) for k in names] for group in groups])
    contrasts=[('rapid',s) for s in names if s!='rapid']+[('uniform','blind'),('command_sensor','sensor'),('command_sensor','blind'),('sensor','blind')]
    delta={}
    for a,b in contrasts:
        x=by[:,names.index(a)]-by[:,names.index(b)]
        mu=x.mean(0); err=t.ppf(.975,len(x)-1)*x.std(0,ddof=1)/np.sqrt(len(x))
        delta[a+' minus '+b]=dict(mean=mu.tolist(),low=(mu-err).tolist(),high=(mu+err).tolist(),positive_routes=(x>0).sum(0).tolist())
    return dict(n=len(rows),groups=len(groups),means={k:v.tolist() for k,v in zip(names,by.mean(0))},unadjusted_paired_95=delta)

if __name__=='__main__':
    clean=json.loads((D/'test-matched.json').read_text())
    noisy=json.loads((D/'noisy-matched.json').read_text())
    out={k:summary(v,k) for k,v in [('clean',clean),('clean_rapid',[r for r in clean if r['rapid']]),('noisy',noisy),('noisy_changed',[r for r in noisy if r['changed']])]}
    (D/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    for key,v in out.items():
        print(key,v['n'],v['means'])
        for pair in ['rapid minus blind','rapid minus previous_truth','rapid minus uniform','command_sensor minus sensor','rapid minus zero']:
            d=v['unadjusted_paired_95'][pair]
            print(pair,[round(d[k][0],4) for k in ['mean','low','high']])
