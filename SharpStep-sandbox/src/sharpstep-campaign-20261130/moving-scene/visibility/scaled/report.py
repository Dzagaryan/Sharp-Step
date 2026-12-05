from pathlib import Path
import json
import sys
import numpy as np


HERE = Path(__file__).resolve().parent


def interval(x):
    v = np.array(x)
    w = np.random.default_rng(954723).multinomial(len(v),np.full(len(v),1/len(v)),16000)/len(v)
    return dict(mean=float(v.mean()),ci=np.quantile(w@v,[.025,.975]).tolist(),n=len(v))


def report(stage):
    count = 15 if stage=='dev' else 24
    by = {}
    for i in range(1,count+1):
        inputs = [json.loads((HERE/'scores'/stage/f'{i:04}'/f'{s}.json').read_text()) for s in (38,98)]
        for l in ('50','1000'):
            for tag in inputs[0][l]:
                groups = [v[l][tag] for v in inputs]
                metrics = {}
                for label in ('full','moving_object'):
                    error,n = np.sum([v[label] for v in groups],axis=0)
                    metrics[label] = 10*np.log10(255**2*n/error)
                obs = [v['track'] for v in groups]
                n = sum(v['visible_all'] for v in obs)
                metrics['epe'] = sum(v['epe']*v['visible_all'] for v in obs if v['visible_all'])/n if n else np.nan
                for k,v in metrics.items():
                    by.setdefault((l,tag,k),[]).append(v)
    results = {}
    for l,tag,k in by:
        diff = np.subtract(by[l,tag,k],by[l,'fast',k])
        keep = np.isfinite(diff)
        v = diff[keep] if k!='epe' else -diff[keep]
        results.setdefault(l,{}).setdefault(tag,{})[k] = interval(v)
    data = dict(stage=stage,routes=count,windows=count*2,versus_dis_fast=results)
    if stage=='dev':
        eligible = [tag for tag in ('scaled_0.5','scaled_0.75') if results['1000'][tag]['moving_object']['mean']>=.1
                    and results['50'][tag]['epe']['mean']>=.05 and min(results[l][tag]['full']['mean'] for l in results)>=-.05]
        data.update(eligible=eligible,chosen=eligible[0] if eligible else None)
        dest = HERE/'selection.json'
    else:
        dest = HERE/'results.json'
    dest.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')

if __name__=='__main__':
    report(sys.argv[1])
