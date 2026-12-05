"""Uncertainty intervals resample paired routes, keeping all frames and repeated timings together."""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parent
routes={}
for file in sorted((HERE/'cases').glob('*.json')):
    route={}
    for key,record in json.loads(file.read_text()).items():
        t=np.array(record['times']).reshape(24,3,6)
        assert np.all(t[:,:,1]==np.arange(3)[None,:])
        p95=np.quantile(np.median(t[:,:,2:],axis=1),.95,axis=0,method='inverted_cdf')
        n=sum(w['n'] for w in record['windows']);db=np.mean(record['db'],axis=0)
        route[key]=dict(pre_ms=p95[0],post_ms=p95[1],from_center_ms=p95[3],pre_deadline_exceeded=int((t[:,:,4]>0).sum()),
                    full_db=db[0],crop_db=db[1],eligible=n,
                    epe=sum(w['epe_sum'] for w in record['windows'])/n if n else None,
                    kept_pct=100*sum(w['retained'] for w in record['windows'])/n if n else None)
    routes[file.stem]=route
assert len(routes)==10
def summarize(vals):
    rng=np.random.default_rng(502532)
    x=np.array(vals)
    sample=x[rng.integers(0,len(x),size=(20000,len(x)))].mean(1)
    return [float(x.mean()),*map(float,np.quantile(sample,[.025,.975]))]
def diffs(earlier,baseline):
    res={}
    for metric in ['from_center_ms','post_ms','full_db','crop_db','epe','kept_pct']:
        vals=[s[earlier][metric]-s[baseline][metric] for s in routes.values() if s[earlier][metric] is not None]
        res[metric]=summarize(vals)
    return res
effects={}
for arm in ('A','B-fast','B-slow'):
    for b in ('late','same-forecast-after-raw'):
        effects[arm+' early minus '+b]=diffs(arm+'/early',arm+'/'+b)
for arm in ('B-fast','B-slow'):
    effects['A early minus '+arm+' early']=diffs('A/early',arm+'/early')
summary={key:{metric:float(np.mean([r[key][metric] for r in routes.values() if r[key][metric] is not None]))
              for metric in next(iter(routes.values()))[key]} for key in next(iter(routes.values()))}
(HERE/'results.json').write_text(json.dumps(dict(summary=summary,differences=effects,routes=routes),indent=1)+'\n')
print(json.dumps(effects,indent=1))
