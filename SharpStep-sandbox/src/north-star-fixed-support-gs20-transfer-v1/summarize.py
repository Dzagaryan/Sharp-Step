import sys,json
from pathlib import Path
import numpy as np
from scipy.stats import t
THRESHOLD=1.9910740651307515
METHODS=('lk','affine','fusion','support')
def read(p):return json.loads(p.read_text())
def describe(v):
    a=np.array([x for x in v.values() if x is not None])
    if not len(a):return dict(n=0,mean=None,ci=None,positive=0,per_route=v)
    m=float(a.mean());half=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)) if len(a)>1 else None
    return dict(n=len(a),mean=m,ci=None if half is None else [m-half,m+half],positive=int((a>0).sum()),per_route=v)
def average(values):
    known=[v for v in values if v is not None]
    return float(np.mean(known)) if known else None
def group(records,filt):
    rows={r['clip']:[w for w in r['windows'] if filt(w['ray'])] for r in records}
    count={}
    for rid,wins in rows.items():
        count[rid]=dict(windows=len(wins),supported=sum(w['eligible']>0 for w in wins),with_candidates=sum(w['detected']>0 for w in wins),
                         detected=sum(w['detected'] for w in wins),visible=sum(w['visible'] for w in wins),qualified=sum(w['eligible'] for w in wins))
    count_all={k:sum(x[k] for x in count.values()) for k in next(iter(count.values()))}
    metrics=['epe','retention','penalized_epe','penalized_retention']
    route={m:{k:{rid:average([w['methods'][m][k] for w in wins]) for rid,wins in rows.items()} for k in metrics} for m in METHODS}
    absolute={m:{k:average(list(vals.values())) for k,vals in r.items()} for m,r in route.items()}
    contrast={}
    for base in METHODS[:-1]:
        dif={}
        for k in metrics:
            x=route['support'][k];y=route[base][k];direction=-1 if 'epe' in k else 1
            dif[k]=describe({rid:(None if x[rid] is None or y[rid] is None else (x[rid]-y[rid])*direction) for rid in rows})
        e=dif['epe'];p=dif['retention']
        dif['gate']=bool(e['ci'] and p['ci'] and e['ci'][0]>=.02 and p['ci'][0]>=-.03)
        contrast[base]=dif
    return dict(counts=count_all,counts_per_route=count,supported_routes=sum(x['supported']>0 for x in count.values()),absolute=absolute,contrast=contrast)
def summarize(folder,expected):
    paths=sorted((folder/'scores').glob('*.json'));r=[read(p) for p in paths];assert len(paths)==sum(expected.values())
    res={}
    for split,n in expected.items():
        group_rows=[x for x in r if x['split']==split];assert len(group_rows)==n
        parts={tag:group(group_rows,filt) for tag,filt in [('all',lambda x:True),('high',lambda x:x>=THRESHOLD),('low',lambda x:x<THRESHOLD)]}
        photo={k:dict(mean=average([x['photo'][k]['finite_mean'] for x in group_rows]),exact=sum(x['photo'][k]['exact'] for x in group_rows),frames=n*150) for k in ('psnr','crop8')}
        res[split]=dict(groups=parts,photo=photo)
    return res
if __name__=='__main__':
    out=Path(sys.argv[1]);expected={'test':10} if '--test-only' in sys.argv else {'train':40,'validation':10,'test':10}
    data=summarize(out,expected)
    (out/'results.json').write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n')
    for split,v in data.items():
        for group,r in v['groups'].items():
            print(split,group,r['counts']['supported'],r['counts']['qualified'], {k:round(z['epe']['mean'],6) if z['epe']['mean'] is not None else None for k,z in r['contrast'].items()})
