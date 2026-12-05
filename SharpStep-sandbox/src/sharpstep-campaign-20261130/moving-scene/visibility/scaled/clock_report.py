from pathlib import Path
import csv
import json
import numpy as np


HERE=Path(__file__).resolve().parent
CLOCK=HERE/'clock'


def stat(x):
    v=np.asarray(x); v=v[np.isfinite(v)]
    w=np.random.default_rng(34993).multinomial(len(v),np.full(len(v),1/len(v)),16000)/len(v)
    return dict(mean=float(v.mean()),ci=np.quantile(w@v,[.025,.975]).tolist(),n=len(v))


def read(tag):
    rows=json.loads((CLOCK/(tag+'.json')).read_text())
    with (CLOCK/(tag+'-receipt.csv')).open() as f:
        receipt=[{k:int(v) if k!='latency_ms' else float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    return rows,receipt


def summarize(stage,it):
    out={}
    for l in (50,1000):
        values={}; methods={}
        for m in ('reserve','dis','scaled'):
            rows,rec=read(f'{stage}-{it}-{m}')
            lightseq=[r['light'] for r in rows for _ in r['ages']]
            rw=[r for r in rows if r['light']==l]
            routes=sorted({r['route'] for r in rw}); data={}
            for route in routes:
                group=[r for r in rw if r['route']==route]
                assert len(group)==2
                assert all(-1 not in r['selected'] for r in group)
                item={}
                for region in ('full','panel'):
                    err,n=np.sum([r[region] for r in group],axis=0)
                    item[region]=10*np.log10(255**2*n/err)
                members=[r for r in group if r['track']]
                n=sum(r['visible_all'] for r in members)
                for key in ('ret','epe'):
                    item[key]=sum(r['track'][key]*r['visible_all'] for r in members)/n if n else np.nan
                data[route]=item
            values[m]=data
            marks=[a for r in rw for a in r['selected']]; ages=[a for r in rw for a in r['ages']]
            times={}
            for lane,label in ((0,'base'),(1,'revision')):
                entries=[x['latency_ms'] for x in rec if x['lane']==lane and lightseq[x['i']]==l]
                times[label]=dict(n=len(entries),in_time=sum(v<=1000/30 for v in entries),
                                  p50_p95_p99=np.percentile(entries,[50,95,99]).tolist() if entries else [])
            methods[m]=dict(frames=len(marks),current=ages.count(0),revisions=marks.count(1),missing=marks.count(-1),
                            valid_windows=sum(bool(r['track']) for r in rw),windows=len(rw),latency_ms=times,
                            means={k:stat([v[k] for v in data.values()]) for k in ('full','panel','epe','ret')})
        gains={}
        for competitor in ('dis','reserve'):
            gains['scaled_vs_'+competitor]={k:stat([(values['scaled'][r][k]-values[competitor][r][k])*(-1 if k=='epe' else 1) for r in routes]) for k in ('full','panel','epe','ret')}
        out[l]=dict(methods=methods,gains=gains)
    return out


if __name__=='__main__':
    d={'pilot':summarize('pilot',1),'test1':summarize('test',1),'test2':summarize('test',2)}
    (HERE/'clock-results.json').write_text(json.dumps(d,indent=1,allow_nan=False)+'\n')
