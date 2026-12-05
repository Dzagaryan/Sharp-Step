import json
from pathlib import Path
import argparse
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def interval(x):
    n=len(x)
    if n==0:return dict(n=n,mean=None,ci=None)
    v=float(np.mean(x));err=float(t.ppf(.975,n-1)*np.std(x,ddof=1)/np.sqrt(n)) if n>1 else None
    return dict(n=n,mean=v,ci=None if err is None else [v-err,v+err])
def data(rec,domain):
    starts=np.arange(0,96,12);ids=np.arange(102);sw=rec['mixed']
    if domain in ('dark','bright'):
        after=(rec['light_after']==50)==(domain=='dark')
        starts=[f for f in starts if (f>sw if after else f+11<sw)];ids=ids[sw+1:] if after else ids[:sw]
    if domain=='sliding':starts=np.arange(91)
    ww=[rec['windows'][f] for f in starts];g=[w for w in ww if w['support']];out={}
    for key,photo in rec['photos'].items():
        t=np.mean([w['scores'][key] for w in g],axis=0).tolist() if g else [None,None]
        out[key]=t+np.asarray(photo)[ids].mean(axis=0).tolist()
    return dict(n=len(ww),good=len(g),points=sum(w['support'] for w in g),frames=len(ids),values=out)
def summarize(folder,name):
    clips=[read(p) for p in sorted(folder.glob('*.json'))];assert len(clips)==8
    modes=list(clips[0]['photos']);stats={}
    for domain in ['all','dark','bright','sliding']:
        rows={d['row'][0]+'-'+d['row'][-1]:data(d,domain) for d in clips};states={}
        for k in sorted({d['row'][0] for d in clips}):
            x=[v['values'] for path,v in rows.items() if path.startswith(k+'-')];assert len(x)==2
            states[k]={m:[float(np.mean([u[m][j] for u in x])) if all(u[m][j] is not None for u in x) else None for j in range(4)] for m in modes}
        metrics=['epe','retention','full_db','crop_db'];contrast={}
        for m in modes:
            if m==name:continue
            contrast[m]={key:interval([(r[name][i]-r[m][i])*(-1 if i==0 else 1) for r in states.values() if r[name][i] is not None]) for i,key in enumerate(metrics)}
        stats[domain]=dict(coverage={k:sum(v[k] for v in rows.values()) for k in ['n','good','points','frames']},states=states,absolute={m:{key:interval([r[m][i] for r in states.values() if r[m][i] is not None]) for i,key in enumerate(metrics)} for m in modes},contrasts=contrast)
    events={}
    for d in clips:
        past=read(HERE.parent/'north-star-light-switch-temporal-post-v1/scores'/('-'.join(d['row'])+'.json'));base=past['first_physical_red'];v=d['events'];ids=[i for i,z in enumerate(v) if z['decision']=='stop']
        models={'this':v,**{m:past['events'][m] for m in ['Photon','L+Photon','raw']}}
        events['-'.join(d['row'])]=dict(first_physical_red=base,modes={m:dict(first_stop=next((i for i,q in enumerate(z) if q['decision']=='stop'),None),early_false=sum(q['decision']=='stop' and (base is None or i<base) for i,q in enumerate(z)),red_fraction_on_first=z[base]['estimated_red_fraction'] if base is not None else None) for m,z in models.items()})
    st=stats['all']['contrasts'];decision='STOP' if name=='clean8' and any(st[b]['epe']['ci'][1]<.020 for b in ('L+Photon','F8+Photon')) else 'CONTINUE' if name=='clean8' else 'COMPLETE'
    return dict(name=name,stats=stats,events=events,registered_diagnostic_gate=decision)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('name');p.add_argument('output',type=Path);v=p.parse_args();v.output.write_text(json.dumps(summarize(v.folder,v.name),separators=(',',':'),allow_nan=False)+'\n')
