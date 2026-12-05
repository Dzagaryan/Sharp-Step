import json
from pathlib import Path
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
read=lambda path:json.loads(path.read_text())
METRICS=['epe','retention','full_db','crop_db']
MODES=['Photon','FAST','legacy1000','RGB','S','F','oracle','RAW','C0','L+Photon','S+Photon','F+Photon']
def interval(vals):
    x=np.array(vals)
    if not len(x):return dict(n=0,mean=None,ci=None)
    m=float(np.mean(x));h=None if len(x)==1 else float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return dict(n=len(x),mean=m,ci=[m-h,m+h] if h is not None else None)
def view(rec,which):
    starts=list(range(0,96,12));ids=list(range(102));switch=rec['mixed']
    if which=='sliding':starts=list(range(91))
    if which=='tail':starts=[90];ids=list(range(90,102))
    if which in ('dark','bright'):
        want='dark' if rec['light_after']==50 else 'bright'
        if want==which:starts=[s for s in starts if s>switch];ids=ids[switch+1:]
        else:starts=[s for s in starts if s+11<switch];ids=ids[:switch]
    w=[rec['windows'][s] for s in starts];good=[g for g in w if g['support']]
    vals={}
    for m in MODES:
        tr=np.mean([g['scores'][m] for g in good],axis=0).tolist() if good else [None,None]
        vals[m]=tr+np.mean(np.asarray(rec['photos'][m])[ids],axis=0).tolist()
    return dict(vals=vals,assigned=len(w),good=len(good),tracks=sum(g['support'] for g in good),frames=len(ids))
def aggregate(arr,which):
    rows={p['row'][0]+'-'+p['row'][-1]:view(p,which) for p in arr}
    states={}
    for name in sorted({r['row'][0] for r in arr}):
        x=[v for k,v in rows.items() if k.startswith(name+'-')];assert len(x)==2
        states[name]={m:[float(np.mean([s['vals'][m][i] for s in x])) if all(s['vals'][m][i] is not None for s in x) else None for i in range(4)] for m in MODES}
    ab={m:{k:interval([r[m][i] for r in states.values() if r[m][i] is not None]) for i,k in enumerate(METRICS)} for m in MODES}
    c={}
    for n in ['FAST','legacy1000','RGB','S','F','oracle']:
        for b in ['Photon','L+Photon','S+Photon','F+Photon','RAW','C0','RGB','S']:
            if n==b:continue
            c[n+' vs '+b]={k:interval([(r[n][i]-r[b][i])*(-1 if i==0 else 1) for r in states.values() if r[n][i] is not None]) for i,k in enumerate(METRICS)}
    return dict(coverage={k:sum(v[k] for v in rows.values()) for k in ('assigned','good','tracks','frames')},states=states,absolute=ab,contrasts=c)
def main(root):
    arr=[read(p) for p in sorted((root/'scores').glob('*.json'))];assert len(arr)==8
    q={k:aggregate(arr,k) for k in ['all','dark','bright','sliding','tail']}
    events={};pooled={};gates={}
    for d in arr:
        path=d['row'][0]+'-'+d['row'][-1];events[path]={'first_physical_red':d['first_physical_red'],'panel_check':d['check'],'modes':{}}
        for m,log in d['events'].items():
            idx=[i for i,v in enumerate(log) if v['decision']=='stop'];ref=d['first_physical_red']
            atred=None if ref is None else {k:log[ref][k] for k in ['decision','estimated_red_fraction','associated_panel_px','red_component_px','green_component_px']}
            events[path]['modes'][m]={'first_stop':idx[0] if idx else None,'stop_count':len(idx),'early_or_false_stops':sum(ref is None or i<ref for i in idx),'first_visible_red':atred}
    for m in ['Photon','FAST','legacy1000','RGB','S','F','oracle']:
        tms=[v for d in arr for v in d['timing'][m]]
        pooled[m]=np.quantile(tms,[.5,.95],method='inverted_cdf').tolist()
        gates[m]={}
        if m=='Photon':continue
        for b in ['Photon','L+Photon','S+Photon']:
            d=q['all']['contrasts'][m+' vs '+b]
            ok=[d[k]['ci'][0]>=th for k,th in zip(METRICS,[.020,-.03,-.10,-.10])]
            gates[m][b]=dict(zip(METRICS,ok));gates[m][b]['joint']=all(ok)
    (root/'results.json').write_text(json.dumps(dict(quality=q,events=events,service_p50_p95=pooled,quality_gates=gates),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':
    from argparse import ArgumentParser
    p=ArgumentParser();p.add_argument('--out',type=Path,default=HERE);v=p.parse_args();main(v.out)
