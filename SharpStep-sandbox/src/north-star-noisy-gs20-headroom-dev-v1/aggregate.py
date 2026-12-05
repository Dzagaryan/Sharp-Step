from pathlib import Path
import argparse,json
import numpy as np
from scipy.stats import t
from register import D,rd,dump
METHODS=('RAW8','F8','RAW20','F20','S','FastS20','stabilized_raw','stabilized20','sharp')
def stat(v):
    a=np.asarray([j for j in v.values() if j is not None],dtype='f8');n=len(a)
    m=float(a.mean()) if n else None;w=float(t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n)) if n>1 else None
    return dict(n=n,mean=m,ci=None if w is None else [m-w,m+w],positive=int((a>0).sum()),routes=v)
def diff(a,b,k):
    x=a['routes'];y=b['routes'];sgn=-1 if k=='epe' else 1
    return stat({i:sgn*(x[i]-y[i]) if x[i] is not None and y[i] is not None else None for i in x})
def avg(v):return float(np.mean(v)) if v else None
def summary(src):
    d=rd(D/'design.json');rows={p.stem:rd(p) for p in sorted((src/'scores').glob('*.json'))};assert set(rows)==set(d['jobs'])
    output={}
    for split in ('validation','train'):
        rr={i:s['windows'] for i,s in rows.items() if s['split']==split};z={}
        scope={i:dict(assigned=len(ws),supported=sum(w['qualified']>0 for w in ws),qualified=sum(w['qualified'] for w in ws),visible=sum(w['visible'] for w in ws),detected=sum(w['detected'] for w in ws)) for i,ws in rr.items()}
        cover={k:sum(v[k] for v in scope.values()) for k in ('assigned','supported','qualified','visible','detected')}
        cover.update(routes=len(rr),routes_with_any_window=sum(q['assigned']>0 for q in scope.values()),routes_supported=sum(q['supported']>0 for q in scope.values()),S_short=sum(sum(m==8 for m in w['chosen_ms']) for ws in rr.values() for w in ws),per_route=scope)
        for light in map(str,d['lights']):
            allm={}
            for a in METHODS:
                out={}
                for k in (('epe','retention') if a=='sharp' else ('epe','retention','full','crop8')):
                    rv={}
                    for i,ws in rr.items():
                        vals=[(w['sharp'] if a=='sharp' else w['lights'][light][a])[k] for w in ws]
                        rv[i]=avg([v for v in vals if v is not None])
                    out[k]=stat(rv)
                out['retained']=sum((w['sharp'] if a=='sharp' else w['lights'][light][a])['retained'] for ws in rr.values() for w in ws)
                allm[a]=out
            pairs={}
            for a in ('stabilized20','sharp','FastS20','F20','S','F8','stabilized_raw'):
                for b in ('F8','S','F20','FastS20','RAW8','RAW20'):
                    if a==b:continue
                    pairs[a+' vs '+b]={k:diff(allm[a][k],allm[b][k],k) for k in ('epe','retention','full','crop8') if k in allm[a]}
            gates={}
            for a in ('stabilized20','FastS20'):
                gates[a]={}
                for b in ('F8','S','F20'):
                    dd=pairs[a+' vs '+b];gates[a][b]=dict(point=bool(dd['epe']['mean']>=.02),positive_lower=bool(dd['epe']['ci'][0]>0),retention=bool(dd['retention']['mean']>=-.03),full=bool(dd['full']['mean']>=-.10),crop8=bool(dd['crop8']['mean']>=-.10))
                gates[a]['pass_all']=all(all(v.values()) for v in gates[a].values())
            fixed=min(('F8','S','F20'),key=lambda k:(allm[k]['epe']['mean'],-allm[k]['retention']['mean'],k))
            own=sum(1 for ws in rr.values() for w in ws for f in w['frames'] if f['light'][light]['S']['sha']==f['light'][light]['F8' if f['ms_S']==8 else 'F20']['sha']);assert own==cover['assigned']*12
            z[light]=dict(methods=allm,pairs=pairs,gates=gates,strongest_official= fixed)
        output[split]=dict(coverage=cover,lights=z)
    return output
def clocks(src):
    allrows={p.stem:rd(p) for p in (src/'timing').glob('*.json')};ds=rd(D/'design.json')['jobs'];result={}
    for sp in ('train','validation'):
        v=[x for i,r in allrows.items() if ds[i]['split']==sp for x in r['times'] if x['light']==1000]
        exps={k:[q[k] for q in v] for k in ('F8','F20','fast_extra')};exps['FastS20_total']=[q['F20']+q['fast_extra'] for q in v]
        result[sp]={k:dict(n=len(w),p50=float(np.percentile(w,50)),p95=float(np.percentile(w,95))) for k,w in exps.items()}
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('out',type=Path);p.add_argument('--timing',type=Path);v=p.parse_args();dump(v.out,summary(v.input))
    if v.timing:dump(v.timing,clocks(v.input))
