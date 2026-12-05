from pathlib import Path
import argparse,json
import numpy as np
from scipy.stats import t
D=Path(__file__).resolve().parent
Q=1.9910740651307515
def rd(x):return json.loads(x.read_text())
def save(p,a):p.write_text(json.dumps(a,indent=1,sort_keys=True,allow_nan=False)+'\n')
def stat(v):
    a=np.array([k for k in v.values() if k is not None],dtype='f8');n=len(a);m=float(a.mean()) if n else None;half=t.ppf(.975,n-1)*a.std(ddof=1)/np.sqrt(n) if n>1 else None
    return dict(routes=v,n=n,mean=m,ci=None if half is None else [float(m-half),float(m+half)],positive=int((a>0).sum()))
def avg(xs):return float(np.mean(xs)) if xs else None
def pair(a,b,k):
    direction=-1 if k in ('epe','penalized_epe') else 1
    return stat({id:None if x is None or b[id] is None else direction*(x-b[id]) for id,x in a.items()})
def group(clips,filt):
    rows={c['clip']:[w for w in c['windows'] if filt(w['ray'])] for c in clips}
    def each(fun):return {c:fun(ws) for c,ws in rows.items()}
    care=lambda k:each(lambda ws:sum(w[k] for w in ws))
    ass=each(len);ok=each(lambda ws:sum(w['eligible']>0 for w in ws))
    counts={k:care(k) for k in ('detected','visible','eligible')}
    methods={}
    for st in ('sharp','raw'):
        methods[st]={}
        for m in ('LK','affine'):
            d={}
            for k in ('epe','retention','penalized_epe','penalized_retention'):
                d[k]=stat(each(lambda ws:avg([v for w in ws if (v:=w['streams'][st][m][k]) is not None])))
            for k in ('n','retained','loss_fb','accepted','fallback','lost_steps'):d[k]=sum(sum(w['streams'][st][m][k] for w in ws) for ws in rows.values())
            methods[st][m]=d
        z=methods[st];z['gain']={k:pair(z['affine'][k]['routes'],z['LK'][k]['routes'],k) for k in ('epe','retention','penalized_epe','penalized_retention')}
        d=z['gain'];z['qualified_gate']=bool(d['epe']['mean'] is not None and d['epe']['ci'] is not None and d['epe']['mean']>=.02 and d['epe']['ci'][0]>0 and d['retention']['mean']>=-.03)
    same_camera={}
    for m in ('LK','affine'):
        same_camera[m]={k:pair(methods['sharp'][m][k]['routes'],methods['raw'][m][k]['routes'],k) for k in ('epe','retention')}
    return dict(methods=methods,sharp_vs_raw=same_camera,support=dict(assigned=sum(ass.values()),supported=sum(ok.values()),routes=len(rows),routes_supported=sum(v>0 for v in ok.values()),
                    detected=sum(counts['detected'].values()),visible=sum(counts['visible'].values()),qualified=sum(counts['eligible'].values()),per_route={i:dict(assigned=ass[i],supported=ok[i],**{k:v[i] for k,v in counts.items()}) for i in rows}))
def summarize(src):
    files=[rd(f) for f in sorted((src/'scores').glob('*.json'))];out={}
    for sp in ('test','validation','train'):
        clips=[c for c in files if c['split']==sp];assert len(clips)==(40 if sp=='train' else 10)
        p={}
        for field in ('psnr','crop8'):
            xx={c['clip']:[v for v in c['photometry'][field] if v is not None] for c in clips}
            p[field]=dict(route_equal_finite=stat({c:avg(xs) for c,xs in xx.items()}),exact_frames=sum(150-len(zz) for zz in xx.values()),frames=150*len(clips))
        out[sp]=dict(photometry=p,subsets={k:group(clips,fn) for k,fn in [('all',lambda x:True),('high',lambda x:x>=Q),('low',lambda x:x<Q)]})
    return out
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('source',type=Path);a.add_argument('output',type=Path);s=a.parse_args();save(s.output,summarize(s.source))
