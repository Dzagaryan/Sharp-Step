"""Оцениваем числитель и знаменатель по фиксированным движениям, включая пустые окна."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
R=Path(__file__).resolve().parent;D=json.loads((R/'design.json').read_text());TH=D['train_q75_px192']
PAIRS={'GS20 raw→sharp':('raw20','sharp'),'GS8 raw→sharp':('raw8','sharp'),
       'GS20 clean→sharp':('clean20','sharp'),'GS8 clean→sharp':('clean8','sharp'),
       'GS20 raw→sharp с тем же шумом':('raw20','sharpnoise20'),'GS8 raw→sharp с тем же шумом':('raw8','sharpnoise8'),
       'GS20 raw→GS8 raw':('raw20','raw8'),'GS20 raw→Fast0':('raw20','fast0'),'GS20 raw→FastG':('raw20','fastG')}
def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False,default=np.generic.item)+'\n')
def stats(v):
    x=np.asarray(v,dtype='f8')
    if not len(x):return dict(n=0,mean=None,ci95=None)
    avg=float(x.mean());half=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else None
    return dict(n=len(x),mean=avg,ci95=[avg-half,avg+half] if half is not None else None)
def one(sub):
    v=[w for w in sub if w['support']];p={}
    for name,(a,b) in PAIRS.items():
        ds=[w['scores'][a]['epe_px192']-w['scores'][b]['epe_px192'] for w in v]
        rt=[w['scores'][b]['retention']-w['scores'][a]['retention'] for w in v]
        p[name]=dict(epe=float(np.mean(ds)) if ds else None,retention=float(np.mean(rt)) if rt else None,per_window_epe=ds)
    return dict(assigned=len(sub),supported=len(v),points=sum(w['support'] for w in sub),detected=sum(w['detected'] for w in sub),
                geometric=sum(w['geometric'] for w in sub),effects=p)
def main():
    old=read(R/'train-only.json');data=[read(p) for p in sorted((R/'scores').glob('*.json'))]
    table={};summary={'assigned':len(D['clips']),'completed':len(data),'frames':len(data)*150,'threshold':TH,'native':{},'table':table}
    for d in data:
        summary['native'][d['clip']]=dict(profile=d['profile'],surface=d['surface'],seed=d['seed'],native=d['native'],ray50_90_99={k:np.quantile(d[k],[.50,.90,.99]).tolist() for k in ('ray8','ray20')},
            photometry={k:[stats([row[i] for row in seq if row[i] is not None])['mean'] for i in range(2)] for k,seq in d['photo'].items()})
    for scope in ('primary','sliding'):
        for label in ('all','high20','low20','high8'):
            dsets={}
            for d in data:
                ww=[w for w in d['windows'] if (scope=='sliding' or w['primary']) and (label=='all' or (label=='high20' and w['ray20']>=TH) or (label=='low20' and w['ray20']<TH) or (label=='high8' and w['ray8']>=TH))]
                dsets[d['clip']]=one(ww)
            group={k:sum(v[k] for v in dsets.values()) for k in ('assigned','supported','points','detected','geometric')}
            group['by_motion']=dsets
            group['effects']={k:{f:stats([v['effects'][k][f] for v in dsets.values() if v['effects'][k][f] is not None]) for f in ('epe','retention')} for k in PAIRS}
            table[scope+'/'+label]=group
    write(R/'results.json',summary)
if __name__=='__main__':main()
