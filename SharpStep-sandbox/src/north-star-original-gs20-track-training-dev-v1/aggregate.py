import json,sys
from pathlib import Path
import numpy as np
from scipy.stats import t
R=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False,default=np.generic.item)+'\n')
D=load(R/'design.json');MODES=['GeomC','GeomS','GeomR','ColorC','IndR','IndS','raw','FastS','GS8']
CONTROLS=['raw','FastS','IndR','IndS','GeomR','GeomS','GS8']
def stats(xs):
 x=np.asarray([v for v in xs if v is not None]);n=len(x)
 if not n:return dict(n=0,mean=None,ci95=None)
 m=float(x.mean());w=float(t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n)) if n>1 else None
 return dict(n=n,mean=m,ci95=[m-w,m+w] if w is not None else None)
def route(z,sub):
 ww=[w for w in z['windows'] if sub=='all' or (sub=='high')==w['high']];ok=[w for w in ww if w['support']]
 ids=list(range(150)) if sub=='all' else [i for w in ww for i in range(w['first'],w['first']+12)];modes={}
 for k in MODES:
  m={f:stats([w['scores'][k][f] for w in ok])['mean'] for f in ['epe','retention']}
  m.update({f:stats([z['photos'][k][i][f] for i in ids])['mean'] for f in ['full','crop']});modes[k]=m
 return dict(clip=z['clip'],windows=len(ww),supported=len(ok),points=sum(w['support'] for w in ok),frames=len(ids),modes=modes)
def main(split):
 cases=[load(p) for p in sorted((R/'scores').glob('*.json')) if str(p.stem) in (D['validation'] if split=='validation' else [str(j) for j in range(51,61)])];assert len(cases)==10
 out={}
 for sub in ('all','high','low'):
  states=[route(z,sub) for z in cases];by={k:sum(s[k] for s in states) for k in ('windows','supported','points','frames')};by.update(tracking_states=sum(s['supported']>0 for s in states))
  means={k:{f:stats([s['modes'][k][f] for s in states]) for f in ('epe','retention','full','crop')} for k in MODES}
  pairs={}
  for a in MODES:
   for b in MODES:
    if a==b:continue
    h={}
    for f in ('epe','retention','full','crop'):
     v=[]
     for s in states:
      x=s['modes'][a][f];y=s['modes'][b][f]
      if x is not None and y is not None:v.append((y-x) if f=='epe' else (x-y))
     h[f]=stats(v)
    pairs[a+' vs '+b]=h
  out[sub]=dict(coverage=by,states=states,means=means,pairs=pairs)
 # Off-line numerical checks: R/S/C share exactly the same six cold RGB outputs with zero field.
 cold=0
 for z in cases:
  for idx,ok in enumerate(z['valid']):
   if not ok:
    h={z['photos'][k][idx]['sha'] for k in ['GeomR','GeomS','GeomC']};assert len(h)==1;cold+=1
 out['cold_equal_outputs']=cold
 out['changes']={k:{metric:float(np.mean([v[metric] for z in cases for v in z['changes'][k]])) for metric in ('mean','changed_fraction')} for k in ['GeomC','GeomS','GeomR','ColorC','IndR','IndS']}
 save(R/(split+'-results.json'),out)
 if split=='validation':
  pairs=out['high']['pairs'];g={}
  for k in CONTROLS:
   c=pairs['GeomC vs '+k]
   g[k]=dict(epe=c['epe']['mean']>=.020,lower=c['epe']['ci95'][0]>0,retention=c['retention']['mean']>=-.03,
     full=c['full']['mean']>=-.10,crop=c['crop']['mean']>=-.10)
  whole={k:out['all']['pairs']['GeomC vs '+k]['epe']['mean']>=0 for k in ('raw','FastS')}
  save(R/'gate.json',dict(open_test=all(all(m.values()) for m in g.values()) and all(whole.values()),high=g,all=whole))
 if split=='test':assert load(R/'gate.json')['open_test']
if __name__=='__main__':main(sys.argv[1])
