from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.stats import t
R=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False,default=np.generic.item)+'\n')
D=read(R/'design.json');METHODS=D['methods'];AXES=('epe','retention','full','crop8')
def interval(x):
 x=np.array([v for v in x if v is not None],dtype='f8')
 if not len(x):return dict(states=0,mean=None,ci95=None)
 a=float(x.mean());h=float(t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else None
 return dict(states=len(x),mean=a,ci95=[a-h,a+h] if h is not None else None)
def route(q):
 ws=q['windows'];supported=[w for w in ws if w['support']];fs=q['frames'];m={}
 for k in METHODS:
  track={f:(float(np.mean([w['scores'][k][f] for w in supported])) if supported else None) for f in ('epe','retention')}
  photo={}
  for i,f in enumerate(('full','crop8')):
   x=[o['photos'][k]['photometry'][i] for o in fs];v=[h for h in x if h is not None]
   photo[f]=float(np.mean(v)) if v else None;photo[f+'_exact']=sum(h is None for h in x)
  m[k]=dict(**track,**photo)
 forward={}
 for k in ['identity','S','C','P','Z']:
  if fs:
   vv=np.mean([v['forward_mse'][k] for v in fs],axis=0)
   forward[k]=dict(rmse_full=float(np.sqrt(vv[0])),rmse_crop=float(np.sqrt(vv[1])),psnr_full=float(10*np.log10(255**2/vv[0])),psnr_crop=float(10*np.log10(255**2/vv[1])))
  else:forward[k]={f:None for f in ('rmse_full','rmse_crop','psnr_full','psnr_crop')}
 return dict(clip=q['clip'],windows=len(ws),supported=len(supported),points=sum(w['support'] for w in ws),frames=len(fs),exact_archive_windows=q['archive_matches'],methods=m,forward=forward)
def pair(states,a,b):
 d={}
 for f in AXES:
  sg=1 if f=='epe' else -1
  vals=[]
  for s in states:
   u,v=s['methods'][a][f],s['methods'][b][f]
   vals.append(sg*(u-v) if u is not None and v is not None else None)
  d[f]=interval(vals)
 return d
def distribution(x):
 x=np.asarray(x);return dict(n=len(x),mean=float(x.mean()),p50=float(np.median(x)),p95=float(np.quantile(x,.95,method='inverted_cdf')))
def main():
 results={};timing={}
 for split in ['validation','test']:
  spec=[x for x in D['jobs'] if x['split']==split];records=[read(R/'scores'/(x['clip']+'.json')) for x in spec]
  states=[route(q) for q in records];c={k:sum(s[k] for s in states) for k in ('windows','supported','points','frames')}
  c.update(total_states=len(states),assigned_states=sum(s['windows']>0 for s in states),supported_states=sum(s['supported']>0 for s in states),archive_matched_windows=sum(len(s['exact_archive_windows']) for s in states))
  contrasts={(a+'→'+b):pair(states,a,b) for a in METHODS for b in METHODS if a!=b}
  means={k:{f:interval([s['methods'][k][f] for s in states]) for f in AXES} for k in METHODS}
  forward={k:{f:interval([s['forward'][k][f] for s in states]) for f in ('rmse_full','rmse_crop','psnr_full','psnr_crop')} for k in ('identity','S','C','P','Z')}
  results[split]=dict(coverage=c,means=means,pairs=contrasts,forward=forward,states=states)
  for step in (2,4):
   fields=['raw→C'+str(step),'C'+str(step)+'→P'+str(step),'P'+str(step)+'→Z'+str(step),'Z'+str(step)+'→sharp']
   for f in ('epe','retention'):
    assert abs(sum(contrasts[k][f]['mean'] for k in fields)-contrasts['raw→sharp'][f]['mean'])<1e-9
  ref=read(R.parent/'north-star-original-motion-range-v1/results.json')['domains'][split+'/20']['stats']['high']
  hr=contrasts['raw→sharp']['epe'];assert c['windows']==ref['assigned'] and c['supported']==ref['eligible'] and c['points']==ref['points']
  assert abs(hr['mean']-ref['epe']['mean'])<1e-8
  for name in ('S','C','P','Z'):
   for n in [2,4]:
    ss=[r for specrow in spec for r in read(R/'timing'/(specrow['clip']+'.json')) if r['arm']==name and r['steps']==n]
    timing[split+'/'+name+str(n)]={kind:{f:distribution([v[f+'_'+kind+'_ms'] for v in ss]) for f in ('map','solve')} for kind in ('cpu','wall')}
    for kind in ('cpu','wall'):
     timing[split+'/'+name+str(n)][kind]['total']=distribution([v['map_'+kind+'_ms']+v['solve_'+kind+'_ms'] for v in ss])
 save(R/'results.json',results);save(R/'duration.json',timing)
if __name__=='__main__':main()
