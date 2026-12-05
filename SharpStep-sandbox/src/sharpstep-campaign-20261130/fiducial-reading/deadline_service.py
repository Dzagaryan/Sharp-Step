"""Actual 30-Hz delivery and ground-truth accounting frozen on six original development worlds."""
import os,time,sys
import cv2,numpy as np,torch
from paths import H,read,write
from cheap import Quick
import paced
from metrics import ratios,evaluate
def sum_cases(rs):
 worlds=sorted({r['key'] for r in rs});ind={k:np.sum([r['score'] for r in rs if r['key']==k],axis=0).tolist() for k in worlds}
 arr=[q for e in rs for q in e['rows']];done=[r for r in arr if 'reported' in r]
 return dict(individual=ind,overall=ratios(np.sum(list(ind.values()),axis=0)),macro=np.mean([v[1]/v[0] for v in ind.values() if v[0]]),received=len(arr),completed=len(done),timely=sum(r['status']=='timely' for r in arr),raw_p50_p95=np.quantile([(r['reported']-r['received'])/1e6 for r in done],[.5,.95]).tolist(),planned_p50_p95=np.quantile([(r['reported']-r['planned'])/1e6 for r in done],[.5,.95]).tolist())
def main():
 os.sched_setaffinity(0,{29});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 while not (H/'deadline-frozen.json').exists():time.sleep(.4)
 f=read(H/'quick-frozen.json');arms=list(dict.fromkeys([f['classical'],f['network'],'raw/stock',*list(f['chosen'].values())]));paced.Reader=lambda c,m:Quick(c)
 for i,s in enumerate(read(H/'deadline-design.json')['clips']):
  k=s['clip_id'];d=H/'captures/deadline'/k;out=H/'deadline-receipts'/(k+'.json')
  if out.exists():continue
  while not (d/'complete.json').exists():time.sleep(.4)
  if not read(d/'complete.json')['available']:write(out,dict(available=False));continue
  gt=read(d/'truth.json');rs={}
  with np.load(d/'observations.npz')as z:raw={l:z['raw'+str(l)] for l in [50,200]};ts=z['centers']
  for l,x in raw.items():
   for a in range(len(arms)):
    arm=arms[(a+i+(l==200)*2)%len(arms)];m,c=arm.split('/');r=paced.stream(x,ts,l,m,c,False,gt)
    r.update(key=k,light=l);rs[arm+'/'+str(l)]=r
  write(out,dict(available=True,arms=rs));print('timed',k,flush=True)
 from analyze import compare
 obs=[read(p) for p in sorted((H/'deadline-receipts').glob('*.json'))];assert len(obs)==30
 tab={m:sum_cases([v for o in obs if o['available'] for a,v in o['arms'].items() if a.rsplit('/',1)[0]==m]) for m in arms}
 out=dict(assigned=len(obs),available=sum(o['available'] for o in obs),classical=f['classical'],network=f['network'],methods=tab)
 def contrast(a,b):
  v=compare(tab,b,a);ok=tab[a];v['pass']=bool(v['useful']['mean']>=.05 and v['useful']['ci'][0]>0 and ok['overall']['false_frames']<=.01 and ok['overall']['corner_error']<=tab[b]['overall']['corner_error']+.25 and ok['timely']/ok['received']>=.95 and ok['raw_p50_p95'][1]<=100/3);return v
 out['network_vs_classical']=contrast(f['network'],f['classical']);out['classical_vs_stock']=contrast(f['classical'],'raw/stock')
 write(H/'deadline-results.json',out)
if __name__=='__main__':main()
