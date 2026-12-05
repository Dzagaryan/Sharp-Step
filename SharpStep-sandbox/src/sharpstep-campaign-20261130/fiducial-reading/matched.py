import os
import numpy as np,torch,cv2
from paths import H,read,write
from cheap import Quick
from reader import flow,unwrap,decode,polygon,output,MEM
from pre_head import PreHead
from deadline_service import sum_cases
from analyze import compare
import paced
from processing import runtime,process
class Revalidate:
 def __init__(self):
  self.det=Quick('1.5_2_1');self.records={};self.previous=None
 def step(self,im):
  current=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);raw=self.det.step(im);now={r['id']:(polygon(r['corners']),0) for r in raw}
  for ident,(old,age) in self.records.items():
   if ident in now or age>=2:continue
   new=flow(self.previous,current,old)
   if new is None:continue
   a=unwrap(current,new);b=unwrap(self.previous,old)
   if a is None or b is None:continue
   hit=decode((a+b)*.5,2)
   if hit is None or hit[:2]!=(ident,0) or ((a>.5)!=MEM[ident]).sum()>4:continue
   raw.append(output(ident,new,'lk_two_cells'));now[ident]=(new,age+1)
  self.records=now;self.previous=current;return raw
def run():
 os.sched_setaffinity(0,{29});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 paced.Reader=lambda c,m:Revalidate() if m else Quick('1.5_2_1')
 paced.runtime=lambda m:PreHead() if m=='prehead' else runtime(m)
 paced.process=lambda m,s,im,l,t:s.run(im,t,l) if m=='prehead' else process(m,s,im,l,t)
 arms=[(m,mu) for m in ['raw','photon','four','prehead','compact'] for mu in [False,True]]
 for i,spec in enumerate(read(H/'deadline-design.json')['clips']):
  k=spec['clip_id'];d=H/'captures/deadline'/k;out=H/'matched-receipts'/(k+'.json')
  if out.exists():continue
  if not read(d/'complete.json')['available']:write(out,dict(available=False));continue
  gt=read(d/'truth.json');rs={}
  with np.load(d/'observations.npz')as z:raw={l:z['raw'+str(l)] for l in [50,200]};ts=z['centers']
  for l,x in raw.items():
   for a in range(len(arms)):
    m,mu=arms[(a+i+(l==200)*3)%len(arms)];r=paced.stream(x,ts,l,m,'matched',mu,gt);r.update(key=k,light=l);rs[f'{m}/{int(mu)}/{l}']=r
  write(out,dict(available=True,arms=rs));print('timed',k,flush=True)
 obs=[read(p) for p in (H/'matched-receipts').glob('*.json')];assert len(obs)==30
 tab={m+'/'+str(int(mu)):sum_cases([v for o in obs if o['available'] for a,v in o['arms'].items() if a.rsplit('/',1)[0]==m+'/'+str(int(mu))]) for m,mu in arms}
 controls={a+' vs '+b:compare(tab,b,a)['useful'] for a in tab for b in tab if a!=b}
 write(H/'matched-results.json',dict(methods=tab,comparisons=controls))
if __name__=='__main__':run()
