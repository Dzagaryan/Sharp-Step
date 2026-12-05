"""Lossless extraction of the exact pre-CNN baseline in archived portable.Camera."""
import os,time,ctypes
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2,torch
from processing import runtime,process
from portable.runtime import _processor
from portable.history import History
from paths import H,read,write
from reader import Reader
from cheap import Quick
from metrics import evaluate,ratios
class PreHead:
 def __init__(self):self.photon=_processor();self.history=History()
 def run(self,frame,center,light):
  out=np.empty_like(frame);dose=light*20/8;scale=255/dose;self.photon.columns(np.ascontiguousarray(frame),scale,9*scale**2,out,216,384,1)
  return self.history.update(out,dose)
def verify():
 cam=runtime('compact');ext=PreHead();cap=[]
 orig=cam.history.update
 def extract(a,b):
  v=orig(a,b);cap.append(v.copy());return v
 cam.history.update=extract
 d=H/'captures/dev/0001';z=np.load(d/'observations.npz');errs=[]
 for im,ct in zip(z['raw50'],z['centers']):
  cam.process(im,ct,50,20);w=ext.run(im,ct,50);errs.append(int(np.max(np.abs(w.astype(int)-cap[-1]))))
 assert max(errs)==0
 write(H/'head-input-check.json',dict(max_difference_by_frame=errs,pixels=int(np.prod(z['raw50'].shape))))
def lane(i):
 os.sched_setaffinity(0,{26+i});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 for f in sorted((H/'captures/fresh').glob('*/complete.json'))[i::3]:
  k=f.parent.name;q=read(f)
  if not q['available']:continue
  gt=read(f.parent/'truth.json');out={}
  with np.load(f.parent/'observations.npz')as z:
   for l in [50,200]:
    cam=PreHead();det=Reader('tight',True);ev=[det.step(cam.run(im,t,l)) for im,t in zip(z['raw'+str(l)],z['centers'])];out[str(l)]=evaluate(gt,ev)[0].tolist()
  write(H/'head-offline'/(k+'.json'),out)
def offline():
 verify()
 with ProcessPoolExecutor(3) as ex:list(ex.map(lane,range(3)))
 ind={p.stem:np.sum(list(read(p).values()),axis=0).tolist() for p in (H/'head-offline').glob('*.json')}
 tab=read(H/'results.json')['methods'];tab['prehead']=dict(individual=ind);from analyze import compare
 write(H/'head-offline.json',dict(macro=np.mean([v[1]/v[0] for v in ind.values() if v[0]]),overall=ratios(np.sum(list(ind.values()),axis=0)),neural_vs_prehead=compare(tab,'prehead','compact/tight/1')))
def live():
 import paced
 from deadline_service import sum_cases
 from analyze import compare
 os.sched_setaffinity(0,{29});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 while not (H/'deadline-results.json').exists():time.sleep(.4)
 fr=read(H/'quick-frozen.json');c=fr['network'].split('/')[1];paced.Reader=lambda a,b:Quick(a);paced.runtime=lambda m:PreHead();paced.process=lambda m,inst,frame,light,center:inst.run(frame,center,light)
 for spec in read(H/'deadline-design.json')['clips']:
  k=spec['clip_id'];d=H/'captures/deadline'/k;out=H/'head-live-receipts'/(k+'.json')
  if out.exists():continue
  if not read(d/'complete.json')['available']:write(out,dict(available=False));continue
  gt=read(d/'truth.json');cs=[]
  with np.load(d/'observations.npz')as z:
   for l in [50,200]:
    res=paced.stream(z['raw'+str(l)],z['centers'],l,'prehead',c,False,gt);res.update(key=k,light=l);cs.append(res)
  write(out,dict(available=True,cases=cs))
 obs=[read(p) for p in (H/'head-live-receipts').glob('*.json')];assert len(obs)==30;st=sum_cases([r for o in obs if o['available'] for r in o['cases']]);tab=read(H/'deadline-results.json')['methods'];tab['prehead']=st
 write(H/'head-live.json',dict(summary=st,neural_vs_prehead=compare(tab,'prehead',fr['network'])))
if __name__=='__main__':
 import sys
 if sys.argv[1]=='offline':offline()
 else:live()
