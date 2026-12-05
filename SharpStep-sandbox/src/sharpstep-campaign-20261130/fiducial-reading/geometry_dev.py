import os,time
import numpy as np,torch,cv2
from paths import H,read,write
from pre_head import PreHead
from geometry_reader import OPTIONS,GeometricRead
from metrics import evaluate,ratios
from render_tags import specs
def main():
 os.sched_setaffinity(0,{29});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1);rs={c:[] for c in OPTIONS};tick=time.perf_counter_ns
 for n,s in enumerate(specs('dev')):
  k=s['clip_id'];d=H/'captures/dev'/k;gt=read(d/'truth.json')
  with np.load(d/'observations.npz')as z:raw={l:z['raw'+str(l)] for l in [50,200]};ts=z['centers']
  for l,x in raw.items():
   ext=PreHead();ims=[];cost=[]
   for im,t in zip(x,ts):
    st=tick();ims.append(ext.run(im,t,l));cost.append((tick()-st)/1e6)
   for i in range(len(OPTIONS)):
    c=OPTIONS[(i+n)%len(OPTIONS)];det=GeometricRead(c);pred=[];ms=[]
    for im,ct in zip(ims,cost):
     st=tick();pred.append(det.step(im));ms.append(ct+(tick()-st)/1e6)
    v=evaluate(gt,[r if tt<=25 else [] for r,tt in zip(pred,ms)])[0];off=evaluate(gt,pred)[0];rs[c].append(dict(k=k,light=l,ms=ms,score=v.tolist(),offline=off.tolist()))
 tab={}
 for c,rr in rs.items():
  ind=[np.sum([r['score'] for r in rr if r['k']==s['clip_id']],axis=0) for s in specs('dev')];o=ratios(np.sum([r['offline'] for r in rr],axis=0));tab[c]=dict(macro=np.mean([v[1]/v[0] for v in ind if v[0]]),p95_ms=np.quantile(np.concatenate([r['ms'] for r in rr]),.95),offline=o)
 chosen=max([c for c in OPTIONS if c!='matched2' and tab[c]['offline']['false_frames']==0],key=lambda c:(tab[c]['macro'],-tab[c]['p95_ms']));gain=tab[chosen]['macro']-tab['matched2']['macro']
 write(H/'geometry-dev.json',dict(chosen=chosen,gain=gain,allows_first_look=bool(gain>=-.01),methods=tab,rows=rs))
if __name__=='__main__':main()
