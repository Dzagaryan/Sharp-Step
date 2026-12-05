import os,time
import cv2,torch,numpy as np
from paths import H,read,write
from cheap import CONFIG,Quick
from metrics import evaluate,ratios
from processing import runtime,process
from render_tags import specs
t=time.perf_counter_ns
def main():
 os.sched_setaffinity(0,{29});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 modes=['raw','photon','four','compact'];obs={m+'/'+c:[] for m in modes for c in CONFIG}
 for i,spec in enumerate(specs('dev')):
  d=H/'captures/dev'/spec['clip_id'];gt=read(d/'truth.json')
  with np.load(d/'observations.npz')as z:raw={l:z['raw'+str(l)] for l in (50,200)};ts=z['centers']
  for m in modes:
   for l,frames in raw.items():
    inst=runtime(m);images=[];rt=[]
    for im,ct in zip(frames,ts):
     st=t();images.append(process(m,inst,im,l,ct));rt.append((t()-st)/1e6)
    for k in range(len(CONFIG)):
     c=CONFIG[(k+i)%len(CONFIG)];rd=Quick(c);de=[];pred=[]
     for x in images:
      st=t();pred.append(rd.step(x));de.append((t()-st)/1e6)
     tt=np.asarray(rt)+de;limited=[q if v<=30 else [] for q,v in zip(pred,tt)]
     obs[m+'/'+c].append(dict(world=spec['clip_id'],light=l,ms=tt.tolist(),score=evaluate(gt,limited)[0].tolist(),offline=evaluate(gt,pred)[0].tolist()))
 tab={}
 for arm,rs in obs.items():
  rr={k:np.sum([r['score'] for r in rs if r['world']==k],axis=0) for k in {r['world'] for r in rs}};tot=np.sum(list(rr.values()),axis=0);p=[r[1]/r[0] for r in rr.values() if r[0]>0]
  off=ratios(np.sum([r['offline'] for r in rs],axis=0));tab[arm]=dict(primary=float(np.mean(p)),all=ratios(tot),all_offline=off,p95=float(np.quantile(np.concatenate([r['ms'] for r in rs]),.95)))
 def score(k):return (tab[k]['primary'],-tab[k]['p95'])
 pick={m:max([q for q in tab if q.startswith(m+'/') and tab[q]['all_offline']['false_frames']<=.01],key=score) for m in modes};best=max([pick[m] for m in ['raw','photon','four']],key=score)
 write(H/'quick-frozen.json',dict(classical=best,network=pick['compact'],chosen=pick,table=tab));write(H/'quick-dev.json',obs)
if __name__=='__main__':main()
