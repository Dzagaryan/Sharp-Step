import os,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2,torch
from paths import H,read,write
from reader import Reader
from processing import MODES,process_seq
CONFIG=['stock','strict','tight','clahe']
def shot(phase,key):
 d=H/'captures'/phase/key;out=H/'events'/phase/(key+'.json');res={}
 if out.exists():return
 if not read(d/'complete.json')['available']:write(out,dict(available=False));return
 if phase=='dev':requested={m:[(c,mu) for c in CONFIG for mu in ((False,True) if c not in ('stock',) else (False,))] for m in ['sharp']+MODES}
 else:
  fr=read(H/'frozen.json');requested=fr['requests']
 with np.load(d/'observations.npz') as z:
  for m in requested:
   for l in ([0] if m=='sharp' else [50,200]):
    seq=z['sharp'] if m=='sharp' else process_seq(m,z['raw'+str(l)],l,z['centers'])
    for c,mu in requested[m]:
     op=Reader(c,mu);k=f'{m}/{c}/{int(mu)}/{l}';res[k]=[op.step(v) for v in seq]
 write(out,dict(available=True,arms=res))
def one(args):
 lane,phase,items=args;os.sched_setaffinity(0,{(26,27,28)[lane]});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 for key in items:shot(phase,key);print(key,flush=True)
if __name__=='__main__':
 phase=sys.argv[1];keys=sorted(p.parent.name for p in (H/'captures'/phase).glob('*/complete.json'))
 with ProcessPoolExecutor(3) as ex:list(ex.map(one,[(i,phase,keys[i::3]) for i in range(3)]))
