"""Where does a temporally verified correct ID+2px disappear on the already opened deadline collection?"""
import os
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2,torch
from paths import H,read,write
from cheap import Quick
from matched import Revalidate
from pre_head import PreHead
from processing import runtime,process
from reader import MEM,N,TEMPLATE,polygon,unwrap,decode
patterns=np.concatenate([np.rot90(MEM,k,axes=(1,2)) for k in range(4)]).reshape(-1,36).astype('f4');patterns-=patterns.mean(1,keepdims=True);patterns/=np.linalg.norm(patterns,axis=1,keepdims=True)
def sample(gray,q):
 h=cv2.getPerspectiveTransform(TEMPLATE,q);pic=cv2.warpPerspective(gray,h,(50,50),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
 v=pic.reshape(10,5,10,5)[:,1:4,:,1:4].mean((1,3));x=v[2:8,2:8].reshape(-1).astype('f4');x-=x.mean();return x/max(1e-4,np.linalg.norm(x))
def soft(x):return int(np.argmax(patterns@x)%N)
def qerr(q,ref):
 return min(np.linalg.norm(np.roll(q,k,axis=0)-ref,axis=1).mean() for k in range(4))
def lane(lane):
 os.sched_setaffinity(0,{26+lane});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 for path in sorted((H/'captures/deadline').glob('*/complete.json'))[lane::3]:
  k=path.parent.name;out=H/'loss-map-worlds'/(k+'.json')
  if out.exists():continue
  if not read(path)['available']:write(out,{});continue
  gt=read(path.parent/'truth.json');table={};neg={}
  with np.load(path.parent/'observations.npz')as z:
   frames={50:z['raw50'],200:z['raw200'],0:z['sharp']};ts=z['centers']
  for m in ['raw','prehead','compact','sharp']:
   for l in ([0] if m=='sharp' else [50,200]):
    inst=PreHead() if m=='prehead' else None if m=='sharp' else runtime(m);op=Quick('1.5_2_1');track=Revalidate();hist={};stat=Counter();slices={}
    for j,(im,ct) in enumerate(zip(frames[l],ts)):
     rgb=inst.run(im,ct,l) if m=='prehead' else im if m=='sharp' else process(m,inst,im,l,ct)
     g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);big=cv2.resize(g,None,fx=op.scale,fy=op.scale,interpolation=cv2.INTER_CUBIC)
     acc,ids,rej=op.det.detectMarkers(big);allq=[(polygon(q)+.5)/op.scale-.5 for q in list(acc)+list(rej)]
     centers=np.array([v.mean(0) for v in allq]).reshape(-1,2);prods={v['id']:np.array(v['corners']) for v in track.step(rgb)}
     for tag in gt[j]:
      if not tag['eligible']:continue
      ID=tag['id'];q=polygon(tag['corner']);ss=tag['side_px'];hist.setdefault(ID,deque(maxlen=4));z=sample(g,q);hist[ID].append(z)
      sb=soft(z)==ID;fb=soft(np.mean(hist[ID],axis=0))==ID
      uv=unwrap(g,q);code=decode(uv,2) if uv is not None else None;hard=code is not None and code[:2]==(ID,0)
      hits=[allq[k] for k in np.flatnonzero(np.linalg.norm(centers-q.mean(0),axis=1)<max(4,ss*.22))];errors=[qerr(x,q) for x in hits]
      near=bool(errors) and min(errors)<=max(2,ss*.12);q2=bool(errors) and min(errors)<=2
      actual=prods.get(ID);e=float(np.linalg.norm(actual-q,axis=1).mean()) if actual is not None else 1e5;correct_id=actual is not None and np.linalg.norm(actual.mean(0)-q.mean(0))<=max(4,ss*.25)
      passed=correct_id and e<=2.
      defs=dict(eligible=1,useful=passed,actual_id=correct_id,existing_quad=near,existing_quad2=q2,gt_radius2=hard,gt_soft=sb,gt_soft_four=fb)
      if not passed:
       loss='corner_gate' if correct_id else 'existing_quad_unread' if near else 'no_quad_soft4_readable' if fb else 'no_quad_soft4_unread'
       defs[loss]=1
      for what,v in defs.items():stat[what]+=int(v)
      bucket='small' if ss<23 else 'large';s=slices.setdefault(bucket,Counter())
      for what,v in defs.items():s[what]+=int(v)
    table[f'{m}/{l}']=dict(all=dict(stat),sizes={k:dict(n) for k,n in slices.items()})
  write(out,table)
def main():
 with ProcessPoolExecutor(3) as ex:list(ex.map(lane,range(3)))
 w=[read(p) for p in (H/'loss-map-worlds').glob('*.json')];assert len(w)==30;out={}
 for m in ['raw','prehead','compact','sharp']:
  per=[]
  for world in w:
   a=Counter()
   for k,v in world.items():
    if k.split('/')[0]==m:a.update(v['all'])
   if a['eligible']:per.append(a)
  s=sum(per,Counter());out[m]=dict(totals=dict(s),rates={k:v/s['eligible'] for k,v in s.items()},macro={k:np.mean([a[k]/a['eligible'] for a in per]) for k in s})
 write(H/'loss-map.json',out)
if __name__=='__main__':main()
