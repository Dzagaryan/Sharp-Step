import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2,torch
from paths import H,B,read,write
from cheap import Quick
from matched import Revalidate
from pre_head import PreHead
from reader import MEM,N
import render_tags as rt
def lane(i):
 os.sched_setaffinity(0,{26+i});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 root=B/'fast-confirm';rt.source=lambda _:root;mk=rt.boards
 def fake(cam,s,ph,st):
  params,arts,marks=mk(cam,dict(s,tag_ordinal=4),ph,st);rng=np.random.default_rng(s['seed']+177188)
  assert len(marks)==len(params)==len(arts)==4
  b=3 if int(s['clip_id'])%2==1 else 2;foils=[]
  for j,mat in enumerate(arts):
   maint=int(rng.integers(N));code=MEM[maint].ravel().copy();ix=rng.choice(36,size=b,replace=False);code[ix]=~code[ix];q=code.reshape(6,6)
   h=(rt.BOOK!=q).sum((1,2));assert int(h.min())==b and np.argmin(h)%N==maint
   mat[2:8,2:8]=q;mu=params[j,-2:].mean();params[j,-2:]=[mu*.25,mu*1.75];marks[j]['contrast']=.75
   foils.append(dict(nearest=maint,distance=b))
  write(H/'foils-truth'/(s['clip_id']+'.json'),foils);return params,arts,marks
 rt.boards=fake
 for s in read(root/'design.json')['clips'][30:60][i::3]:
  k=s['clip_id'];out=H/'foils-events'/(k+'.json')
  if out.exists():continue
  rt.render_one('foils',s);d=H/'captures/foils'/k
  if not read(d/'complete.json')['available']:write(out,dict(available=False));continue
  gt=read(d/'truth.json');f=read(H/'foils-truth'/(k+'.json'));hits={}
  with np.load(d/'observations.npz')as z:
   for m in ['raw','prehead','sharp']:
    for l in ([0] if m=='sharp' else [50,200]):
     raw=z['sharp'] if m=='sharp' else z['raw'+str(l)];sc=PreHead();ops={'direct0':Quick('1.5_0_2'),'direct2':Quick('1.5_2_1'),'track2':Revalidate()}
     # Match the zero-correction window count to the two-bit arm here (one 9-pixel window).
     ops['direct0']=Quick('1.5_0_1')
     for j,(im,ct) in enumerate(zip(raw,z['centers'])):
      im=sc.run(im,ct,l) if m=='prehead' else im
      for mode,op in ops.items():
       vals=op.step(im);ev=[]
       for v in vals:
        cen=np.mean(v['corners'],0);err=[float(np.linalg.norm(cen-np.mean(p['corner'],0))) for p in gt[j]];slot=int(np.argmin(err));ev.append(dict(id=v['id'],near_id=f[slot]['nearest'],printed_at_location=err[slot]<=max(4,.25*gt[j][slot]['side_px']),slot=slot))
       hits.setdefault(f'{m}/{mode}/{l}',[]).append(ev)
  write(out,dict(available=True,distance=f[0]['distance'],arms=hits));print('foil',k,flush=True)
def main():
 with ProcessPoolExecutor(3) as ex:list(ex.map(lane,range(3)))
 obs=[read(p) for p in (H/'foils-events').glob('*.json')];assert len(obs)==30;out={}
 for b in [2,3]:
  rows=[r for r in obs if r['available'] and r['distance']==b];tab={}
  for m in ['raw','prehead','sharp']:
   for mode in ['direct0','direct2','track2']:
    k=m+'/'+mode;ss=[sum([v for a,v in r['arms'].items() if a.rsplit('/',1)[0]==k],[]) for r in rows];e=[x for w in ss for fr in w for x in fr]
    tab[k]=dict(assigned=15,worlds=len(rows),worlds_reporting=sum(any(w) for w in ss),frames=sum(map(len,ss)),frames_reporting=sum(bool(fr) for w in ss for fr in w),reports=len(e),nearest_word_at_location=sum(v['id']==v['near_id'] and v['printed_at_location'] for v in e))
  out[str(b)]=tab
 write(H/'foils-results.json',out)
if __name__=='__main__':main()
