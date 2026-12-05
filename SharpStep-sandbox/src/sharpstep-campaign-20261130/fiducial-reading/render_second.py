"""New radiometry and disjoint printed codes on separate, actually recorded native trajectories."""
import os,time
from concurrent.futures import ProcessPoolExecutor
import numpy as np,cv2
from paths import H,B,read,write,digest
import render_tags as rt
ROOT=B/'restoration-confirm'
def design():
 old=set()
 for phase in ['dev','fresh']:
  for p in (H/'captures'/phase).glob('*/truth.json'):old.update(m['id'] for m in read(p)[0] if m['id']>=0)
 old.update([105,111,118]);pool=sorted(set(range(587))-old)
 prev={s['seed'] for ph in ['fresh','dev'] for s in rt.specs(ph)};prevscenes={s['scene_seed'] for ph in ['fresh','dev'] for s in rt.specs(ph)}
 rows=read(ROOT/'design.json')['clips'][:30];assert not({r['seed'] for r in rows}&prev) and not ({r['scene_seed'] for r in rows}&prevscenes)
 return dict(pool=pool,clips=rows,source_design_sha256=digest(ROOT/'design.json'),previous_ids=sorted(old))
def lane(job):
 i,ds=job;os.sched_setaffinity(0,{26+i});cv2.setNumThreads(1)
 rt.source=lambda _:ROOT;mk=rt.boards
 def permute(cam,s,ph,st):
  params,arts,marks=mk(cam,s,ph,st)
  rng=np.random.default_rng(s['seed']+5196);new=rng.choice(ds['pool'],4,replace=False);n=0
  for j,m in enumerate(marks):
   if m['absent']:continue
   if m['id']>=0:
    m['id']=int(new[j]);arts[n]=rt.pattern(rng,int(new[j]),False)
   n+=1
  assert n==len(arts)
  return params,arts,marks
 rt.boards=permute
 for s in ds['clips'][i::3]:rt.render_one('deadline',s);print('rendered',s['clip_id'],flush=True)
if __name__=='__main__':
 ds=design();write(H/'deadline-design.json',ds)
 while not (H/'quick-frozen.json').exists():time.sleep(.4)
 write(H/'deadline-frozen.json',dict(selection=digest(H/'quick-frozen.json'),design=digest(H/'deadline-design.json'),protocol=digest(H/'DEADLINE-PROTOCOL.md'),reader=digest(H/'cheap.py'),renderer=digest(H/'render_second.py'),wall=time.time()))
 with ProcessPoolExecutor(3) as ex:list(ex.map(lane,[(i,ds) for i in range(3)]))
