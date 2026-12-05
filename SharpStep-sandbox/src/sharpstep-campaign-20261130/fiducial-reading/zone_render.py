import os,time
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np
from paths import H,B,read,write,digest
from reader import MEM,N
import render_tags as rt
ROOT=B/'fast-confirm'
def issue():
 rows=read(ROOT/'design.json')['clips'][:30];old=set()
 for ph in ['dev','fresh','deadline','third','geometry']:
  for p in (H/'captures'/ph).glob('*/truth.json'):old.update(m['id'] for m in read(p)[0] if m['id']>=0)
 old.update([105,111,118]);pool=np.random.default_rng(814733409).permutation(sorted(set(range(N))-old))
 zones={str(z):sorted(pool[48*z:48*z+48].tolist()) for z in range(3)};reg=dict(issued=zones,station_zone={s['clip_id']:str(i%3) for i,s in enumerate(rows)},family='OpenCV-36h11',example='48 issued item IDs per physical read zone');write(H/'issuance.json',reg);write(H/'zone-design.json',dict(clips=rows,source_design=digest(ROOT/'design.json')))
 write(H/'zone-frozen.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),issuance=digest(H/'issuance.json'),protocol=digest(H/'ZONE.md'),renderer=digest(H/'zone_render.py'),native_design=digest(H/'zone-design.json')))
 return reg,rows
def lane(job):
 i,registry,rows=job;os.sched_setaffinity(0,{26+i});cv2.setNumThreads(1);rt.source=lambda _:ROOT;mk=rt.boards
 def emit(cam,s,ph,st):
  params,arts,marks=mk(cam,dict(s,tag_ordinal=4),ph,st);rng=np.random.default_rng(s['seed']+8644232);k=s['clip_id'];z=registry['station_zone'][k];inside=rng.choice(registry['issued'][z],size=4,replace=False)
  outside=rng.choice(sum([v for w,v in registry['issued'].items() if w!=z],[]),size=3,replace=False)
  neg=int(k)%5==0;categories=['in_foil','out_foil','in_foil','out_foil'] if neg else ['valid','out_foil','in_foil','valid'];rng.shuffle(categories);meta=[]
  for j,m in enumerate(marks):
   kind=categories[j];valid=kind=='valid';ident=int(outside[j%3] if kind=='out_foil' else inside[j]);mat=rt.pattern(rng,ident,False)
   if not valid:
    q=MEM[ident].ravel().copy();ix=rng.choice(36,size=2,replace=False);q[ix]=~q[ix];q=q.reshape(6,6);h=(rt.BOOK!=q).sum((1,2));assert int(h.min())==2 and int(np.argmin(h))%N==ident;mat[2:8,2:8]=q;mu=params[j,-2:].mean();params[j,-2:]=[mu*.25,mu*1.75];m['contrast']=.75
   m['id']=ident if valid else -1;arts[j]=mat;meta.append(dict(slot=j,category=kind,nearest=ident))
  write(H/'zone-evaluator'/(k+'.json'),meta);return params,arts,marks
 rt.boards=emit
 for s in rows[i::3]:rt.render_one('zone',s);print('rendered',s['clip_id'],flush=True)
if __name__=='__main__':
 reg,rows=issue()
 with ProcessPoolExecutor(3) as ex:list(ex.map(lane,[(i,reg,rows) for i in range(3)]))
