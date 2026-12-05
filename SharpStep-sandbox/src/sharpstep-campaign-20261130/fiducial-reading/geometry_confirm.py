import os,time,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np,torch,cv2
from paths import H,B,read,write,digest
from geometry_reader import GeometricRead
from pre_head import PreHead
from deadline_service import sum_cases
from analyze import compare
from reader import MEM,N
import render_tags as rt
import paced
ROOT=B/'restoration-confirm'
def design():
 old=set()
 for ph in ['dev','fresh','deadline','third']:
  for p in (H/'captures'/ph).glob('*/truth.json'):old.update(m['id'] for m in read(p)[0] if m['id']>=0)
 old.update([105,111,118]);return dict(clips=read(ROOT/'design.json')['clips'][60:90],pool=sorted(set(range(587))-old))
def lane(job):
 i,ds=job;os.sched_setaffinity(0,{26+i});cv2.setNumThreads(1);rt.source=lambda _:ROOT;mk=rt.boards
 def prepare(cam,s,ph,st):
  idx=int(s['clip_id']);negative=(idx%5==0);inputspec=dict(s,tag_ordinal=4) if negative else s
  params,arts,marks=mk(cam,inputspec,ph,st);rng=np.random.default_rng(s['seed']+5196);ids=rng.choice(ds['pool'],4,replace=False);n=0;distance=(3 if idx%10==5 else 2) if negative else None
  for j,m in enumerate(marks):
   if m['absent']:continue
   if m['id']>=0:m['id']=int(ids[j]);arts[n]=rt.pattern(rng,int(ids[j]),False)
   elif negative:
    mat=arts[n];ident=int(rng.integers(N));code=MEM[ident].ravel().copy();ix=rng.choice(36,size=distance,replace=False);code[ix]=~code[ix];q=code.reshape(6,6);assert (rt.BOOK!=q).sum((1,2)).min()==distance
    mat[2:8,2:8]=q;mu=params[n,-2:].mean();params[n,-2:]=[mu*.25,mu*1.75];m['contrast']=.75
   n+=1
  assert n==len(arts);return params,arts,marks
 rt.boards=prepare
 for s in ds['clips'][i::3]:rt.render_one('geometry',s);print('rendered',s['clip_id'],flush=True)
def render():
 f=read(H/'geometry-dev.json');assert f['allows_first_look']
 # The zero-bit direct delivered no false births for the three-bit AND two-bit dedicated stress. With no birth, LK propagation stays empty.
 stress=read(H/'foils-results.json');assert all(stress[b]['prehead/direct0']['frames_reporting']==0 for b in ['2','3'])
 ds=design();write(H/'geometry-design.json',ds);write(H/'geometry-frozen.json',dict(design=digest(H/'geometry-design.json'),selection=digest(H/'geometry-dev.json'),source=digest(H/'geometry_confirm.py'),reader=digest(H/'geometry_reader.py'),protocol=digest(H/'GEOMETRY.md'),stress_check=digest(H/'foils-results.json'),time=time.time()))
 with ProcessPoolExecutor(3) as ex:list(ex.map(lane,[(i,ds) for i in range(3)]))
def measure():
 os.sched_setaffinity(0,{29});cv2.setNumThreads(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
 while not (H/'geometry-frozen.json').exists():time.sleep(.4)
 chosen=read(H/'geometry-dev.json')['chosen'];arms=list(dict.fromkeys([chosen,'matched2','strict9']))
 paced.Reader=lambda c,m:GeometricRead(c);paced.runtime=lambda m:PreHead();paced.process=lambda m,s,im,l,t:s.run(im,t,l)
 for i,spec in enumerate(read(H/'geometry-design.json')['clips']):
  k=spec['clip_id'];d=H/'captures/geometry'/k;out=H/'geometry-receipts'/(k+'.json')
  if out.exists():continue
  while not (d/'complete.json').exists():time.sleep(.4)
  if not read(d/'complete.json')['available']:write(out,dict(available=False));continue
  gt=read(d/'truth.json');rs={}
  with np.load(d/'observations.npz')as z:raw={l:z['raw'+str(l)] for l in [50,200]};ts=z['centers']
  for l,x in raw.items():
   for a in range(len(arms)):
    m=arms[(a+i+(l==200))%len(arms)];r=paced.stream(x,ts,l,'prehead',m,True,gt);r.update(key=k,light=l);rs[f'{m}/{l}']=r
  write(out,dict(available=True,arms=rs));print('timed',k,flush=True)
 obs=[read(p) for p in (H/'geometry-receipts').glob('*.json')];assert len(obs)==30
 tab={m:sum_cases([v for o in obs if o['available'] for a,v in o['arms'].items() if a.rsplit('/',1)[0]==m]) for m in arms}
 controls={m:compare(tab,m,chosen)['useful'] for m in arms if m!=chosen};neg={}
 for m in arms:
  bygroup={}
  for k,s in [('three',5),('two',0)]:
   t=[c['score'] for o in obs if o['available'] for a,c in o['arms'].items() if a.rsplit('/',1)[0]==m and int(c['key'])%10==s]
   v=np.sum(t,axis=0);bygroup[k]=dict(worlds=len(t)//2,frames=v[6],frames_false=v[5],outputs=v[7])
  neg[m]=bygroup
 v=tab[chosen];g=controls['matched2'];fo=neg[chosen]['three'];ok=g['mean']>=.05 and g['ci'][0]>0 and fo['frames_false']/fo['frames']<=.01
 write(H/'geometry-results.json',dict(chosen=chosen,assigned=30,available=sum(o['available'] for o in obs),methods=tab,compared_to=controls,foils=neg,meets_gain_gate=bool(ok)))
if __name__=='__main__':render() if sys.argv[1]=='render' else measure()
