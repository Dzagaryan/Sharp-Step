import os
from concurrent.futures import ProcessPoolExecutor
from signals import DES,H,read,write
from forecast import NAMES,BANDS,data,fit,predict,errors,summarize
import numpy as np
from scipy.spatial.transform import Rotation as R
def subset(p,mask):
 n=len(mask);return {k:v[mask] if v.ndim and len(v)==n else v for k,v in p.items()}
def execute(i):
 os.sched_setaffinity(0,{(10,12,14)[i%3]});p=data('EIL_Box',5);t=p['t'];breaks=np.linspace(t.min(),t.max()+1.e-5,9);lo,hi=breaks[i:i+2];train=(t<lo-3.5)|(t>hi+3.5);test=(t>=lo)&(t<hi);a=subset(p,train);b=subset(p,test);assert np.min(abs(a['t'][:,None]-np.array([lo,hi])))>=3.5
 ch=np.abs(b['cmd'][:,-1]-b['cmd'][:,0])>=.1;ms=dict(all=np.ones(len(ch),bool),x=ch[:,0],y=ch[:,1],yaw=ch[:,2],any=ch.any(1),no_change=~ch.any(1))
 old=read(H/'frozen.json')['selection'];results={};source_in_base=np.array([.275263,.000458,.148998]);off=source_in_base-p['lever'];y=b['y'][:,2];center_ref=y[:,:3]+R.from_rotvec(y[:,3:]).apply(off)-off
 for mode,assist in [('hardware',False),('mocap_past_speed',True)]:
  st=old['jeplo/5/'+mode];models={n:fit([a],n,assist,st['scores'][n]['lambda']) for n in ('sensor','current','stale','shuf','simple')};z={}
  for n in NAMES:
   view=n.replace('swap_','');weights=None if n=='physics' else models['current' if n.startswith('swap_') else n]
   pred=predict(b,view,assist,weights);err=errors(pred,b['y']);z[n]=summarize(b,ms,err)
   pr=pred[:,2];center=pr[:,:3]+R.from_rotvec(pr[:,3:]).apply(off)-off;mm=1000*np.linalg.norm(center-center_ref,axis=1)
   for g,flags in ms.items():
    if flags.any():z[n][g]['lidar_center_mm']=float(mm[flags].mean())
  results[mode]=z
 return dict(block=i,train=int(train.sum()),test=int(test.sum()),time_range_s=[lo,hi],results=results)
def main():
 with ProcessPoolExecutor(3) as pool:rows=list(pool.map(execute,range(8)))
 summary={}
 for mode in rows[0]['results']:
  report={}
  for g in BANDS:
   eligible=[s['results'][mode] for s in rows if s['results'][mode]['sensor'][g]['n']];counts=[s['sensor'][g]['n'] for s in eligible]
   if not counts:report[g]=dict(n=0);continue
   means={n:np.array([s[n][g]['mean'] for s in eligible]) for n in NAMES};ref=means['sensor']
   report[g]=dict(n=sum(counts),blocks=len(counts),counts=counts,mean={n:v.mean(0).tolist() for n,v in means.items()},win_vs_sensor=((ref-means['current'])>0).sum(0).tolist(),pooled={n:np.average(v,axis=0,weights=counts).tolist() for n,v in means.items()},
      lidar100_mean_mm={n:np.mean([s[n][g]['lidar_center_mm'] for s in eligible]) for n in NAMES},
      individual_block_deltas_100=(ref-means['current'])[:,2].tolist())
  summary[mode]=report
 write(H/'active-qualisys.json',dict(summary=summary,blocks=rows))
if __name__=='__main__':main()
