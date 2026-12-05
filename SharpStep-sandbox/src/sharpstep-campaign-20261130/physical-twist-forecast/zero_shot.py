import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from signals import H,DES,read,write
from forecast import data,errors,BANDS,summarize
def one(job):
 i,n=job;os.sched_setaffinity(0,{(10,12,14)[i%3]});p=data(n,5);target=p['y'];xx=p['cmd'];mask_ch=np.abs(xx[:,-1]-xx[:,0])>=.1;flags=dict(all=np.ones(len(xx),bool),x=mask_ch[:,0],y=mask_ch[:,1],yaw=mask_ch[:,2],any=mask_ch.any(1),no_change=~mask_ch.any(1))
 with np.load(H.parent/'twist-forecast/response.npz')as z:bm=z['bm']
 assert bm.shape==(3,4,6);rot=bm[:,:,3:];body=bm[:,:,:3]+np.cross(rot,p['lever']-np.array([.15,0,.15]));to_cam=p['basefromcam'];bc=np.concatenate([body@to_cam,rot@to_cam],2)
 d={k:p[k][:,-1]-p[k][:,0] for k in ('cmd','stale','shuf')};d['sign']=-d['cmd'];out={}
 with np.load(H/'outcomes'/'grandtour'/(n+'-paths.npz')) as stack:
  for base in ('physics','sensor'):
   p0=stack['onspeed/'+base];q={'baseline':summarize(None,flags,errors(p0,target))}
   for k,x in d.items():
    pred=p0+np.einsum('nj,jhk->nhk',x,bc);q[k]=summarize(None,flags,errors(pred,target))
   out[base]=q
 return n,out
def main():
 ns=DES['grandtour']['holdout']
 with ProcessPoolExecutor(3) as ex:rows=dict(ex.map(one,enumerate(ns)))
 report={}
 for base in ('physics','sensor'):
  o={}
  for g in BANDS:
   valid=[rows[n][base] for n in ns if rows[n][base]['cmd'][g]['n']];l=len(valid);wt=np.random.default_rng(349171).multinomial(l,[1/l]*l,20000)/l
   arr={k:np.array([v[k][g]['mean'] for v in valid]) for k in ('baseline','cmd','sign','stale','shuf')}
   st={}
   for k in ('baseline','sign','stale','shuf'):
    gain=arr[k]-arr['cmd'];st[k]=dict(mean=gain.mean(0).tolist(),ci=np.quantile((wt@gain.reshape(l,-1)).reshape(-1,4,6),[.025,.975],axis=0).tolist(),wins=(gain>0).sum(0).tolist())
   o[g]=dict(means={k:v.mean(0).tolist() for k,v in arr.items()},controls_minus_transferred=st,missions=l,count=sum(v['cmd'][g]['n'] for v in valid))
  report[base]=o
 write(H/'zero-shot.json',dict(table=report,missions=rows))
if __name__=='__main__':main()
