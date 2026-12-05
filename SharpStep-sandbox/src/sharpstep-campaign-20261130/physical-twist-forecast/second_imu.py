import os,sys,pickle
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial.transform import Rotation as R
from forecast import data,fit,predict,errors,summarize,BANDS
from signals import H,C,HZ,DES,OPT_FROM_FLU,read,write,read_tar,G,history,digest
def enhanced(name):
 p=data(name,5);folder=C/'grandtour-exposure'/name;ch,cam=read_tar(folder,'hdr_front',['timestamp']);sf,stream=read_tar(folder,'stim320_imu',['timestamp','ang_vel','lin_acc']);ts=stream['timestamp']-cam['timestamp'][0]
 orient=R.from_matrix(OPT_FROM_FLU.T@G(ch['transform'])[:3,:3]@G(sf['transform'])[:3,:3].T)
 w=orient.apply(stream['ang_vel']);ac=orient.apply(stream['lin_acc']);dt=np.diff(ts)
 inc=R.from_rotvec(.5*(w[:-1]+w[1:])*dt[:,None]).as_matrix();m=np.empty((len(w),3,3));m[0]=np.eye(3)
 for i in range(len(inc)):m[i+1]=m[i]@inc[i]
 t=p['t'];hist=t[:,None]-.005+[-.100,-.05,-.02,0];v,ok,_=history(ts,ts,np.c_[w,ac],hist,.012)
 fut=t[:,None]+np.r_[0.,HZ];j=(np.searchsorted(ts,fut,'right')-1).clip(0,len(ts)-2);gap=np.r_[0,np.cumsum(dt>.006)]
 keep=ok.all(1)&(fut[:,0]>=ts[0])&(fut[:,-1]<ts[-1])&(gap[j[:,-1]+1]==gap[j[:,0]])
 h=(fut-ts[j])[...,None];ea=w[j]*h+.5*(w[j+1]-w[j])/dt[j,None]*(h**2);angles=R.from_matrix(m[j].reshape(-1,3,3))*R.from_rotvec(ea.reshape(-1,3));q=angles.as_quat().reshape(len(t),5,4)
 truth=(R.from_quat(np.repeat(q[:,0],4,axis=0)).inv()*R.from_quat(q[:,1:].reshape(-1,4))).as_rotvec().reshape(-1,4,3)
 diff=(R.from_rotvec(truth[keep].reshape(-1,3)).inv()*R.from_rotvec(p['y'][keep,:,3:].reshape(-1,3))).magnitude().reshape(-1,4)*180/np.pi
 o={k:a[keep] if a.ndim and len(a)==len(t) else a for k,a in p.items()};o['prop']=np.concatenate([o['prop'],v[keep]],axis=2);o['y']=o['y'].astype('f8');o['y'][:,:,3:]=truth[keep]
 return o,(diff.mean(0),len(t),keep.sum())
def train():
 tr=[enhanced(name)[0] for name in DES['grandtour']['train']];lam=read(H/'frozen.json')['selection']['grandtour/5/onspeed']['scores']['sensor']['lambda']
 models={k:fit(tr,k,True,lam) for k in ['sensor','current','stale','shuf']};p=H/'dual-weights.pkl';p.write_bytes(pickle.dumps(models,protocol=4));write(H/'dual-freeze.json',dict(sha256=digest(p),lambda_=lam,script=digest(H/'second_imu.py')))
def one(job):
 i,n=job;os.sched_setaffinity(0,{(10,12,14)[i%3]});f=read(H/'dual-freeze.json');wp=H/'dual-weights.pkl';assert f['sha256']==digest(wp) and f['script']==digest(H/'second_imu.py');ms=pickle.loads(wp.read_bytes());p,diag=enhanced(n);y=p['y'];ch=abs(p['cmd'][:,-1]-p['cmd'][:,0])>=.1;flags=dict(all=np.ones(len(y),bool),x=ch[:,0],y=ch[:,1],yaw=ch[:,2],any=ch.any(1),no_change=~ch.any(1))
 z={}
 for k,m in ms.items():
  b=predict(p,k,True,m);z[k]=summarize(None,flags,errors(b,y))
  if k in ('current','sensor'):
   for name,sl in [('translation_only',slice(3,6)),('rotation_only',slice(0,3))]:
    pr=b.copy();pr[:,:,sl]=y[:,:,sl];z[k+'_'+name]=summarize(None,flags,errors(pr,y))
 return n,dict(evaluated=int(diag[2]),original=diag[1],mean_stim_vs_tsif_deg=diag[0].tolist(),methods=z)
def main():
 ns=DES['grandtour']['holdout']
 with ProcessPoolExecutor(3) as ex:rows=dict(ex.map(one,enumerate(ns)))
 report={}
 for g in BANDS:
  use=[r['methods'] for r in rows.values() if r['methods']['sensor'][g]['n']];l=len(use);wt=np.random.default_rng(349171).multinomial(l,[1/l]*l,20000)/l;arr={k:np.array([v[k][g]['mean'] for v in use]) for k in use[0]};test={}
  for k,ct in [('all','sensor'),('translation_only','sensor_translation_only'),('rotation_only','sensor_rotation_only'),('stale','stale'),('shuf','shuf')]:
   delta=arr[ct]-arr['current' if k in ['all','stale','shuf'] else 'current_'+k];test[k]=dict(mean=delta.mean(0).tolist(),ci=np.quantile((wt@delta.reshape(l,-1)).reshape(-1,4,6),[.025,.975],axis=0).tolist(),wins=(delta>0).sum(0).tolist())
  report[g]=dict(means={k:a.mean(0).tolist() for k,a in arr.items()},effects=test,n=sum(v['sensor'][g]['n'] for v in use),n_missions=l)
 write(H/'dual-results.json',dict(groups=report,missions=rows))
if __name__=='__main__':train() if sys.argv[1]=='train' else main()
