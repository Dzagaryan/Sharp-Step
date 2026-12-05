"""Frozen ridge and constant-twist physical estimators; all models consume history arrays only."""
import os,sys,hashlib,pickle
import numpy as np
from scipy.spatial.transform import Rotation as R
from signals import H,DES,HZ,read,write,digest
BANDS=['all','x','y','yaw','any','no_change']
NAMES=['physics','sensor','current','stale','shuf','simple','swap_stale','swap_shuf']
def data(name,guard):
 with np.load(H/'derived'/name/f'g{guard}.npz') as z:return dict(z)
def features(p,mode,assisted):
 # Never read y or reference pose here. Optional speed from the external system is a separate JePLO branch.
 prop=p['prop'].astype('f8');speed=p['speed'].astype('f8').copy()
 if not assisted:speed=np.concatenate([np.zeros_like(p['imu_w']),p['imu_w']],axis=2).astype('f8')
 c=p['cmd' if mode in ('current','simple','sensor','physics') else mode]
 w=speed[:,-1,3:];speed0=speed[:,-1,:3];angs=w[:,None,:]*HZ[None,:,None]
 if mode=='physics':return None,constant(speed0,angs)
 old=p['old'];v=speed.reshape(len(c),-1)
 base=[v,old] if mode=='simple' else [v,old,prop.reshape(len(c),-1)]
 if mode in ('current','stale','shuf','simple'):
  base+=[c.reshape(len(c),-1),(c-old[:,None]).reshape(len(c),-1),np.abs(c-old[:,None]).reshape(len(c),-1)]
 return np.column_stack(base),constant(speed0,angs)
def constant(v,angles):
 ro=R.from_rotvec(.5*angles.reshape(-1,3));d=ro.apply((v[:,None,:]*HZ[None,:,None]).reshape(-1,3)).reshape(angles.shape)
 return np.concatenate([d,angles],axis=2)
def fit(train,mode,assisted,lam):
 x=[];y=[];wt=[]
 for p in train:
  a,b=features(p,mode,assisted);x.append(a);y.append((p['y']-b).reshape(len(a),-1));wt.extend(np.full(len(a),1/len(a)/len(train)))
 x=np.vstack(x);y=np.vstack(y);wt=np.array(wt);mu=wt@x;std=np.sqrt(wt@(x-mu)**2).clip(1e-5);ym=wt@y;xx=((x-mu)/std).clip(-12,12)
 cov=xx.T@(wt[:,None]*xx);cov[np.diag_indices_from(cov)]+=lam
 coef=np.linalg.solve(cov,xx.T@(wt[:,None]*(y-ym)))
 return dict(mu=mu,std=std,ym=ym,coef=coef)
def predict(p,mode,assisted,m=None):
 x,b=features(p,mode,assisted)
 if m is None:return b
 return b+((((x-m['mu'])/m['std']).clip(-12,12)@m['coef']+m['ym']).reshape(b.shape))
def los(p,y):
 delta=p[:,2]-y[:,2];rot=(R.from_rotvec(p[:,2,3:]).inv()*R.from_rotvec(y[:,2,3:])).magnitude()
 return np.mean(np.sqrt((delta[:,:3]**2).sum(1)+rot**2))
def errors(p,y):
 shape=p.shape[:2];dp=np.linalg.norm(p[...,:3]-y[...,:3],axis=-1)*1000;rp=R.from_rotvec(p[...,3:].reshape(-1,3));rt=R.from_rotvec(y[...,3:].reshape(-1,3));ang=np.rad2deg((rp.inv()*rt).magnitude()).reshape(shape)
 u,v=np.meshgrid(np.linspace(-75,75,9),np.linspace(-41,41,7));r=np.stack([np.ones(63),-u.ravel()/138.,-v.ravel()/138.],1)
 def proj(g,rs,d):
  x=np.einsum('npi,nij->npj',r[None]*d-g[:,:3,None].swapaxes(1,2),rs);return -138*x[:,:,1:]/x[:,:,:1]
 out=np.empty((*shape,6));out[:,:,0]=dp;out[:,:,1]=ang
 P=p.reshape(-1,6);Y=y.reshape(-1,6);mp=rp.as_matrix();mt=rt.as_matrix()
 for k,depth in enumerate(DES['depth_m']):
  qq=np.empty(len(P))
  for i in range(0,len(P),1000):
   sl=slice(i,i+1000);a=proj(P[sl],mp[sl],depth);b=proj(Y[sl],mt[sl],depth);qq[sl]=np.linalg.norm(a-b,axis=2).mean(1)
  out[:,:,2+k]=qq.reshape(shape)
 return out
def family(kind):return [('onspeed',True)] if kind=='grandtour' else [('hardware',False),('mocap_past_speed',True)]
def train():
 selection={};bank={}
 for ds in ['grandtour','jeplo']:
  for g in DES['guard_ms']:
   tr=[data(n,g) for n in DES[ds]['train']];va=[data(n,g) for n in DES[ds]['validation']]
   for prefix,assisted in family(ds):
    label=f'{ds}/{g}/{prefix}';models={};scores={'physics':float(np.mean([los(predict(v,'physics',assisted),v['y']) for v in va]))}
    for mode in ('sensor','current','stale','shuf','simple'):
     options=[]
     for lam in DES['ridge']:
      m=fit(tr,mode,assisted,lam);sc=np.mean([los(predict(v,mode,assisted,m),v['y']) for v in va]);options.append((sc,lam,m))
     s,lam,m=min(options,key=lambda o:o[0]);models[mode]=m;scores[mode]={str(l):float(s0) for s0,l,_ in options};scores[mode]['lambda']=lam;scores[mode]['val']=float(s)
    best='sensor' if scores['sensor']['val']<=scores['physics'] else 'physics'
    bank[label]=models;selection[label]=dict(best_sensor=best,scores=scores)
 p=H/'weights.pkl';p.write_bytes(pickle.dumps(bank,protocol=4));write(H/'frozen.json',dict(selection=selection,weights_sha256=digest(p),sources_sha256={f:digest(H/f) for f in ['signals.py','forecast.py','PROTOCOL.md','design.json','audit_jeplo.py']},dev_sources={n:read(H/'derived'/n/'source.json') for ds in ('jeplo','grandtour') for s in ('train','validation') for n in DES[ds][s]}))
def summarize(p,ma,err):
 rows={}
 for n,sel in ma.items():
  if sel.any():
   rows[n]=dict(n=int(sel.sum()),mean=err[sel].mean(0).tolist(),rms=np.sqrt(np.mean(err[sel]**2,axis=0)).tolist())
  else:rows[n]=dict(n=0)
 return rows
def scoreboard(dataset,name):
 fr=read(H/'frozen.json');assert digest(H/'weights.pkl')==fr['weights_sha256']
 assert all(digest(H/k)==v for k,v in fr['sources_sha256'].items());bank=pickle.loads((H/'weights.pkl').read_bytes());rec={};paths={}
 for guard in DES['guard_ms']:
  p=data(name,guard);changed=np.abs(p['cmd'][:,-1]-p['cmd'][:,0])>=.10
  mask=dict(all=np.ones(len(changed),bool),x=changed[:,0],y=changed[:,1],yaw=changed[:,2],any=changed.any(1),no_change=~changed.any(1))
  for prefix,assisted in family(dataset):
   label=f'{dataset}/{guard}/{prefix}';ms=bank[label];key=f'{guard}/{prefix}';modes={}
   for run in NAMES:
    mode=run.replace('swap_','');weights=None if run=='physics' else ms['current' if run.startswith('swap_') else mode]
    pred=predict(p,mode,assisted,weights);modes[run]=summarize(p,mask,errors(pred,p['y']))
    if guard==5 and run in ('sensor','current','physics','stale','shuf'):paths[f'{prefix}/{run}']=pred.astype('f4')
   if guard==5:
    paths[f'{prefix}/y']=p['y'];paths[f'{prefix}/t']=p['t'];paths[f'{prefix}/changed']=changed
   rec[key]=dict(methods=modes,causal_sensor=fr['selection'][label]['best_sensor'],counts=p['n_eligible'].tolist(),max_input_age_ms=(p['ages']*1000).tolist(),mean_true_movement_mm=np.linalg.norm(p['y'][:,:,:3],axis=-1).mean(0).tolist(),mean_true_movement_deg=np.rad2deg(np.linalg.norm(p['y'][:,:,3:],axis=-1).mean(0)).tolist())
 out=H/'outcomes'/dataset;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/(name+'-paths.npz'),**paths);write(out/(name+'.json'),rec)
if __name__=='__main__':
 if sys.argv[1]=='train':train()
 else:scoreboard(*sys.argv[1:])
