from data import *
def reg():return (.01,.03,.1,.3)
def chrono(d):
 start=max(v[0] for v in (d['et'],d['bt'],d['at'],d['kt'],d['st']));end=min(v[-1] for v in (d['et'],d['bt'],d['at'],d['st']))
 return np.arange(max(start+.25,140.),end-.15,.02),np.arange(75,135,.02)
def maes(truth,p,mask):
 return float(np.mean((R.from_rotvec(truth[mask]).inv()*R.from_rotvec(p[mask])).magnitude())*180/np.pi)
def optical_weight():
 scores={}
 for tag in SPEC['train']:
  if tag==MISSION:continue
  f=np.load(PREV/'inputs/pre50'/f'{tag}.npz');v=np.load(PREV/'labels'/f'{tag}.npz')
  m=v['valid']&(np.abs((4*v['xy'][:,:,1]+1.5-640)*.000025)<=.005)&f['valid'][:,None];y=v['target']
  rr=(f['base']-f['gyro'])/.7
  r={}
  for a in (0.,.5,.7,1.):
   er=.4*np.linalg.norm(v['xy']+f['gyro']+a*rr-y,axis=2)
   n=m.sum(1);r[a]=float(np.mean((m*er).sum(1)[n>0]/n[n>0]))
  scores[tag]=r
 coeff=min((0.,.5,.7,1.),key=lambda a:sum(r[a] for r in scores.values()))
 return coeff,scores
def train():
 d=dict(np.load(H/'signals.npz'));tt,tv=chrono(d);tr=feat(d,tt);va=feat(d,tv);y,r0=angular(d,tt,tr);z,v0=angular(d,tv,va);ok=tr['ok'];valid=va['ok'];scores={};models={}
 for mode in ('full','no_legs'):
  for lam in reg():
   name=mode+'/'+str(lam)
   s=fit(X(tr,mode,'sensor')[ok],(y-r0)[ok],lam);scores[name]=maes(z,v0+predict(s,X(va,mode,'sensor')),valid);models[name]=s
 scores['held']=maes(z,v0,valid);scores['recent_mean']=maes(z,va['moving']*.0525,valid)
 best=min(scores,key=scores.get);sb=min(models,key=scores.get);mode,lam=sb.split('/');lam=float(lam);models={'sensor':models[sb]}
 for arm in ('current','stale'):models[arm]=fit(X(tr,mode,arm)[ok],(y-r0)[ok],lam)
 a,surface=optical_weight();p=H/'parameters.pkl';p.write_bytes(pickle.dumps(models,protocol=4))
 write(H/'FROZEN.json',dict(utc=time.strftime('%FT%TZ',time.gmtime()),sha256=sha(p),source={f:sha(H/f) for f in ('PROTOCOL.md','data.py','experiment.py')},best=best,matched=sb,selected_mode=mode,lambda_=lam,visual_residual_weight=a,other_train_site_scores=surface,gyro_val_deg=scores,angular_train=dict(n=int(ok.sum()),assigned=len(tt),time=[float(tt[0]),float(tt[-1])]),angular_val=dict(n=int(valid.sum()),assigned=len(tv),time=[float(tv[0]),float(tv[-1])])))
def out():
 spec=read(H/'FROZEN.json');assert spec['sha256']==sha(H/'parameters.pkl');models=pickle.loads((H/'parameters.pkl').read_bytes());d=dict(np.load(H/'signals.npz'))
 z=np.load(PREV/'labels'/f'{MISSION}.npz');prior=np.load(PREV/'inputs/pre50'/f'{MISSION}.npz')
 src=d['cam'][101:700];dec=src+.050;end=src+.100;cut=dec-.0025;f=feat(d,dec);held=f['latest']*.0525
 angles={a:held+predict(models[a if a in models else 'current'],X(f,spec['selected_mode'],a)) for a in ('current','sensor','stale','swap','zero')}
 angles['held']=held;angles['recent_mean']=f['moving']*.0525;standard=spec['best'] if spec['best'] in ('held','recent_mean') else 'sensor'
 angles['ordinary']=angles[standard];angles['routed']=np.where(f['active'][:,None],angles['current'],angles[standard]);K=d['K'];di=d['D'];shared=(prior['base']-prior['gyro'])/.7;alpha=spec['visual_residual_weight']
 ids=np.arange(101,700);p=np.asarray(z['xy'],float);has=z['has'];G=[];names=list(angles)+['old_gyro_flow','old_gyro','visual_cv','hold','late_full_gyro'];output={n:[] for n in names}
 def rays(x):
  val=cv2.fisheye.undistortPoints(x[:,None],K,di)[:,0]
  return np.column_stack((val,np.ones(len(x))))
 def proj(X):return cv2.fisheye.projectPoints(X[:,None],np.zeros(3),np.zeros(3),K,di)[0][:,0]
 for i,xy in enumerate(p):
  shift=(4*xy[:,1]+1.5-640)*.000025;S=src[i]+shift;target=end[i]+shift
  assert S.max()<=cut[i]
  A=at(d,S);C=at(d,np.asarray([cut[i]]))[0];ray=rays(xy);q=proj(ray)
  for n,a in angles.items():
   future=C@R.from_rotvec(a[i][None,:]*((target-cut[i])/.0525)[:,None]).as_matrix()
   new=np.einsum('nij,nj->ni',np.swapaxes(future,1,2)@A,ray);t=xy+proj(new)-q+alpha*shared[i];output[n].append(t)
  v=at(d,target);cv=proj(np.einsum('nij,nj->ni',np.swapaxes(v,1,2)@A,ray))
  output['late_full_gyro'].append(xy+cv-q+alpha*shared[i])
  for n,flow in [('old_gyro_flow',prior['gyro'][i]+alpha*shared[i]),('old_gyro',prior['gyro'][i]),('visual_cv',prior['cv'][i]),('hold',0)]:output[n].append(xy+flow)
 for n in names:output[n]=np.stack(output[n])
 save={f'pred_{n}':v.astype('f4') for n,v in output.items()}
 actual_row=(4*z['target'][:,:,1]+1.5-640)*.000025
 y=z['target'];row=(4*p[:,:,1]+1.5-640)*.000025;clock=d['cam'][102:701,None]+actual_row-dec[:,None];ok=f['ok']&prior['valid'];valid=z['valid']&has&ok[:,None]
 np.savez_compressed(H/'point-forecasts.npz',initial=p,measured=y,has=has,verified=valid,central=(abs(row)<=.005),source_s=src,cutoff_s=cut,decision_s=dec,nominal_target_end_s=end,true_target_row_minus_decision_s=clock,active=f['active'],age=f['age'],sensor_valid=ok,**save)
if __name__=='__main__':train() if sys.argv[1]=='train' else out()
