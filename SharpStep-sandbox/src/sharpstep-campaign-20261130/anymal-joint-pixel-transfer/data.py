from pathlib import Path
import cv2,numpy as np,sys,json,tarfile,os,pickle,hashlib,time
from scipy.spatial.transform import Rotation as R
H=Path(__file__).resolve().parent;PROJ=H.parents[2];C=PROJ/'cache/grandtour-exposure';PREV=H.parent/'physical-image-command'
sys.path[:0]=[str(PROJ),str(PROJ/'cache/grandtour-cadence/python')]
from grandtour_read import zarr_array
MISSION='2024-11-04-13-07-13'
SPEC=json.loads((PROJ/'grandtour_exposure_protocol.json').read_text())
def write(p,x):p.write_text(json.dumps(x,indent=1,allow_nan=False,default=lambda v:v.item())+'\n')
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(folder,grp,fields):
 with tarfile.open(folder/(grp+'.tar')) as t:
  return {k:zarr_array(t,grp+'/'+k) for k in fields}
def prep():
 f=C/MISSION;cam=get(f,'hdr_front',['timestamp']);t0=cam['timestamp'][0];old=np.load(PREV/'sensors'/(MISSION+'.npz'))
 a=get(f,'anymal_state_actuator',['timestamp']+[f'{i:02d}_{k}' for i in range(12) for k in ('command_position','state_joint_position','state_joint_velocity','state_joint_torque')])
 e=get(f,'stim320_imu',['timestamp','ang_vel','lin_acc']);bi=get(f,'anymal_imu',['timestamp','ang_vel','lin_acc']);cmd=get(f,'anymal_command_twist',['timestamp','angular','linear'])
 state=get(f,'anymal_state_state_estimator',['timestamp']+[x+'_wrench_force' for x in ('LF_FOOT','RF_FOOT','LH_FOOT','RH_FOOT')])
 axes=old['axes'];t=e['timestamp']-t0;v=e['ang_vel']@axes.T;step=np.diff(t);A=R.from_rotvec(v[:-1]*step[:,None]).as_matrix();m=np.empty((len(t),3,3));m[0]=np.eye(3)
 for i,inc in enumerate(A):m[i+1]=m[i]@inc
 out=dict(et=t,ev=np.c_[v,e['lin_acc']@axes.T],mat=m,bt=bi['timestamp']-t0,bv=np.c_[bi['ang_vel'],bi['lin_acc']],at=a['timestamp']-t0,st=state['timestamp']-t0,forces=np.column_stack([state[x+'_wrench_force'] for x in ('LF_FOOT','RF_FOOT','LH_FOOT','RH_FOOT')]),kt=cmd['timestamp']-t0,twist=np.column_stack([cmd['linear'][:,:2],cmd['angular'][:,2]]),cam=cam['timestamp']-t0,K=old['k'],D=old['d'])
 out['q']=np.stack([a[f'{i:02d}_command_position'] for i in range(12)],axis=1)
 out['legs']=np.column_stack([a[f'{i:02d}_{k}'] for k in ('state_joint_position','state_joint_velocity','state_joint_torque') for i in range(12)])
 for n in ('et','bt','at','st','kt','cam'):assert (np.diff(out[n])>0).all()
 np.savez(H/'signals.npz',**out)
def lkup(t,v,q):
 i=np.searchsorted(t,q,'right')-1;assert (i>=0).all();assert (t[i]<=q+1e-10).all();return v[i],q-t[i]
def at(d,q):
 q=np.asarray(q);i=np.searchsorted(d['et'],q,'right')-1;assert (i>=0).all() and (i<len(d['et'])).all()
 return d['mat'][i]@R.from_rotvec((d['ev'][i,:3]*(q-d['et'][i])[:,None]).reshape(-1,3)).as_matrix()
def feat(d,dec):
 cut=dec-.0025;hist=cut[:,None]-np.array([0,.01,.02,.04,.08])[None,:]
 ev,ea=lkup(d['et'],d['ev'],hist);bv,ba=lkup(d['bt'],d['bv'],hist);leg,la=lkup(d['at'],d['legs'],hist);forc,fa=lkup(d['st'],d['forces'],hist)
 tw,ta=lkup(d['kt'],d['twist'],hist);tw=np.where((ta<.25)[:,:,None],tw,0)
 prev,_=lkup(d['at'],d['q'],cut-.100);q,_=lkup(d['at'],d['q'],hist);stale,_=lkup(d['at'],d['q'],hist-.100)
 tr=np.flatnonzero(np.r_[False,np.any(np.diff(d['q'],axis=0)!=0,axis=1)]);ch=d['at'][tr];age=cut-ch[np.searchsorted(ch,cut,'right')-1]
 mean_w=np.mean(lkup(d['et'],d['ev'][:,:3],cut[:,None]+np.array([-.008,-.004,0]))[0],axis=1)
 return dict(imu=np.column_stack([ev.reshape(len(dec),-1),bv.reshape(len(dec),-1),tw.reshape(len(dec),-1),(ta<.25).astype(float),prev]),prop=np.column_stack([leg.reshape(len(dec),-1),forc.reshape(len(dec),-1)]),current=(q-prev[:,None,:]).reshape(len(dec),-1),stale=(stale-prev[:,None,:]).reshape(len(dec),-1),latest=ev[:,0,:3],moving=mean_w,active=(age<=.020),age=age,ok=(ea.max(1)<=.008)&(ba.max(1)<=.015)&(la.max(1)<=.015)&(fa.max(1)<=.025))
def X(f,mode,arm):
 columns=[f['imu']]
 if mode=='full':columns.append(f['prop'])
 add=np.zeros_like(f['current']) if arm in ('sensor','zero') else f['stale'] if arm in ('stale','swap') else f['current']
 return np.column_stack([*columns,add])
def fit(x,y,lam):
 mu=x.mean(0);sd=x.std(0).clip(1e-6);xx=((x-mu)/sd).clip(-12,12);yy=y.mean(0);C=xx.T@xx;C.flat[::len(C)+1]+=lam*len(x)
 return mu,sd,yy,np.linalg.solve(C,xx.T@(y-yy))
def predict(m,x):
 mu,sd,y,B=m;return ((x-mu)/sd).clip(-12,12)@B+y
def angular(d,t,f):
 cut=t-.0025;truth=R.from_matrix(np.swapaxes(at(d,cut),1,2)@at(d,t+.05)).as_rotvec();held=f['latest']*.0525
 return truth,held
def main():prep()
if __name__=='__main__':main()
