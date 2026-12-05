"""Receive-only feature assembly and an independent future-pose scorer for physical motion."""
from pathlib import Path
import sys,json,hashlib,tarfile,sqlite3
import numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
H=Path(__file__).resolve().parent;PROJECT=H.parents[2];C=PROJECT/'cache'
sys.path[:0]=[str(PROJECT),str(C/'grandtour-cadence/python')]
from grandtour_read import zarr_array,FEET
DES=json.loads((H/'design.json').read_text());HZ=np.array(DES['h_ms'])*.001
OPT_FROM_FLU=np.array([[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]])
def read(p):return json.loads(p.read_text())
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=1,allow_nan=False)+'\n');tmp.replace(p)
def digest(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def G(d):return transform([d['rotation'][k] for k in 'xyzw'],[d['translation'][k] for k in 'xyz'])
def transform(q,t):
 a=np.eye(4);a[:3,:3]=R.from_quat(q).as_matrix();a[:3,3]=t;return a
def read_tar(folder,group,fields):
 with tarfile.open(folder/(group+'.tar'))as f:
  attrs=json.load(f.extractfile(group+'/.zattrs'));a={k:zarr_array(f,group+'/'+k) for k in fields}
 return attrs,a
def grand(name):
 f=C/'grandtour-exposure'/name
 ca,cam=read_tar(f,'hdr_front',['timestamp']);ba,imu=read_tar(f,'anymal_imu',['timestamp','ang_vel','lin_acc']);_,cmd=read_tar(f,'anymal_command_twist',['timestamp','linear','angular'])
 fields=['timestamp','pose_orien','pose_pos','twist_lin','twist_ang','joint_positions','joint_velocities']+[s+'_'+k for s in FEET for k in ['state','wrench_force']]
 _,state=read_tar(f,'anymal_state_state_estimator',fields);t0=cam['timestamp'][0]
 bb=DES['priors']['published_box_from_base'];opt_from_base=G(ca['transform'])@transform(bb['quat_xyzw'],bb['t']);bc=np.linalg.inv(opt_from_base);rot=R.from_matrix(bc[:3,:3]@OPT_FROM_FLU)
 body_from_imu=R.from_matrix(G(ba['transform'])[:3,:3]).inv();imuval=np.c_[body_from_imu.apply(imu['ang_vel']),body_from_imu.apply(imu['lin_acc'])]
 enums=np.column_stack([state[k+'_state'] for k in FEET]);assert np.isin(enums,[0,1,2]).all()
 vals=np.column_stack([state['joint_positions'],state['joint_velocities'],*[state[k+'_wrench_force'] for k in FEET],enums==1,enums==2])
 t=state['timestamp']-t0;q=R.from_quat(state['pose_orien']);v=state['twist_lin'];w=state['twist_ang']
 for a in [t,imu['timestamp'],cmd['timestamp'],cam['timestamp']]:assert np.isfinite(a).all() and (np.diff(a)>0).all()
 common=dict(dataset='grandtour',name=name,anchors=cam['timestamp']-t0,pt=t,pos=state['pose_pos'],pr=q,st=t,srx=t,iv=imuval,it=imu['timestamp']-t0,irx=imu['timestamp']-t0,
    prop=vals,ct=cmd['timestamp']-t0,crx=cmd['timestamp']-t0,cmd=np.c_[cmd['linear'][:,:2],cmd['angular'][:,2]],v=v,w=w,lever=bc[:3,3],basefromcam=rot,span=.025,source_files=[f/(p+'.tar') for p in ['hdr_front','anymal_imu','anymal_state_state_estimator','anymal_command_twist']],age_imu=.012,age_state=.025)
 return common
def jeplo(name):
 f=C/'jeplo'/name;db=f/'rosbag.db3';pfile=H.parent/'gait-horizon/jeplo-transfer'/(name+'-source.npz')
 with np.load(pfile) as z:low=z['low'];src=z['low_src'];rx=z['low_rx']
 spec=read(H/'jeplo-fields.json')[name];off=spec['offset_from_end']
 with sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)as c:
  ident=c.execute('select id from topics where name=?',('/lowstate_stamped',)).fetchone()[0];obs=c.execute('select timestamp,substr(data,?,40) from messages where topic_id=? order by timestamp,id',(off,ident)).fetchall()
 tns=np.array([v[0] for v in obs],dtype='i8');origin=int(tns[0])-int(np.rint(rx[0]*1e9));assert np.max(abs((tns-origin)*1.e-9-rx))<1e-7
 raw=np.frombuffer(b''.join(v[1] for v in obs),'u1').reshape(-1,40)
 def com(i):return raw[:,i:i+4].copy().view('<f4').ravel()
 cmd=np.column_stack([com(20),com(4),com(8)]).astype('f8');assert np.max(abs(cmd))<=1.00001
 ref=np.loadtxt(f/'gt.txt');pt=ref[:,0]-origin*1.e-9
 lfb=transform([1,0,0,0],[-.275263,.000458,.148998]);rl=R.from_quat(ref[:,4:8]);base=ref[:,1:4]+rl.apply(lfb[:3,3]);rb=rl*R.from_matrix(lfb[:3,:3])
 can=np.arange(np.ceil(pt[0]*50)/50,pt[-1],.02)
 return dict(dataset='jeplo',name=name,anchors=can,pt=pt,pos=base,pr=rb,st=src,srx=np.maximum(src,rx),iv=low[:,:6],it=src,irx=np.maximum(src,rx),prop=low[:,6:],ct=src,crx=np.maximum(src,rx),cmd=cmd,v=None,w=None,
    lever=np.array(DES['priors']['jeplo_camera_in_base']),basefromcam=R.identity(),span=.025,source_files=[db,f/'gt.txt',pfile],age_imu=.012,age_state=.012,original_lidar_in_base=-R.from_matrix(lfb[:3,:3]).inv().apply(lfb[:3,3]))
def ensure(a):assert np.isfinite(a).all()
def history(tt,rx,v,t,maxage):
 i=np.searchsorted(rx,t,'right')-1;age=t-tt[i.clip(0)];good=(i>=0)&(age>=-1e-8)&(age<=maxage)
 assert (rx[i.clip(0)][good]<=t[good]+1e-9).all()
 return v[i.clip(0)],good,age

def reference(sig,t):
 pt=sig['pt'];query=t[:,None]+np.r_[0.,HZ];upper=np.searchsorted(pt,query);j=upper.clip(1,len(pt)-1);ok=((upper>0)&(upper<len(pt))&((pt[j]-pt[j-1])<=sig['span'])).all(1)
 # Verify gaps over the entire interval, not just endpoint interpolation brackets.
 gaps=np.r_[0,np.cumsum(np.diff(pt)>sig['span'])];ok&=gaps[j[:,0]-1]==gaps[j[:,-1]]
 x=query.clip(pt[0],pt[-1]);rot=Slerp(pt,sig['pr'])(x.ravel());base=np.column_stack([np.interp(x.ravel(),pt,y) for y in sig['pos'].T]);cam=base+rot.apply(sig['lever']);rot=rot*sig['basefromcam']
 c=cam.reshape(len(x),5,3);q=rot.as_quat().reshape(len(x),5,4);o=R.from_quat(np.repeat(q[:,0],4,axis=0))
 delta=o.inv().apply((c[:,1:]-c[:,:1]).reshape(-1,3));dr=(o.inv()*R.from_quat(q[:,1:].reshape(-1,4))).as_rotvec()
 return np.c_[delta,dr].reshape(len(x),4,6),ok

def pack(s,guard):
 t=s['anchors'];obs=t-guard/1000.;steps=np.array([-.10,-.05,-.02,0.]);hist=obs[:,None]+steps
 imu,gg,gi=history(s['it'],s['irx'],s['iv'],hist,s['age_imu']);state,ss,gs=history(s['st'],s['srx'],s['prop'],hist,s['age_state'])
 # Common prior comes from an older actual operator packet for every method.
 uold,co,ao=history(s['ct'],s['crx'],s['cmd'],obs-.25,.20);curr,cc,ac=history(s['ct'],s['crx'],s['cmd'],hist,.20)
 stale,cs,_=history(s['ct'],s['crx'],s['cmd'],hist-.25,.20)
 idx=np.arange(len(t));delay=1.+2.*(((idx*1103515245+349171)%2147483647)/2147483647.)
 shuffled,cp,_=history(s['ct'],s['crx'],s['cmd'],hist-delay[:,None],.20)
 target,go=reference(s,t);valid=gg.all(1)&ss.all(1)&cc.all(1)&cs.all(1)&cp.all(1)&co&go
 if s['v'] is None:
  pt=s['pt'];i=np.searchsorted(pt,hist,'right')-1;j=np.searchsorted(pt,hist-.040,'right')-1;valid&=(j>=0).all(1)
  i=i.clip(0,len(pt)-1);j=j.clip(0,len(pt)-2);dt=pt[i]-pt[j];valid&=((dt>.015)&(dt<.070)&(abs(hist-pt[i])<.025)).all(1)
  gaps=np.r_[0,np.cumsum(np.diff(pt)>s['span'])];valid&=(gaps[i]==gaps[j]).all(1);assert (pt[i][hist>pt[0]]<=hist[hist>pt[0]]+1.e-8).all()
  vel=s['pr'][i.ravel()].inv().apply(((s['pos'][i]-s['pos'][j])/dt.clip(.005)[...,None]).reshape(-1,3)).reshape(len(t),4,3)
  ang=imu[:,:,:3]
 else:
  vf,vs,_=history(s['st'],s['srx'],np.c_[s['v'],s['w']],hist,s['age_state']);valid&=vs.all(1);vel=vf[:,:,:3];ang=vf[:,:,3:]
 b=s['basefromcam'].inv();cb=b.apply((vel+np.cross(ang,s['lever'])).reshape(-1,3)).reshape(len(t),4,3);wb=b.apply(ang.reshape(-1,3)).reshape(len(t),4,3);wb_imu=b.apply(imu[:,:,:3].reshape(-1,3)).reshape(len(t),4,3)
 # Construct the training views before the scorer receives future labels.
 fixed=dict(t=t[valid],prop=np.concatenate([imu,state],axis=2)[valid],speed=np.concatenate([cb,wb],axis=2)[valid],imu_w=wb_imu[valid],cmd=curr[valid],old=uold[valid],stale=stale[valid],shuf=shuffled[valid],y=target[valid],
    ages=np.array([gi[valid].max(),gs[valid].max(),ac[valid].max()]),n_eligible=np.array([len(t),valid.sum(),go.sum(),gg.all(1).sum(),ss.all(1).sum(),cc.all(1).sum()]),lever=s['lever'],basefromcam=s['basefromcam'].as_matrix())
 for v in fixed.values():ensure(v)
 return fixed
def main(kind,name):
 s=(grand if kind=='grandtour' else jeplo)(name);folder=H/'derived'/name;folder.mkdir(parents=True,exist_ok=True)
 meta=dict(files={str(p.relative_to(PROJECT)):digest(p) for p in s['source_files']},command_extents=np.ptp(s['cmd'],axis=0).tolist(),command_events=np.sum(abs(np.diff(s['cmd'],axis=0))>.01,axis=0).tolist(),lever=s['lever'].tolist(),basefromcam=s['basefromcam'].as_matrix().tolist(),max_receipt_minus_source_ms=float(np.max(s['srx']-s['st'])*1000),clock_quantiles_ms={k:(1000*np.quantile(np.diff(s[k]),[0,.5,.95,.99,1])).tolist() for k in ('st','it','ct','pt')})
 for g in DES['guard_ms']:
  o=pack(s,g);np.savez_compressed(folder/f'g{g}.npz',**{k:v.astype('f4') if v.dtype==np.dtype('f8') and k!='t' else v for k,v in o.items()})
 write(folder/'source.json',meta)
if __name__=='__main__':main(*sys.argv[1:])
