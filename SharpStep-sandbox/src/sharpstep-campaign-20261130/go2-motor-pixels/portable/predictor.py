from pathlib import Path
import cv2,numpy as np,hashlib,json,pickle
from scipy.spatial.transform import Rotation as R
from prediction import prep,gyro
from landmarks import project
H=Path(__file__).resolve().parent
LAGS=np.array([0,.010,.020,.040,.080])
def read(p):return json.loads(Path(p).read_text())
def held(times,values,t):
    id=np.searchsorted(times,t,'right')-1
    assert (id>=0).all() and (times[id]<=t+1e-10).all()
    return values[id],t-times[id]

def feats(d,T):
    cut=np.asarray(T)-.0025;hist=cut[:,None]-LAGS
    imu,ia=held(d['it'],d['iv'],hist);legs,la=held(d['st'],d['legs'],hist)
    q,qa=held(d['ct'],d['cmd'],hist);old,_=held(d['ct'],d['cmd'],cut-.100);stale,sa=held(d['ct'],d['cmd'],hist-.100)
    common=np.c_[imu.reshape(len(T),-1),legs.reshape(len(T),-1),old]
    return dict(x=common,current=(q-old[:,None]).reshape(len(T),-1),stale=(stale-old[:,None]).reshape(len(T),-1),w=imu[:,0,:3],age=np.c_[ia[:,0],la[:,0],qa[:,0]],max_sensor_stamp=cut-np.minimum(np.minimum(ia[:,0],la[:,0]),qa[:,0]))

def exact(d,now,h,cut):
    now=np.atleast_1d(now).astype('f8');cut=np.broadcast_to(cut,now.shape);rotation=R.identity(len(now));steps=int(h)
    for k in range(steps):
        x=now+(k+.5)*.001;j=np.searchsorted(d['it'],np.minimum(x,cut),'right')-1;assert (j>=0).all();rotation=rotation*R.from_rotvec(d['iv'][j,:3]*.001)
    return rotation.as_rotvec()

def designmat(f,arm):
    c=np.zeros_like(f['current']) if arm=='sensor' or arm=='zero' else f[('stale' if arm in ('stale','swap') else 'current')]
    return np.column_stack((f['x'],c)).astype('f8')

def predict(M,X):return ((X-M['mu'])/M['sd']).clip(-12,12)@M['coef']+M['y']
def checksum(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def optic(p,K,angle,h,tcoef,lcoef,corr=None):
    if not len(p['xyz']):return p['uv'].copy()
    ratio=.001*h/p['dt'];shift=tcoef*p['translation']*ratio
    if corr is not None:shift=shift+corr[:3];angle=angle+corr[3:]
    return p['uv']+project(K,R.from_rotvec(angle).inv().apply(p['xyz']-shift))-project(K,p['xyz'])+lcoef*p['local']*ratio
def image_features(past_pairs,time_left,rig,d):
    t0,t1,t2=time_left;p=prep(past_pairs,rig);uv,X=p['uv'],p['xyz'];old=p['old'];good=p['good'];dt=t2-t1
    # stored velocity in rectified optical camera coordinates; gyro() accepts a native stream and axis matrix.
    gprev=gyro({'imu_t':d['it'],'gyro':d['iv'][:,:3]},t1,t2,min(t2,d['cut']),np.eye(3))
    xy=project(rig['K'][0],X) if len(X) else uv.copy();change=xy-project(rig['K'][0],gprev.apply(X)) if len(X) else uv.copy()
    local=np.where(good[:,None],uv-old-change,0);flow=np.where(good[:,None],uv-old,0)
    motion=p['motion'];trans=motion[1] if motion else np.zeros(3);prior=motion[0].as_rotvec() if motion else np.zeros(3)
    vis=np.r_[prior/dt,trans/dt,float(motion is not None),np.mean(good) if len(good) else 0,
        np.median(flow[good],0)/dt if good.any() else np.zeros(2),np.median(local[good],0)/dt if good.any() else np.zeros(2),np.median(1/X[:,2]) if len(X) else 0]
    return dict(uv=uv,xyz=X,local=local,flow=flow,dt=dt,translation=trans,prior=prior,visual=vis,probe_id=p['probes'])

class Predictor:
    def __init__(self):
        cfg=read(H/'FROZEN.json');assert checksum(H/'parameters.pkl')==cfg['sha']
        self.ang,self.direct=pickle.loads((H/'parameters.pkl').read_bytes());self.selection=cfg['selection']
    def run(self,past_pairs,left_times,right_times,rig,sensors,h):
        if h not in (20,50) or len(past_pairs)!=3:raise ValueError('Expected three chronological stereo pairs and a registered horizon')
        T=max(left_times[-1],right_times[-1]);cut=T-.0025
        d={}
        for clock,keys in [('it',('iv',)),('st',('legs',)),('ct',('cmd',))]:
            i=np.searchsorted(sensors[clock],cut,'right')
            if i<1:raise ValueError('No causal sensor prefix')
            d[clock]=sensors[clock][:i]
            for k in keys:d[k]=sensors[k][:i]
        d['cut']=cut;p=image_features(past_pairs,left_times,rig,d)
        f=feats(d,np.array([T]));fvis={**f,'x':np.column_stack([f['x'],p['visual'][None]])}
        angle=exact(d,np.array([left_times[-1]]),h,cut)[0];co=self.selection[str(h)]['coeff'];out={}
        for a in ('sensor','current','stale'):
            av=angle+predict(self.ang[h,a],designmat(f,a))[0];corr=predict(self.direct[h,a],designmat(fvis,a))[0]
            out['angular_'+a]=optic(p,rig['K'][0],av,h,*co);out['pixel_'+a]=optic(p,rig['K'][0],angle,h,*co,corr=corr)
        return p['probe_id'],out
