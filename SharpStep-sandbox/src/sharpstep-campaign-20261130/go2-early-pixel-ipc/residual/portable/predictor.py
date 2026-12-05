from pathlib import Path
import cv2,numpy as np,pickle,json,hashlib
from scipy.spatial.transform import Rotation
R=Rotation
OUT=Path(__file__).resolve().parent
ORB=cv2.ORB_create(nfeatures=1600,nlevels=7,fastThreshold=12)
LAGS=np.array([0,.010,.020,.040,.080])
def read(p):return json.loads(Path(p).read_text())
def checksum(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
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

def designmat(f,arm):
    c=np.zeros_like(f['current']) if arm=='sensor' or arm=='zero' else f[('stale' if arm in ('stale','swap') else 'current')]
    return np.column_stack((f['x'],c)).astype('f8')

def predict(M,X):return ((X-M['mu'])/M['sd']).clip(-12,12)@M['coef']+M['y']
def features(image):
    kp,d=ORB.detectAndCompute(image,None)
    uv=np.array([k.pt for k in kp],"f4").reshape(-1,2)
    if len(uv):
        corners=uv.reshape(-1,1,2).copy(order="C")
        sub=cv2.cornerSubPix(image,corners,(3,3),(-1,-1),(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,20,.01))[:,0]
        ok=np.linalg.norm(uv-sub,axis=1)<=1.5
        uv[ok]=sub[ok]
    return uv,d

def project(k,xyz):
    y=xyz@k.T
    return y[:,:2]/np.maximum(y[:,2:],.01)
def gyro(data,start,end,limit,axes):
    # Hold the last available packet across the guard; discard all packets
    # newer than the deadline before constructing increments.
    clock=data["imu_t"]
    cap=np.searchsorted(clock,limit,"right")
    assert cap>0
    known=clock[:cap]
    a=np.searchsorted(known,start,"right")-1
    assert a>=0
    sample=np.flatnonzero((known>start)&(known<end))
    times=np.r_[start,known[sample],end]
    indices=np.r_[a,sample]
    assert known[indices].max()<=limit
    increments=Rotation.from_rotvec((data["gyro"][indices]@axes.T)*np.diff(times)[:,None]).as_matrix()
    orientation=np.eye(3)
    for v in increments:orientation=orientation@v
    return Rotation.from_matrix(orientation)
def bearings(uv,K):
    return np.c_[(uv[:,0]-K[0,2])/K[0,0],(uv[:,1]-K[1,2])/K[1,1],np.ones(len(uv))]

def rotmap(uv,K,r):
    return project(K,r.inv().apply(bearings(uv,K))) if len(uv) else uv.copy()

def lkpair(old,current,uv):
    if not len(uv):return uv.copy(),np.empty(0,bool)
    p=uv.astype('f4')[:,None];kw=dict(winSize=(17,17),maxLevel=2,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,18,.02))
    q,found,_=cv2.calcOpticalFlowPyrLK(old,current,p,None,**kw);b,back,_=cv2.calcOpticalFlowPyrLK(current,old,q,None,**kw)
    good=(found[:,0]>0)&(back[:,0]>0)&(np.linalg.norm(b[:,0]-p[:,0],axis=1)<=1.)
    return q[:,0].astype('f8'),good

def observed(old,current,uv,t0,t,T,d,K):
    x,good=lkpair(old,current,uv)
    prev=gyro(dict(imu_t=d['it'],gyro=d['iv'][:,:3]),t0,t,min(t,T-.0025),np.eye(3))
    bygyro=rotmap(uv,K,prev);now=np.where(good[:,None],x,bygyro);flow=now-uv;res=np.where(good[:,None],now-bygyro,0)
    def summary(a):
        return np.r_[np.quantile(a,[.25,.5,.75],axis=0).ravel(),np.abs(a).mean(0)] if len(a) else np.zeros(8)
    v=np.r_[summary(flow[good]),summary(res[good]),prev.as_rotvec()/(t-t0),np.mean(good) if len(good) else 0]
    return dict(uv=now,flow=flow,res=res,good=good,dt=t-t0,visual=v)

def restrict(f,mode):
    f={**f,'x':f['x'].copy()}
    if mode in ('no_legs','gyro_only'):f['x'][:,30:170]=0
    if mode in ('no_accel','gyro_only'):
        for i in range(5):f['x'][:,6*i+3:6*i+6]=0
    return f

def spatial(p,K):
    q=bearings(p['uv'],K)
    return np.column_stack((q[:,2],q[:,0],q[:,1]))

def base(p,K,a,h,op):
    if op=='hold':return p['uv']
    if op=='cv':return p['uv']+p['flow']*h*.001/p['dt']
    v=rotmap(p['uv'],K,R.from_rotvec(a));ok=p['good']
    if op=='median':return v+(np.median(p['res'][ok],axis=0) if ok.any() else np.zeros(2))*h*.001/p['dt']
    return v+float(op)*p['res']*h*.001/p['dt']
def assign_fast(img):
    uv,_=features(img)
    if not len(uv):return np.empty(0,int),np.empty((0,2),'f8')
    ev=cv2.cornerMinEigenVal(img,3);xx=np.round(uv).astype(int);scores=ev[xx[:,1].clip(0,img.shape[0]-1),xx[:,0].clip(0,img.shape[1]-1)]
    grid=np.floor(uv/60).astype(int);cell=(grid[:,1]*16+grid[:,0]).tolist();allowed=((grid[:,0]+grid[:,1])%2==0);eligible=np.flatnonzero(allowed)
    order=eligible[np.argsort(-scores[eligible],kind='stable')].tolist();xy=uv.tolist();ids=[];groups={}
    for i in order:
        num=cell[i];previous=groups.setdefault(num,[])
        if len(previous)>=6:continue
        x,y=xy[i]
        if any((x-a)*(x-a)+(y-b)*(y-b)<16 for a,b in previous):continue
        previous.append((x,y));ids.append(i)
    ix=np.asarray(ids,dtype=int);return ix,uv[ix].astype('f8')
class ResidualScorer:
    def __init__(self):
        cfg=read(OUT/'FROZEN.json');assert cfg['sha']==checksum(OUT/'parameters.pkl')
        self.models=pickle.loads((OUT/'parameters.pkl').read_bytes())
    def evaluate(self,p,d,t,T,K):
        f=feats(d,np.array([T]));vis={**f,'x':np.column_stack((f['x'],p['visual'][None]))};result={};B=spatial(p,K)
        for h in (20,50):
            w=f['w'][0]*h*.001;M=self.models[h];prior=M['prior'];rot={}
            for arm in ('sensor','current','stale','swap','zero'):
                model=prior['current' if arm in ('swap','zero') else arm];rot[arm]=w+predict(model,designmat(f,arm))[0]
            for name,(info,ww) in [(k,v) for k,v in M.items() if k!='prior']:
                kind=info['kind'];arm=info.get('arm','sensor');angle=w if kind=='simple' else (rot[arm] if kind=='angle' else rot['sensor'])
                u=base(p,K,angle,h,info['op'])
                if kind=='residual':
                    fv=restrict(vis,info['mode']);s=predict(ww['sensor'],designmat(fv,'sensor'))[0];delta=s*info['alpha']
                    if arm!='sensor':delta+=predict(ww['current' if arm in ('swap','zero') else arm],designmat(fv,arm))[0]-s
                    u=u+B@delta.reshape(3,2)
                result[f'{h}_{name}']=u
        return result

class Routed(ResidualScorer):
    def evaluate(self,p,d,t,T,K):
        result=super().evaluate(p,d,t,T,K)
        new=np.any(np.diff(d['cmd'],axis=0)!=0,axis=1)
        active=bool(np.any(new&(d['ct'][1:]>=T-.0025-.020)&(d['ct'][1:]<=T-.0025)))
        result['route_active']=np.asarray(active)
        for h in (20,50):result[f'{h}_routed']=result[f"{h}_{'motor' if active else 'ordinary'}"].copy()
        return result
