from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'go2-motor-pixels'
sys.path.insert(0,str(BASE))
from experiment import *
from prediction import gyro,reference
from landmarks import features,stereo,choose,cycle,rigid,project,group
def assigned(image):
    uv,desc=features(image)
    if not len(uv):return np.empty(0,int),np.empty((0,2),'f8')
    ev=cv2.cornerMinEigenVal(image,3);xx=np.round(uv).astype(int);quality=ev[xx[:,1].clip(0,image.shape[0]-1),xx[:,0].clip(0,image.shape[1]-1)]
    ids=[];cells={}
    for i in np.argsort(-quality,kind='stable'):
        g=group(uv[i])
        if sum(g)%2:continue
        prev=cells.setdefault(g,[])
        if len(prev)>=6:continue
        if any(np.sum((uv[i]-uv[j])**2)<16 for j in prev):continue
        ids.append(i);prev.append(i)
    ix=np.asarray(ids,dtype=int);return ix,uv[ix].astype('f8')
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
def fastheld(d,t,T,h):
    w,_=held(d['it'],d['iv'][:,:3],np.array([T-.0025]))
    return w[0]*h*.001
def spatial(p,K):
    q=bearings(p['uv'],K)
    return np.column_stack((q[:,2],q[:,0],q[:,1]))
def base(p,K,a,h,op):
    if op=='hold':return p['uv']
    if op=='cv':return p['uv']+p['flow']*h*.001/p['dt']
    v=rotmap(p['uv'],K,R.from_rotvec(a));ok=p['good']
    if op=='median':return v+(np.median(p['res'][ok],axis=0) if ok.any() else np.zeros(2))*h*.001/p['dt']
    return v+float(op)*p['res']*h*.001/p['dt']
def reference_from_previous(ids,x,st0,stn,stf,rig):
    valid=[i for i in ids if i in st0['xyz']];probe=np.array(valid,int); donors=np.array([i for i in st0['xyz'] if sum(group(st0['x'][i]))%2],int)
    if not len(probe):return np.empty(0,int),np.empty((0,2))
    loc={v:i for i,v in enumerate(ids)}
    def target(st):
        links=cycle(st0,st);pose=rigid(st0,st,links,donors,rig['K'][0]);found={}
        if pose is None:return found
        ii=np.array([v for v in probe if v in links],int)
        if not len(ii):return found
        uv=st['x'][[links[v] for v in ii]];X=np.stack([st0['xyz'][v] for v in ii])
        g=project(rig['K'][0],pose[0].apply(X)+pose[1])
        for v,y,k in zip(ii,uv,np.linalg.norm(uv-g,axis=1)<=2):
            if k:found[v]=y
        return found
    now=target(stn);future=target(stf);valid=[i for i in probe if i in now and i in future]
    return np.array([loc[i] for i in valid],int),np.asarray([future[i] for i in valid],dtype='f8').reshape(-1,2)
def archive():
    frames=[np.load(BASE/'frames'/f'{s}.npy',mmap_mode='r') for s in ('left','right')]
    idx=[np.load(BASE/'frames'/f'{s}-ids.npy') for s in ('left','right')]
    return frames,idx
def images(w,arch):
    frames,idx=arch
    return [tuple(a[np.searchsorted(ii,w[s][i])] for a,ii,s in zip(frames,idx,('left','right'))) for i in (1,2,3,4)]
