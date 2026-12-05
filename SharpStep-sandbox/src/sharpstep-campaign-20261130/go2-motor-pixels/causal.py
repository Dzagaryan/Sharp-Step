"""One decision at native frame time. No future image, angular label or eligibility mask is an input."""
from bank import *
from sensor import feats,exact,designmat,predict,R
from experiment import optic,checksum
import pickle
sys.path.insert(0,str(OLD))
from prediction import prep,gyro
from landmarks import project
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
