from scorer_vo import *
from stereo_track import StereoVO,gray
from concurrent.futures import ProcessPoolExecutor
class Subset(StereoVO):
    def track(self,im,grot):
        return super().track(im,self.seed)
def work(spec):
    method,hint,backup,core=spec;os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    folder=D/'images/short-31-111';info=read(folder/'schedule.json');ts=np.array(info['times']);off=np.array(info['offset_ms'])
    ims=[np.load(folder/(side+'.npy' if method=='raw' else method+'-'+side+'.npy'),mmap_mode='r') for side in ('left','right')]
    z,c=cal('short');vo=Subset(c['K'][0],c['baseline'],.2);R=gyro_traj('short',ts,True);ref=read_lidar(ts)
    Ti=[];reason=[]
    for i,t in enumerate(ts):
        G=R[i-1].T@R[i] if i else None;vo.seed=G if hint else None
        a,b=[cv2.remap(gray(v[i]) if v.ndim==4 else v[i],*m,cv2.INTER_LINEAR) for v,m in zip(ims,c['maps'])]
        T,d=vo.push(a,b,t,abs(off[i])<=2.,G if backup else None);Ti.append(T);reason.append(d['reason'])
    out=D/'gyro-factor';out.mkdir(exist_ok=True);name=method+'-'+str(hint)+str(backup)
    np.savez(out/(name+'.npz'),T=Ti,ts=ts,reason=reason)
    write(out/(name+'.json'),evaluate(ts,np.asarray(Ti),ref,np.asarray(reason)=='ok'))
if __name__=='__main__':
    jobs=[(m,a,b,k) for (m,a,b),k in zip([(m,a,b) for m in ['raw','first_blind'] for a,b in [(1,0),(0,1)]],[7,12,13,14])]
    with ProcessPoolExecutor(4) as p:list(p.map(work,jobs))
