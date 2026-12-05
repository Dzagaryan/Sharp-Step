from io_vo import *
from stereo_track import StereoVO,gray
import argparse
from concurrent.futures import ProcessPoolExecutor
def one(job):
    ride,a,b,kind,hz,refresh,assisted,core,stage=job;os.sched_setaffinity(0,{core});cv2.setNumThreads(1)
    from scorer_vo import gyro_traj
    folder=D/'images'/label(ride,a,b)
    while not (folder/'left.npy').is_file() or not (folder/'right.npy').is_file():time.sleep(1)
    info=read(folder/'schedule.json');indices=np.arange(len(info['times']))[::20//hz];z,c=cal(ride);ts=np.asarray(info['times'])[indices];offset=np.asarray(info['offset_ms'])[indices]
    dest=D/stage/f'{ride}-{a}-{b}-{kind}-{hz}-{refresh}-{int(assisted)}.npz'
    if dest.exists():return
    if kind=='raw':
        src=[np.load(folder/(side+'.npy'),mmap_mode='r') for side in ('left','right')]
    else:
        paths=[folder/(kind+'-'+side+'.npy') for side in ('left','right')]
        while not all(p.is_file() for p in paths):time.sleep(1)
        src=[np.load(p,mmap_mode='r') for p in paths]
    gr=gyro_traj(ride,ts,True) if assisted else None;vo=StereoVO(c['K'][0],c['baseline'],refresh)
    out=[];diag=[]
    for j,k in enumerate(indices):
        im=[cv2.remap(gray(v[k]) if v.ndim==4 else v[k],*maps,cv2.INTER_LINEAR) for v,maps in zip(src,c['maps'])]
        gg=gr[j-1].T@gr[j] if assisted and j else None;T,rec=vo.push(*im,ts[j],abs(offset[j])<=2.,gg)
        out.append(T);diag.append(rec)
    dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp.npz')
    np.savez(tmp,ts=ts,T=out,frame_ids=np.asarray(info['left'])[indices],offset_ms=offset,**{k:[v[k] for v in diag] for k in diag[0]});tmp.replace(dest);print(dest.name,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage');a.add_argument('ride');a.add_argument('start',type=int);a.add_argument('end',type=int);a.add_argument('--methods',nargs='+',default=['raw']);a.add_argument('--hz',nargs='+',type=int,default=[10,20]);a.add_argument('--refresh',nargs='+',type=float,default=[.2,.4]);a.add_argument('--gyro',nargs='+',type=int,default=[0]);a.add_argument('--cores',nargs='+',type=int,default=[1,3,5,7]);v=a.parse_args()
    jobs=[(v.ride,v.start,v.end,m,hz,r,bool(g)) for m in v.methods for hz in v.hz for r in v.refresh for g in v.gyro]
    with ProcessPoolExecutor(len(v.cores)) as pool:list(pool.map(one,[(*j,v.cores[i%len(v.cores)],v.stage) for i,j in enumerate(jobs)]))
