from bank import *
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(OLD))
from prediction import prep,reference,gyro
from landmarks import project
def lane(arg):
    split,i=arg;os.sched_setaffinity(0,{(16,18,20,22)[i]});cv2.setNumThreads(1)
    data,rig=rigdata();k=rig['K'][0];axes=rig['axes'][0]
    if split=='test':assert (H/'FROZEN.json').is_file()
    frames=[np.load(H/'frames'/f'{s}.npy',mmap_mode='r') for s in ('left','right')]
    ids=[np.load(H/'frames'/f'{s}-ids.npy') for s in ('left','right')]
    windows=[w for w in read(H/'design.json')['windows'] if w['split']==split]
    for w in windows[i::4]:
        j=w['j'];pout=H/'observations'/split/f'{j}.npz';qout=H/'labels'/split/f'{j}.npz'
        if qout.is_file():continue
        pos=[np.searchsorted(v,w[s]) for v,s in zip(ids,('left','right'))]
        pairs=[tuple(a[b[t]] for a,b in zip(frames,pos)) for t in range(3)]
        p=prep(pairs,rig);uv=p['uv'];X=p['xyz'];old=p['old'];good=p['good']
        t0,t1,t2=w['t'][:3];dt=t2-t1
        gprev=gyro(data,t1,t2,min(t2,w['clock']-.0025),axes)
        proj=project(k,X) if len(X) else uv.copy();drot=proj-project(k,gprev.apply(X)) if len(X) else uv.copy()
        local=np.where(good[:,None],uv-old-drot,0)
        flow=np.where(good[:,None],uv-old,0)
        dv=np.where(p['good2'][:,None],(uv-old)/dt-(old-p['older'])/(t1-t0),0)
        motion=p['motion'];trans=motion[1] if motion else np.zeros(3);prior=motion[0].as_rotvec() if motion else np.zeros(3)
        disp=1/X[:,2] if len(X) else []
        vis=np.r_[prior/dt,trans/dt,float(motion is not None),np.mean(good) if len(good) else 0,
                  np.median(flow[good],0)/dt if good.any() else np.zeros(2),np.median(local[good],0)/dt if good.any() else np.zeros(2),np.median(disp) if len(disp) else 0.]
        pout.parent.mkdir(exist_ok=True,parents=True);np.savez(pout,uv=uv,xyz=X,local=local,flow=flow,good=good,dv=dv,dt=dt,translation=trans,prior=prior,visual=vis,probe_id=p['probes'],n_donor=len(p['donors']))
        labels={}
        for idx,hz in ((3,20),(4,50)):
            future=tuple(a[b[idx]] for a,b in zip(frames,pos))
            ii,obs,ge,n,ok=reference(p,future,rig);labels.update({f'{hz}_ids':ii,f'{hz}_observed':obs,f'{hz}_geometric':ge,f'{hz}_cycle':n,f'{hz}_poseok':ok})
        qout.parent.mkdir(exist_ok=True,parents=True);np.savez(qout,**labels)
    print(split,i,len(windows[i::4]),flush=True)
if __name__=='__main__':
    split=sys.argv[1]
    with ProcessPoolExecutor(4) as pool:list(pool.map(lane,[(split,i) for i in range(4)]))
