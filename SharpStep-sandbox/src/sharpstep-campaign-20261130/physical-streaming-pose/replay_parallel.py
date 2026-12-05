import time
from replay_live import (NativeStereo,receiver,now,cpu,sleep_to,ride_info,nearest,geo,json,sys,cv2,np,os,mp,ROOT,get_data,write)
from parallel_live import ParallelPose
MODES=('light-2','eager-2')

def run(row,mode,native,conn,w):
    ids=np.array(row['ids']);d,_,cal,rig,crop=ride_info('holdout')
    tl=d['left_t'][ids];right=nearest(d['right_t'],tl[[0,12,24]])
    tr=d['right_t'][right];release=tl.copy();release[[0,12,24]]=np.maximum(release[[0,12,24]],tr)
    ref=geo.integral(d,tl[0],tl[-1],cal['axes'][0])
    fit=ParallelPose(mode,rig)
    stream=NativeStereo(ids,d,cal,crop) if native else None
    origin=min(tl[0],tr[0]);epoch=now()+25_000_000
    startcpu=cpu()
    if native:stream.start(epoch,origin)
    frames=[]
    for i,ts in enumerate(release):
        stamp=epoch+round((ts-origin)*1.e9);sleep_to(stamp)
        if native:a,b=stream.get(i)
        else:a,b=w['L'][i+3],w['R'][i][-1] if i in w['R'] else None
        t=now();ct=time.thread_time_ns();r=fit.push(a,b)
        done=now()
        frames.append(dict(lag=(done-stamp)*1e-6,work=(done-t)*1e-6,thread_cpu=(time.thread_time_ns()-ct)*1e-6,
                           spacing=(release[i+1]-ts)*1e3 if i<36 else 1000/30,arr=(t-stamp)*1e-6))
    q,path=r;payload=None if q is None else q.as_rotvec().tolist()
    conn.send((row['j'],path,payload));idx,sink=conn.recv();assert idx==row['j']
    cpu_reply=(cpu()-startcpu)*1e-6+fit.used()
    if native:stream.close()
    worker_end,worker_ms=fit.finish()
    cpu_drain=(cpu()-startcpu)*1e-6+worker_ms
    truth=np.rad2deg(ref.magnitude());err=truth if q is None else np.rad2deg((ref.inv()*q).magnitude())
    inverse=truth if q is None else np.rad2deg((ref*q).magnitude())
    out=dict(worker_cpu_ms=worker_ms,worker_lag_ms=(worker_end-stamp)*1e-6,b=row['b'],i=row['i'],j=row['j'],mode=mode,native=native,pose=payload,path=path,
             angle=truth,err=err,inverse=inverse,useful=bool(q is not None and err<=2 and err<truth and (truth<1 or err<inverse)),
             frames=frames,period_ms=(tl[-1]-tl[0])*1e3,first_right_delta_ms=(tr[0]-tl[0])*1e3,receipt_ms=(sink-stamp)*1e-6,
             p_cpu_ms=cpu_reply,p_cpu_drain_ms=cpu_drain,drain_ms=(now()-stamp)*1e-6,
             source=stream.diag if native else [],affinity=sorted(os.sched_getaffinity(0)))
    return out

def experiment(stage,lane,lanes):
    cv2.setNumThreads(1)
    rows=json.loads((ROOT/'design.json').read_text())['new']
    if stage=='native2':rows=[w for w in rows if w['i']==0]
    conn,end=mp.Pipe();worker=mp.get_context('fork').Process(target=receiver,args=(end,));worker.start();end.close()
    try:
        for k,r in enumerate(rows):
            if k%lanes!=lane:continue
            native=stage=='native2';modes=list(MODES);modes=modes[k%2:]+modes[:k%2]
            base=ROOT/'results'/stage/f"{r['b']}-{r['i']}"
            if all((base/(m+'.json')).exists() for m in modes):continue
            t=now();w=None if native else get_data('holdout',r);prep=(now()-t)*1e-6
            for mode in modes:
                dest=base/(mode+'.json')
                if dest.exists():continue
                out=run(r,mode,native,conn,w);out['preload_ms']=prep;write(dest,out)
            print(stage,r['b'],r['i'],flush=True)
    finally:
        conn.send(None);worker.join()
if __name__=='__main__':experiment(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
