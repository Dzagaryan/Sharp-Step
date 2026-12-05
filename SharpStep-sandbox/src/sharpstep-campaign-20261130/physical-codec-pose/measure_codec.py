import os,time,json,sys,multiprocessing as mp,cv2,numpy as np
from design_codec import HERE,BASE,data,ride_info,nearest,write,geo
from frontend import GrayPose
from packet_source import Channel,wait_until,mono,tcpu,threading
from replay_live import receiver

def run(row,mode,conn,expand):
    ids=np.array(row['ids']);d,_,cal,rig,crop=ride_info('holdout')
    lt,rt=d['left_t'],d['right_t'];anchor=nearest(rt,lt[ids[[0,12,24]]]);rightend=int(nearest(rt,lt[ids[-1]]))
    sel_clock=lt[ids].copy()
    paired=[0] if mode in ('raw','post-buffer') else [0,12,24]
    for i in paired:sel_clock[i]=max(sel_clock[i],rt[anchor[i//12]])
    ref=geo.integral(d,lt[ids[0]],lt[ids[-1]],cal['axes'][0])
    front=GrayPose(mode,rig);event=threading.Event()
    beg=time.process_time_ns();ch=[Channel(mode,k,data.CACHE/'long'/f'img_{name}.mp4',clock,want,end,cal,crop,expand,event)
                for k,(name,clock,want,end) in enumerate([('left',lt,ids,int(ids[-1])),('right',rt,anchor,rightend)])]
    for c in ch:
        c.ready.wait()
        if c.fail:raise RuntimeError(c.fail)
    epoch=mono()+30_000_000;origin=min(lt[ch[0].key],rt[ch[1].key])
    for c in ch:c.epoch=epoch;c.origin=origin
    event.set();frames=[]
    for i,j in enumerate(ids):
        stamp=epoch+round((sel_clock[i]-origin)*1e9);wait_until(stamp)
        a=ch[0].get(j);b=ch[1].get(anchor[i//12]) if i in paired else None
        t=mono();ct=tcpu()
        out=front.push(a,b,ch[1].rehydrate if mode=='post-buffer' else None)
        frames.append(dict(source_ms=(t-stamp)*1e-6,done_ms=(mono()-stamp)*1e-6,step_cpu_ms=(tcpu()-ct)*1e-6))
    q,path=out;rot=None if q is None else q.as_rotvec().tolist()
    conn.send((row['j'],path,rot));idx,sink=conn.recv();assert idx==row['j']
    diag=[c.close() for c in ch];done=mono();cost=(time.process_time_ns()-beg)*1e-6
    theta=np.rad2deg(ref.magnitude());err=theta if q is None else np.rad2deg((ref.inv()*q).magnitude())
    inverse=theta if q is None else np.rad2deg((ref*q).magnitude());duration=(lt[ids[-1]]-lt[ids[0]])*1000
    return dict(b=row['b'],i=row['i'],j=row['j'],mode=mode,path=path,pose=rot,err=err,angle=theta,inverse=inverse,
        useful=bool(q is not None and err<=2 and err<theta and (theta<1 or err<inverse)),receipt=(sink-stamp)*1e-6,
        drain=(done-stamp)*1e-6,all_cpu_ms=cost,window_cpu_ms=cost-sum(c['cost']['open_cpu_ms']+c['cost']['warm_thread_ms'] for c in diag),
        physical_window_ms=duration,physical_with_warm_ms=(lt[ids[-1]]-origin)*1000,trigger=front.trigger,frames=frames,source=diag)
def main(stage,lane,n):
    cv2.setNumThreads(1);gate=json.loads((HERE/'frozen.json').read_text())
    rows=json.loads((HERE/'design.json').read_text())[stage];modes=gate['modes'];con,end=mp.Pipe()
    sink=mp.get_context('fork').Process(target=receiver,args=(end,));sink.start();end.close()
    try:
        for k,r in enumerate(rows):
            if k%n!=lane:continue
            order=modes[k%len(modes):]+modes[:k%len(modes)]
            for m in order:
                dst=HERE/'results'/stage/f"{r['b']}-{r['i']}"/(m+'.json')
                if dst.exists():continue
                out=run(r,m,con,gate['representation']=='expanded');write(dst,out)
            print(stage,r['b'],r['i'],flush=True)
    finally:con.send(None);sink.join()
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
