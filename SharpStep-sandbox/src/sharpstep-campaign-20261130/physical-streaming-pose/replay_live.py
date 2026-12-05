"""Wall-paced physical windows. Camera and geometry share the assigned CPU affinity."""
import json,sys,cv2,queue,threading,time,os,multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from schedule_live import ROOT,write,nearest,ride_info
from live_pose import LivePose,MODES
from modules import data,geo
from streams import get_data
now=time.monotonic_ns
cpu=time.process_time_ns

def sleep_to(target):
    d=(target-now())*1.e-9
    if d>0:time.sleep(d)

def receiver(conn):
    while True:
        pose=conn.recv();stamp=now()
        if pose is None:return
        conn.send((pose[0],stamp))

class NativeStereo:
    def __init__(self,wids,d,cal,crop):
        self.wids=wids;self.d=d;self.cal=cal;self.crop=crop;self.q=[queue.Queue(),queue.Queue()]
        self.ready=[threading.Event(),threading.Event()]
        self.go=threading.Event();self.threads=[];self.diag=[{},{}]
        t=d['left_t'][wids];self.sel=[wids,nearest(d['right_t'],t[[0,12,24]])]
        for ch,s in enumerate(('left','right')):
            thread=threading.Thread(target=self.produce,args=(ch,s),daemon=True)
            thread.start();self.threads.append(thread)
        for x in self.ready:x.wait()
    def produce(self,ch,s):
        try:
            ids=self.sel[ch];clock=self.d[s+'_t'];first=int(ids[0])
            end=int(self.wids[-1]) if ch==0 else int(nearest(clock,self.d['left_t'][self.wids[-1]]))
            cap=cv2.VideoCapture(str(data.CACHE/'long'/('img_'+s+'.mp4')),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
            assert cap.isOpened() and cap.set(cv2.CAP_PROP_POS_FRAMES,first-1) and cap.grab()
            assert int(cap.get(cv2.CAP_PROP_POS_FRAMES))==first
            self.ready[ch].set();self.go.wait()
            selected=set(map(int,ids));lags=[];cost=time.thread_time_ns()
            for j in range(first,end+1):
                target=self.epoch+round((clock[j]-self.origin)*1.e9);sleep_to(target)
                assert cap.grab() and int(cap.get(cv2.CAP_PROP_POS_FRAMES))==j+1
                if j in selected:
                    ok,bgr=cap.retrieve();assert ok
                    small=cv2.resize(bgr,self.cal['size'],interpolation=cv2.INTER_AREA)
                    rect=cv2.remap(small,*self.cal['maps'][ch],cv2.INTER_LINEAR);x,y=self.crop
                    rgb=cv2.cvtColor(rect[y:y+216,x:x+384],cv2.COLOR_BGR2RGB)
                    self.q[ch].put((j,rgb))
                lags.append((now()-target)*1e-6)
            self.diag[ch]=dict(grabbed=len(lags),selected=len(ids),thread_cpu_ms=(time.thread_time_ns()-cost)*1.e-6,
                               lags=lags)
            cap.release()
        except BaseException as exc:
            self.ready[ch].set();self.q[ch].put((-1,repr(exc)))
    def start(self,epoch,origin):
        self.epoch=epoch;self.origin=origin;self.go.set()
    def get(self,i):
        j,a=self.q[0].get(timeout=60);assert j==self.sel[0][i],(j,a if j<0 else '')
        b=None
        if i in (0,12,24):
            j,b=self.q[1].get(timeout=60);assert j==self.sel[1][i//12],(j,b if j<0 else '')
        return a,b
    def close(self):
        for th in self.threads:th.join()

def run(row,mode,native,conn,w):
    ids=np.array(row['ids']);d,_,cal,rig,crop=ride_info('holdout')
    tl=d['left_t'][ids];right=nearest(d['right_t'],tl[[0,12,24]])
    tr=d['right_t'][right];release=tl.copy();release[[0,12,24]]=np.maximum(release[[0,12,24]],tr)
    ref=geo.integral(d,tl[0],tl[-1],cal['axes'][0])
    stream=NativeStereo(ids,d,cal,crop) if native else None
    fit=LivePose(mode,rig)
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
    cpu_reply=(cpu()-startcpu)*1e-6
    if native:stream.close()
    cpu_drain=(cpu()-startcpu)*1e-6
    truth=np.rad2deg(ref.magnitude());err=truth if q is None else np.rad2deg((ref.inv()*q).magnitude())
    inverse=truth if q is None else np.rad2deg((ref*q).magnitude())
    out=dict(b=row['b'],i=row['i'],j=row['j'],mode=mode,native=native,pose=payload,path=path,
             angle=truth,err=err,inverse=inverse,useful=bool(q is not None and err<=2 and err<truth and (truth<1 or err<inverse)),
             frames=frames,period_ms=(tl[-1]-tl[0])*1e3,first_right_delta_ms=(tr[0]-tl[0])*1e3,receipt_ms=(sink-stamp)*1e-6,
             p_cpu_ms=cpu_reply,p_cpu_drain_ms=cpu_drain,drain_ms=(now()-stamp)*1e-6,
             source=stream.diag if native else [],affinity=sorted(os.sched_getaffinity(0)))
    return out

def experiment(stage,lane,lanes):
    cv2.setNumThreads(1)
    rows=json.loads((ROOT/'design.json').read_text())['new']
    if stage=='native':rows=[w for w in rows if w['i']==0]
    conn,end=mp.Pipe();worker=mp.get_context('fork').Process(target=receiver,args=(end,));worker.start();end.close()
    try:
        for k,r in enumerate(rows):
            if k%lanes!=lane:continue
            native=stage=='native';modes=list(MODES);modes=modes[k%4:]+modes[:k%4]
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
