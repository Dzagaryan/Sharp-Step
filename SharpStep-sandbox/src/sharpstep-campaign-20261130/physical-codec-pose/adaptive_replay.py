"""A proved full-track loss can wake the right compressed stream before the last image."""
import os,sys,cv2,time,json,threading,multiprocessing as mp,zlib
import numpy as np
from design_codec import HERE,data,geo,ride_info,nearest,write
from packet_source import Channel,mono,tcpu,wait_until
from frontend import Layer
from replay_live import receiver

class RightReplay:
    def __init__(self,channel):
        self.c=channel;self.worker=None;self.events={12:threading.Event(),24:threading.Event()};self.images={}
    def start(self):
        if self.worker is None:
            self.worker=threading.Thread(target=self.work,daemon=True);self.worker.start()
    def work(self):
        c=self.c;i=0;cost=tcpu()
        try:
            while True:
                if i>=len(c.saved):
                    if c.fail:raise RuntimeError(c.fail)
                    if c.past.is_set():break
                    time.sleep(.0005);continue
                j,pkt,size=c.saved[i];i+=1;want=j in c.goal
                img=c.dec.consume(pkt,want);c.consumed.append(j);c.dec_bytes+=size
                if want:
                    step=c.goal[j]*12;out=c.project(img);c.crc[str(j)]=zlib.crc32(out);c.output.append(j)
                    self.images[step]=out;self.events[step].set()
            assert set(self.images)=={12,24}
        except BaseException as e:
            c.fail=repr(e)
            for e in self.events.values():e.set()
        c.stat['restore_buffer_ms']+=(tcpu()-cost)*1e-6
    def get(self,i):
        assert self.worker is not None and self.events[i].wait(timeout=20)
        if self.c.fail:raise RuntimeError(self.c.fail)
        return self.images[i]
    def finish(self):
        if self.worker is not None:self.worker.join()

class Adaptive:
    def __init__(self,rig,right):
        self.rig=rig;self.raw=Layer(rig,True,False);self.chain=None;self.buf=[];self.right=right;self.trigger=None
    def push(self,a,b):
        i=len(self.buf);self.buf.append((a,b));self.raw.push(i,a,b)
        if i==36:
            q=self.raw.whole()
            if q is not None:return q,'raw'
        if self.chain is None:
            if i<36 and any(len(v)>=12 for _,v in self.raw.full):return
            self.trigger=i;self.right.start();self.chain=Layer(self.rig,False,True);start=0
        else:start=i
        for j in range(start,i+1):
            l,r=self.buf[j]
            if j in (12,24):r=self.right.get(j)
            self.chain.push(j,l,r)
        if i==36:
            q=self.chain.product
            return (q,'raw-chain') if q is not None else (None,'fail')

def run(row,conn):
    d,_,cal,rig,crop=ride_info('holdout');lt=d['left_t'];rt=d['right_t'];ii=np.array(row['ids']);rr=nearest(rt,lt[ii[[0,12,24]]])
    ref=geo.integral(d,lt[ii[0]],lt[ii[-1]],cal['axes'][0]);start=time.process_time_ns();evt=threading.Event()
    c=[Channel('post-buffer',k,data.CACHE/'long'/f'img_{side}.mp4',ts,ids,end,cal,crop,False,evt)
       for k,(side,ts,ids,end) in enumerate([('left',lt,ii,int(ii[-1])),('right',rt,rr,int(nearest(rt,lt[ii[-1]])))])]
    for ch in c:ch.ready.wait()
    right=RightReplay(c[1]);model=Adaptive(rig,right);epoch=mono()+30_000_000;origin=min(lt[c[0].key],rt[c[1].key])
    for ch in c:ch.epoch=epoch;ch.origin=origin
    evt.set();frames=[]
    for i,j in enumerate(ii):
        stamp=epoch+round(((max(lt[j],rt[rr[0]]) if i==0 else lt[j])-origin)*1e9);wait_until(stamp)
        a=c[0].get(j);b=c[1].get(rr[0]) if i==0 else None
        begin=mono();ct=tcpu();out=model.push(a,b)
        frames.append(dict(source_ms=(begin-stamp)*1e-6,done_ms=(mono()-stamp)*1e-6,step_cpu_ms=(tcpu()-ct)*1e-6))
    q,label=out;rv=None if q is None else q.as_rotvec().tolist();conn.send((row['j'],label,rv));j,t=conn.recv();assert j==row['j']
    right.finish();diag=[ch.close() for ch in c];done=mono();cost=(time.process_time_ns()-start)*1e-6
    theta=np.rad2deg(ref.magnitude());err=theta if q is None else np.rad2deg((ref.inv()*q).magnitude())
    inv=theta if q is None else np.rad2deg((q*ref).magnitude())
    return dict(b=row['b'],i=row['i'],j=row['j'],mode='demand-buffer',path=label,pose=rv,angle=theta,err=err,inverse=inv,
        useful=bool(q is not None and err<=2 and err<theta and (theta<1 or err<inv)),receipt=(t-stamp)*1e-6,drain=(done-stamp)*1e-6,
        all_cpu_ms=cost,window_cpu_ms=cost-sum(ch['cost']['open_cpu_ms']+ch['cost']['warm_thread_ms'] for ch in diag),
        physical_window_ms=(lt[ii[-1]]-lt[ii[0]])*1e3,physical_with_warm_ms=(lt[ii[-1]]-origin)*1e3,trigger=model.trigger,frames=frames,source=diag)
def main(stage,lane,lanes):
    cv2.setNumThreads(1);rows=json.loads((HERE/'design.json').read_text())[stage];con,rx=mp.Pipe()
    sink=mp.get_context('fork').Process(target=receiver,args=(rx,));sink.start();rx.close()
    try:
        for k,r in enumerate(rows):
            if k%lanes!=lane:continue
            dst=HERE/'results'/('adaptive-'+stage)/f"{r['b']}-{r['i']}"/'demand-buffer.json'
            if dst.exists():continue
            write(dst,run(r,con));print(k,flush=True)
    finally:con.send(None);sink.join()
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
