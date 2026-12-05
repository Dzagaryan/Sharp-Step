"""30 Hz CPU processes: calibrated budget travels with ID and real shared-memory frame."""
import ctypes,multiprocessing as mp,os,json,hashlib,time,queue
from pathlib import Path
import cv2
import numpy as np
from portable.camera import correct_frame
from portable import filter_rgb,from_photon
from validate import get_targets,as8,BUDGETS
HERE=Path(__file__).resolve().parent;SHAPE=(216,384,3);RING=4;PERIOD=1e9/30
def hashbytes(a):return hashlib.sha256(a.tobytes()).hexdigest()
def worker(mem,jobs,answers):
    os.sched_setaffinity(0,{14});cv2.setNumThreads(1)
    buf=np.frombuffer(mem,'u1').reshape((RING,*SHAPE))
    for _ in range(8):correct_frame(np.zeros(SHAPE,'u1'),2500)
    answers.put('ready')
    while True:
        task=jobs.get()
        if task is None:return
        idx,b,slot,sched,arrival,submitted=task
        enter=time.perf_counter_ns();out=correct_frame(buf[slot],b);done=time.perf_counter_ns()
        answers.put((idx,b,sched,arrival,submitted,enter,done,hashbytes(out)))
def run():
    os.sched_setaffinity(0,{12});cv2.setNumThreads(1)
    design=json.loads((HERE/'design.json').read_text());cases=[]
    for i,(tag,path) in enumerate(design['hdr'].items()):
        y=next(get_targets('hdr',path));p=y.astype('f8')/255
        for rep in range(4):
            for b in BUDGETS:
                rng=np.random.default_rng([11984923,i,0,b,rep]);x=as8((rng.poisson(p*b)+rng.normal(0,3,p.shape))/b)
                expected=from_photon(filter_rgb(x,b*8/20,20),b)
                cases.append((b,x,hashbytes(expected)))
    rng=np.random.default_rng(427906);order=rng.permutation(len(cases));cases=[cases[i] for i in order]
    ctx=mp.get_context('fork');mem=ctx.RawArray(ctypes.c_uint8,RING*int(np.prod(SHAPE)))
    buf=np.frombuffer(mem,'u1').reshape((RING,*SHAPE));jobs=ctx.Queue();ans=ctx.Queue()
    job=ctx.Process(target=worker,args=(mem,jobs,ans));job.start();assert ans.get()=='ready'
    free=list(range(RING));busy={};done=[];dropped=[]
    def receive(row):
        i=row[0];assert row[-1]==cases[i][2];free.append(busy.pop(i));done.append(row[:-1])
    t0=time.perf_counter_ns()+200_000_000
    for idx,(b,x,_) in enumerate(cases):
        scheduled=t0+round(idx*PERIOD)
        while (dt:=scheduled-time.perf_counter_ns())>0:time.sleep(dt/1e9)
        arrived=time.perf_counter_ns()
        while True:
            try:receive(ans.get_nowait())
            except queue.Empty:break
        if not free:dropped.append(idx);continue
        slot=free.pop();busy[idx]=slot;np.copyto(buf[slot],x);enqueued=time.perf_counter_ns()
        jobs.put((idx,b,slot,scheduled,arrived,enqueued))
    jobs.put(None)
    while busy:receive(ans.get(timeout=20))
    job.join(10);assert job.exitcode==0
    def summary(rows):
        a=np.array(rows,dtype='i8')
        m={}
        for name,l,r in [('queue',4,5),('compute',5,6),('raw_to_rgb',3,6),('schedule_to_rgb',2,6)]:
            d=(a[:,r]-a[:,l])/1e6;m[name]=dict(p50=float(np.median(d)),p95=float(np.percentile(d,95)),max=float(max(d)),within20=int((d<=20).sum()))
        return dict(n=len(rows),**m)
    obj=dict(clock='Linux monotonic, source CPU12, consumer CPU14, input and budget arrive together at 30Hz',input=len(cases),dropped=dropped,all=summary(done),
             per_budget={b:summary([r for r in done if r[1]==b]) for b in BUDGETS},timing_ns=sorted(done))
    (HERE/'paced.json').write_text(json.dumps(obj,indent=1)+'\n');print(obj['all'])
if __name__=='__main__':run()
