"""Native Linux wall clock, separate source and processor, actual shared-memory frame delivery."""
import ctypes,hashlib,json,multiprocessing as mp,os,sys,time,queue
from pathlib import Path
import cv2
import numpy as np
from portable import restore_rgb,filter_rgb
HERE=Path(__file__).resolve().parent
SHAPE=(216,384,3);RING=4;PERIOD=1_000_000_000/30
def worker(which,slots,jobs,results):
    os.sched_setaffinity(0,{14});cv2.setNumThreads(1)
    slots=np.frombuffer(slots,'u1').reshape((RING,*SHAPE))
    func=restore_rgb if which=='proposed' else filter_rgb
    zero=np.zeros(SHAPE,'u1')
    for _ in range(12):func(zero,1000.,20.)
    results.put(('ready',))
    while True:
        msg=jobs.get()
        if msg is None:break
        idx,slot,scheduled,arrival,enqueued=msg
        entered=time.perf_counter_ns();out=func(slots[slot],1000.,20.);finished=time.perf_counter_ns()
        # Validate content outside the measured processing interval; prior to ring release.
        sha=hashlib.sha256(out.tobytes()).hexdigest()
        results.put((idx,scheduled,arrival,enqueued,entered,finished,sha))
def test(which,x,expected):
    ctx=mp.get_context('fork');slots=ctx.RawArray(ctypes.c_uint8,RING*np.prod(SHAPE).item());buf=np.frombuffer(slots,'u1').reshape((RING,*SHAPE))
    q=ctx.Queue();ans=ctx.Queue();p=ctx.Process(target=worker,args=(which,slots,q,ans));p.start()
    assert ans.get()==('ready',)
    t0=time.perf_counter_ns()+250_000_000;free=list(range(RING));busy={};finished=[];dropped=[]
    def receive(m):
        idx=m[0];free.append(busy.pop(idx));assert m[-1]==expected[idx];finished.append(m[:-1])
    for idx,img in enumerate(x):
        scheduled=t0+round(idx*PERIOD)
        while (dt:=scheduled-time.perf_counter_ns())>0:
            time.sleep(dt/1e9)
        arrival=time.perf_counter_ns()
        while True:
            try:receive(ans.get_nowait())
            except queue.Empty:break
        if not free:dropped.append(idx);continue
        slot=free.pop();busy[idx]=slot;np.copyto(buf[slot],img)
        enqueued=time.perf_counter_ns();q.put((idx,slot,scheduled,arrival,enqueued))
    q.put(None)
    while busy:receive(ans.get(timeout=20))
    p.join(10);assert p.exitcode==0
    a=np.asarray(sorted(finished),dtype=np.int64)
    ts={k:(a[:,j]-a[:,i])/1e6 for k,i,j in [('source_jitter',1,2),('raw_copy',2,3),('queue',3,4),('compute',4,5),('raw_to_rgb',2,5),('scheduled_to_rgb',1,5)]}
    return dict(input_frames=len(x),delivered=len(a),dropped=dropped,byte_match_verified=len(a),stats={k:dict(p50=float(np.percentile(v,50)),p95=float(np.percentile(v,95)),p99=float(np.percentile(v,99)),max=float(max(v))) for k,v in ts.items()},
          scheduled_within_20ms=int((ts['scheduled_to_rgb']<=20.).sum()),scheduled_within_period=int((ts['scheduled_to_rgb']<=PERIOD/1e6).sum()),raw_within_20ms=int((ts['raw_to_rgb']<=20.).sum()),timing_ns=a.tolist())
def run():
    os.sched_setaffinity(0,{12});cv2.setNumThreads(1)
    inp=[];hashes={m:[] for m in ('photon','proposed')}
    for k in range(1,46):
        with np.load(HERE/'frames'/f'{k:03}.npz') as f:inp.extend(f['noisy'])
        score=json.loads((HERE/'scores'/f'{k:03}.json').read_text())
        for r in score['rows']:
            for m in hashes:hashes[m].append(r['methods'][m]['output_sha'])
    result={m:test(m,inp,hashes[m]) for m in ('photon','proposed')}
    meta=dict(worker=14,source=12,shape=SHAPE,rate_hz=30,ring=RING,preloaded_stimuli=True,clock='Linux CLOCK_MONOTONIC, real scheduled arrivals, no simulated clock',opencv=cv2.__version__,trials=result)
    (HERE/'paced.json').write_text(json.dumps(meta,indent=1)+'\n')
    print({m:{'stats':r['stats'],'within_20':r['scheduled_within_20ms'],'delivered':r['delivered']} for m,r in result.items()})
if __name__=='__main__':run()
