"""Two independent causal geometry paths, process-isolated OpenCV and budgeted FIFO."""
import multiprocessing as mp
import time,cv2,numpy as np
from scipy.spatial.transform import Rotation
from live_pose import Layer
def layer_worker(inbox,result,ready,mode,rig):
    cv2.setNumThreads(1)
    tor=mode=='eager-2';op=cv2.createCLAHE(2.,(8,8))
    tracker=Layer(rig,tor,True);ready.set();clock=None
    for i in range(37):
        a,b=inbox.get()
        if clock is None:clock=time.process_time_ns()
        if tor:
            a=op.apply(a);b=op.apply(b) if b is not None else None
        tracker.push(i,a,b)
    qs=[tracker.whole() if tor else None,tracker.product]
    out=[q.as_rotvec().tolist() if q is not None else None for q in qs]
    result.send((out,time.monotonic_ns(),time.process_time_ns()-clock))
    # Keep clock readable until parent has measured CPU at receipt and final drain.
    inbox.get()

class ParallelPose:
    def __init__(self,mode,rig):
        assert mode in ('light-2','eager-2')
        self.mode=mode;self.i=-1;self.rig=rig;self.main=Layer(rig,True,mode=='eager-2')
        ctx=mp.get_context('fork')
        self.sender=ctx.Queue(maxsize=37);self.receiver,writer=ctx.Pipe(duplex=False)
        ready=ctx.Event();self.worker=ctx.Process(target=layer_worker,args=(self.sender,writer,ready,mode,rig))
        self.worker.daemon=True;self.worker.start();writer.close();ready.wait()
        self.clock=(-self.worker.pid-1)*8+2
        self.base=time.clock_gettime_ns(self.clock)
        self.output=None
    def used(self):
        return (time.clock_gettime_ns(self.clock)-self.base)*1.e-6
    def retrieve(self):
        if self.output is None:self.output=self.receiver.recv()
        return self.output
    def push(self,a,b):
        self.i+=1;i=self.i
        a=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY);b=None if b is None else cv2.cvtColor(b,cv2.COLOR_RGB2GRAY)
        # One complete window fits the bounded FIFO; the feeder's copies and CPU are included.
        self.sender.put((a,b))
        self.main.push(i,a,b)
        if i!=36:return None
        q=self.main.whole()
        if q is not None:return q,'raw'
        values,_,_=self.retrieve();full,chain=[Rotation.from_rotvec(v) if v is not None else None for v in values]
        if self.mode=='eager-2':
            if full is not None:return full,'clahe-whole'
            if chain is not None:return chain,'clahe-chain'
            chain=self.main.product
        return (chain,'raw-chain') if chain is not None else (None,'fail')
    def finish(self):
        _,end,_=self.retrieve();used=self.used()
        self.sender.put(None);self.worker.join();self.sender.close();self.sender.join_thread();self.receiver.close()
        return end,used
