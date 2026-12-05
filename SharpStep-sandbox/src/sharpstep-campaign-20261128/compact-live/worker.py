import json
import os
from pathlib import Path
import resource
import sys
import time

def run(mode,filename,readfd,writefd):
    os.sched_setaffinity(0,{4,6})
    import numpy as np
    import cv2
    from compact_model import Decoder,guide,H,W,torch,HERE
    sys.path.insert(0,str(HERE.parents[2]/'control_gs'))
    from visual_servo import ServoVision
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net=Decoder(mode)
    bank=np.memmap(filename,dtype='u1',mode='r+',shape=(4,H,W,3))
    rx=os.fdopen(readfd,'rb')
    def send(data):
        os.write(writefd,(json.dumps(data)+'\n').encode())
    cpu=time.process_time_ns()
    z=np.zeros((2,H,W),'u1')
    rng=np.random.default_rng(9317)
    img=rng.integers(25,225,(H,W,3),dtype='u1')
    tt=np.arange(0,.03,.005)
    g=guide(tt,np.ones((len(tt),3))*.2,(.5)/30)
    costs=[]
    for _ in range(8):
        start=time.perf_counter_ns()
        ServoVision.find_box(net.apply(img,img,g if mode=='Gyro' else z))
        costs.append((time.perf_counter_ns()-start)/1e6)
    send(dict(ready=True,warm_ms=costs,affinity=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads(),
              before_stream_cpu_s=(time.process_time_ns()-cpu)/1e9))
    staged={};free=0.
    while True:
        packet=rx.readline()
        if not packet:break
        msg=json.loads(packet)
        if msg.get('close'):break
        start=time.perf_counter_ns()
        i=msg['i']
        if msg.get('kind')=='guide':
            g=guide(msg['times'],msg['rates'],msg['center'])
            end=time.perf_counter_ns()
            ready=max(free,msg['tick']+(start-msg['host_start_ns'])/1e9)+(end-start)/1e9
            staged[i]=(g,ready,(end-start)/1e6)
            free=ready
            # A busy preceding restore can make a guide unusable.
            for previous in list(staged):
                if previous<i-1:del staged[previous]
        else:
            if mode=='Gyro':
                g,ready,gcost=staged.pop(i)
            else:
                g,ready,gcost=z,0.,0.
            out=net.apply(bank[0],bank[1],g)
            u=ServoVision.find_box(out)
            np.copyto(bank[3],out)
            done=time.perf_counter_ns()
            free=max(free,ready,msg['service_start_s']+(start-msg['fg_ns'])/1e9)+(done-start)/1e9
            usage=resource.getrusage(resource.RUSAGE_SELF)
            send(dict(i=i,worker_start_ns=start,worker_done_ns=done,u=u,guide_ready_s=ready,guide_ms=gcost,
                      worker_modeled_end_s=free,worker_cpu_cumulative_s=time.process_time_ns()/1e9,
                      worker_maxrss_kib=usage.ru_maxrss))
if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
