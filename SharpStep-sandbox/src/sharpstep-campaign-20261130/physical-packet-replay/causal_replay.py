import bisect
import json
import multiprocessing as mp
import os
import threading
import time
import cv2
import numpy as np
from common import HERE,meta,write,yaw
from replay import Prefix,WIRE,vision,sink

def motor_source(conn,stamps,t0):
    os.sched_setaffinity(0,{28})
    conn.send('ready');epoch=conn.recv()
    for k,t in enumerate(stamps):
        vision.pause_until(epoch+round((t-t0)*1e9))
        conn.send((k,float(t)))
    conn.send(None)

def controller(m,motor,frames,ready,cx,epoch,t0,num,chunk):
    # Only the motor event stream enters here. No actual future command times.
    imu=Prefix(m,t0);log=[]
    while True:
        event=motor.recv()
        if event is None:break
        k,cap=event
        start=time.monotonic_ns();cap_ns=epoch+round((cap-t0)*1e9)
        imu.progress(cap);assert imu.time[imu.last]<=cap
        latest=bisect.bisect_right(ready,cap_ns)-1
        for tick,rev,T in [(k-1,1,cap+.002),(k,0,cap+.004)]:
            if not 0<=tick<num:continue
            start2=time.monotonic_ns();due=epoch+round((T-t0)*1e9)
            if latest<0 or frames[latest][2]<0:
                log.append([tick,rev,-1,(start-cap_ns)*1e-6,None]);continue
            j,stamp,ident,p,v,*_=frames[latest]
            p=np.array(p);v=np.array(v)
            for arm in np.roll([0,1,2],(tick+rev)%3):
                arm=int(arm)
                q=(p if arm==0 else p+v*(T-stamp)) if arm!=2 else imu.warp(p,stamp,T)[0]
                omega=float(yaw(q,m['K'],None)[0])
                cx.send_bytes(WIRE.pack(chunk,tick,arm,rev,ident,j,T,due,*q,*q,0.,0.,omega))
            log.append([tick,rev,j,(start-cap_ns)*1e-6,(time.monotonic_ns()-start2)*1e-6,1000*(T-imu.time[imu.last])])
    return log

def run(j,chunk,root,output_dir=None):
    os.sched_setaffinity(0,{26});cv2.setNumThreads(1);ctx=mp.get_context('fork')
    meta0=meta('go');clock=meta0['ticks'];m={k:v for k,v in meta0.items() if k!='ticks'}
    t0=float(m['cam'][j]);lo,hi=np.searchsorted(clock,[t0+.15,t0+.75]);true=clock[lo:hi]
    # The archive clock remains in the source harness and offline evaluator.
    source=clock[lo-2:hi-1];num=len(true)
    folder=root/f'go_actualCausal_{j}' if output_dir is None else output_dir
    folder.mkdir(parents=True,exist_ok=True)
    a,b=mp.Pipe();c,d=mp.Pipe();e,g=mp.Pipe()
    vm={k:m[k] for k in ['cam','size','maps','row']}
    ps=[ctx.Process(target=vision.frontend,args=(b,'go','actualQueue',j,vm,.78)),
        ctx.Process(target=sink,args=(d,folder/'wire-predicted.json')),
        ctx.Process(target=motor_source,args=(g,source,t0))]
    for p in ps:p.start()
    assert a.recv()==('ready',) and c.recv_bytes()==b'READY' and e.recv()=='ready'
    epoch=time.monotonic_ns()+30000000
    a.send(epoch);e.send(epoch);frames=[];ready=[];skips=[]
    def listen():
        while True:
            s=a.recv();rx=time.monotonic_ns()
            if s[0]=='done':break
            if s[0]=='skip':skips.append(s[1:]);continue
            frames.append([*s[1:],(rx-epoch)*1e-9+t0]);ready.append(rx)
    thread=threading.Thread(target=listen);thread.start()
    work=controller(m,e,frames,ready,c,epoch,t0,num,chunk)
    c.send_bytes(b'');assert c.recv_bytes()==b'CLOSED';thread.join()
    for p in ps:p.join();assert p.exitcode==0
    # Independent post-hoc binding to actual target time, never returned to controller.
    rows=json.loads((folder/'wire-predicted.json').read_text());errors={};fe={}
    for r in rows:
        i,rev=r[0],r[2];pred=r[5];act=float(true[i])
        errors[f'{i}/{rev}']=(pred-act)*1000
        fe[f'{i}/{rev}']=float(source[i+(1 if rev else 0)])
        pred_ns=round((pred-t0)*1e9);actual_ns=round((act-t0)*1e9)
        r[6]+=pred_ns-actual_ns;r[5]=act
    write(folder/'received.json',rows)
    write(folder/'frontend.json',dict(tag='go',mode='actualCausal',j=j,t0=t0,ticks=true.tolist(),
        frames=frames,skipped=skips,work=work,wire_bytes=WIRE.size,prediction_error_ms=errors,actual_cutoff=fe))
    print(j,num,len(rows),flush=True)

if __name__=='__main__':
    for k,j in enumerate((1150,2750,4350,5950,7550,9150)):
        run(j,k+91,HERE/'runs')
