"""Monotonic 30 Hz host latch. An actual two-process address packet must arrive before each scheduled Frame Start."""
from pathlib import Path
import multiprocessing as mp
import os
import struct
import time
import numpy as np
from sample import H,read,save
from predict import inputs,calc
from matcher import addresses
def consumer(reader,writer,base,n):
    os.sched_setaffinity(0,{4});pending={};chosen=1;out=[]
    for i in range(n):
        lock=base+i/30-0.000001
        while True:
            remain=lock-time.monotonic()
            if remain<=0:break
            if reader.poll(max(0.,remain-.0012)) if remain>.0012 else reader.poll(0.):
                idx,addr,issued=struct.unpack('<IBd',reader.recv_bytes());pending[idx]=(addr,issued,time.monotonic())
        event=pending.get(i)
        valid=event is not None and event[2]<=lock
        if valid:chosen=event[0]
        out.append(dict(i=i,read_before_latch=valid,actual=chosen,wire_margin_ms=(lock-event[2])*1000 if event else None,host_latch_lateness_ms=(time.monotonic()-lock)*1000))
    writer.send(out)
def trial(records,lead,model):
    ctx=mp.get_context('spawn');recv,write=ctx.Pipe(False);ret,send=ctx.Pipe(False)
    base=time.monotonic()+.7;cp=ctx.Process(target=consumer,args=(recv,send,base,len(records)));cp.start();recv.close();send.close()
    sent=[]
    for i,(z,timecell) in enumerate(records):
        due=base+i/30;start=due-lead/1000-.000001
        while True:
            left=start-time.monotonic()
            if left<=0:break
            if left>.0012:time.sleep(left-.001)
        r=inputs(z,float(z['target'])-.004-.000001-lead/1000);xy=r['blind']+r['inc']+calc(r,model)
        which=int(np.argmin(abs(np.array([175,191,207])-xy[0])))
        stamp=time.monotonic();write.send_bytes(struct.pack('<IBd',i,which,stamp))
        sent.append(dict(i=i,wanted=which,send_margin_ms=(due-stamp)*1000,release_to_send_ms=(stamp-start)*1000))
    ans=ret.recv();cp.join();assert cp.exitcode==0
    return [dict(**s,**{k:v for k,v in o.items() if k!='i'}) for s,o in zip(sent,ans)]
def main():
    os.sched_setaffinity(0,{2});rows=read(H/'dev/traces.json');rec=[]
    for r in rows:
        with np.load(H/'dev/frames'/(r['key']+'.npz')) as z:
            # No target pixels or geometry are passed to the address producer.
            d={k:z[k] for k in z.files if k not in ('frames','truth_uv','truth_visible')}
        rec.append((d,r['support']['frame_start']))
    w=read(H/'dev/fitted.json')['frame_start'];out={}
    for lead in (4.,1.,.1):
        x=trial(rec,lead,w);out[str(lead)]=dict(total=len(x),arrived=sum(y['read_before_latch'] for y in x),
             correct_address=sum(y['wanted']==y['actual'] for y in x),producer_release_to_send_ms_p50_p95=np.percentile([y['release_to_send_ms'] for y in x],[50,95]).tolist(),
             actual_latch_lateness_p95_ms=np.percentile([y['host_latch_lateness_ms'] for y in x],95),traces=x)
    save(H/'dev/host-latch.json',out)
if __name__=='__main__':main()
