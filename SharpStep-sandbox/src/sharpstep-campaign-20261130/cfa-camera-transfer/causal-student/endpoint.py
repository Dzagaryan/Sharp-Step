"""Actual host receipt of full RGGB and RGB bytes on two local Unix streams."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import zlib
import cv2
import numpy as np
import torch
from api import HERE,PARENT,Stream
sys.path.insert(0,str(PARENT/'competitors'))
from paths import DESIGN,LEVELS,save_json,sha
HEADER=struct.Struct('!IQQII');RECEIPT=struct.Struct('!IQI')

class Pipe:
    def __init__(self,rf,wf):self.rf=rf;self.wf=wf
    def sendall(self,data):
        view=memoryview(data).cast('B')
        while view:view=view[os.write(self.wf,view):]
    def close(self):os.close(self.rf);os.close(self.wf)

def take(sock,n):
    buf=bytearray(n);v=memoryview(buf)
    while v:
        k=os.readv(sock.rf,[v])
        if not k:raise EOFError('Early local stream close')
        v=v[k:]
    return buf

def source(rf,wf,path,l):
    sock=Pipe(rf,wf);os.sched_setaffinity(0,{18})
    with np.load(path) as a:raw=a[f'raw_{l}'];ts=a['centers']
    sock.sendall(b'R');assert take(sock,1)==b'G';base=time.monotonic_ns()+50_000_000
    for j,(im,t) in enumerate(zip(raw,ts)):
        buf=memoryview(np.ascontiguousarray(im)).cast('B');crc=zlib.crc32(buf)
        due=base+round((t-ts[0])*1e9);delay=(due-time.monotonic_ns())*1e-9
        if delay>0:time.sleep(delay)
        started=time.monotonic_ns();sock.sendall(HEADER.pack(j,due,started,len(buf),crc));sock.sendall(buf)

def sink(rf,wf):
    sock=Pipe(rf,wf);os.sched_setaffinity(0,{23});sock.sendall(b'R')
    for _ in range(12):
        j,_,_,n,crc=HEADER.unpack(take(sock,HEADER.size))
        if n!=216*384*3:raise ValueError('full RGB packet expected')
        rgb=take(sock,n);actual=zlib.crc32(rgb);received=time.monotonic_ns()
        if actual!=crc:raise ValueError('RGB CRC mismatch')
        sock.sendall(RECEIPT.pack(j,received,actual))

def connect(kind,other=()):
    parent_rx,child_tx=os.pipe();child_rx,parent_tx=os.pipe()
    local=Pipe(parent_rx,parent_tx)
    child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),kind,str(child_rx),str(child_tx),*map(str,other)],
        pass_fds=(child_rx,child_tx),stdin=subprocess.DEVNULL)
    os.close(child_rx);os.close(child_tx)
    assert take(local,1)==b'R'
    return local,child

def cycle(path,l,ms,op,expected):
    with np.load(path) as ar:ts=ar['centers']
    src,p=connect('source',(path,l));dst,q=connect('sink')
    src.sendall(b'G');rows=[]
    try:
        for i in range(12):
            j,due,source_sent,n,crc=HEADER.unpack(take(src,HEADER.size))
            if j!=i or n!=216*384*2:raise ValueError('unexpected RAW packet')
            samples=take(src,n);ready=time.monotonic_ns()
            if zlib.crc32(samples)!=crc:raise ValueError('RAW CRC mismatch')
            code=np.frombuffer(samples,'u2').reshape(216,384)
            rgb=op.process(code,float(ts[i]),l,ms);computed=time.monotonic_ns()
            buf=memoryview(np.ascontiguousarray(rgb)).cast('B');back_crc=zlib.crc32(buf)
            dst.sendall(HEADER.pack(i,due,ready,len(buf),back_crc));dst.sendall(buf)
            k,rx,rx_crc=RECEIPT.unpack(take(dst,RECEIPT.size));ack=time.monotonic_ns()
            assert i==k and rx_crc==back_crc
            err=np.abs(rgb.astype('i2')-expected[i].astype('i2'))
            rows.append(dict(frame=i,raw_crc=crc,rgb_crc=back_crc,source_jitter_ms=(source_sent-due)/1e6,
                raw_ready_minus_due_ms=(ready-due)/1e6,process_ms=(computed-ready)/1e6,raw_ready_to_rgb_rx_ms=(rx-ready)/1e6,
                source_due_to_rgb_rx_ms=(rx-due)/1e6,ack_after_rgb_ms=(ack-rx)/1e6,max_lsb=int(err.max()),changed=int((err!=0).sum())))
        if p.wait()!=0 or q.wait()!=0:raise ValueError('host receiver process failed')
    finally:
        src.close();dst.close()
        if p.poll() is None:p.terminate()
        if q.poll() is None:q.terminate()
    return rows

def confirm():
    from development import model,front,outputs
    sys.path.insert(0,str(PARENT))
    from raw_camera.runtime import RawCamera
    class Original:
        def __init__(self):self.op=RawCamera()
        def process(self,v,t,l,ms):return self.op.process(v,t,l,ms)
    cv2.setNumThreads(1);torch.set_num_threads(1)
    while not (HERE/'development.json').is_file():time.sleep(1)
    sel=json.loads((HERE/'development.json').read_text());m=sorted(DESIGN['folds']['holdout'])[0]
    sources={k:model('train',sel['step'],sel['mode'] if k=='candidate' else 'spatial') for k in ('candidate','spatial')}
    rows={};causality={}
    for tag in ('candidate','spatial','compact'):
        def make():return Original() if tag=='compact' else Stream(sources[tag],tag=='spatial')
        by={}
        for start in [123,636]:
            path=PARENT/'data/test'/m/f'{start}.npz'
            with np.load(path) as ar:
                ts=ar['centers']
                for l,ms in LEVELS:
                    raw=ar[f'raw_{l}']
                    if tag=='compact':
                        probe=make();ref=np.stack([probe.process(a,t,l,ms) for a,t in zip(raw,ts)])
                    else: ref=outputs(sources[tag],front(raw,ts,l,ms),l,ms,tag=='spatial')
                    by[f'{start}-{l}']=cycle(path,l,ms,make(),ref)
                    if start==123 and l==50:
                        q,r,s=make(),make(),make()
                        q.process(raw[0],0.,l,ms);r.process(raw[8],0.,l,ms);s.process(raw[0],0.,l,ms)
                        a=q.process(raw[1],.1,l,ms);b=r.process(raw[1],.1,l,ms);c=s.process(raw[1],.5,l,ms)
                        causality[tag]=dict(past_changed_values=int((a!=b).sum()),gap_100_vs_500ms_max_lsb=int(np.abs(a.astype('i2')-c).max()))
            print(tag,start,flush=True)
        rows[tag]=by
    assert causality['spatial']['past_changed_values']==0 and causality['candidate']['past_changed_values']>0
    assert all(v['gap_100_vs_500ms_max_lsb']==0 for v in causality.values())
    result={}
    for tag,group in rows.items():
        events=[e for rs in group.values() for e in rs];warm=[e for e in events if e['frame']>0]
        assert len(events)==72 and all(v['max_lsb']<=1 for v in events)
        result[tag]=dict(total=len(events),warm=len(warm),receipt_p50_p95_p99_ms=np.quantile([v['raw_ready_to_rgb_rx_ms'] for v in warm],[.5,.95,.99]).tolist(),
            cpu_p50_p95_ms=np.quantile([v['process_ms'] for v in warm],[.5,.95]).tolist(),within_100ms_from_source=sum(v['source_due_to_rgb_rx_ms']<=100 for v in events),
            within_33ms_from_raw=sum(v['raw_ready_to_rgb_rx_ms']<=100/3 for v in events),max_lsb=max(v['max_lsb'] for v in events))
    t=result['candidate'];timed=t['receipt_p50_p95_p99_ms'][1]<=100/3 and t['total']==72
    outcome=dict(utc=time.strftime('%FT%TZ',time.gmtime()),mode=sel['chosen'],cpus=sorted(os.sched_getaffinity(0)),source_cpu=18,receiver_cpu=23,results=result,causality=causality,records=rows)
    save_json(HERE/'endpoint.json',outcome)
    save_json(HERE/'DECISION.json',dict(utc=outcome['utc'],candidate=sel['chosen'],weights=sel['weights'],quality=sel['quality_gates'],timing=timed,
        enter_new_windows=bool(sel['quality_pass'] and timed),selection=sha(HERE/'development.json'),clocks=sha(HERE/'endpoint.json')))
if __name__=='__main__':
    if len(sys.argv)==1:confirm()
    elif sys.argv[1]=='source':source(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],int(sys.argv[5]))
    else:sink(int(sys.argv[2]),int(sys.argv[3]))
