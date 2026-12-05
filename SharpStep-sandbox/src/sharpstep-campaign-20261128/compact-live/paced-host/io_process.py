"""Input publisher and output sink. Only the publisher can access prerecorded RGB/IMU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import time
import numpy as np
CLOCK=time.monotonic_ns
COMMAND=struct.Struct('<iiiqd')
def wait(t):
    while True:
        d=(t-CLOCK())/1e9
        if d<=0:return
        time.sleep(d)
def line(fd,v):
    os.write(fd,(json.dumps(v,separators=(',',':'))+'\n').encode())
def run_publisher(f,memname,tx,rx,out):
    with np.load(f/'frames.npz') as arr:
        raw=arr['raw']
    with np.load(f/'camera-imu.npz') as arr:
        t=arr['measured_s'];imu=arr['imu_flu']
    bank=np.memmap(memname,mode='r+',dtype='u1',shape=(len(raw),216,384,3))
    limit=(len(raw)-.5)/30+.010
    events=[(float(v),0,i) for i,v in enumerate(t) if v<=limit+.005]
    events.extend([((i+.5)/30+.010,1,i) for i in range(len(raw))])
    events.sort()
    line(tx,dict(state='ready'))
    base=int(os.fdopen(rx,'rb').readline())
    frames=[];packets=[]
    for s,k,i in events:
        target=base+round(s*1e9)
        wait(target);start=CLOCK()
        if k:
            np.copyto(bank[i],raw[i]);stamp=CLOCK()
            line(tx,dict(type='raw',i=i,stamp=stamp))
            frames.append([i,target,start,stamp])
        else:
            stamp=CLOCK()
            line(tx,dict(type='imu',i=i,time=s,rates=imu[i,:3].tolist(),stamp=stamp))
            packets.append([i,target,stamp])
    (out/'publisher.json').write_text(json.dumps(dict(raw=frames,imu=packets,source_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))+'\n')
def run_sink(rx,out):
    values=[]
    stream=os.fdopen(rx,'rb')
    while True:
        b=stream.read(COMMAND.size)
        if not b:break
        tick,frame,arm,write,yaw=COMMAND.unpack(b)
        values.append((tick,frame,arm,write,CLOCK(),yaw))
    (out/'sink.json').write_text(json.dumps(values)+'\n')
if __name__=='__main__':
    import sys
    if sys.argv[1]=='sink':run_sink(int(sys.argv[2]),Path(sys.argv[3]))
    else:run_publisher(Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),Path(sys.argv[6]))
