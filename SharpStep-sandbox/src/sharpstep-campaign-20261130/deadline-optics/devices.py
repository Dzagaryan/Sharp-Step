"""Host hardware emulation. Only the camera process can read the exposure banks."""
import hashlib
import os
import struct
import time
from pathlib import Path
import numpy as np

CLOCK=time.monotonic_ns
RAW=struct.Struct("<iiqq")
COMMAND=struct.Struct("<iiqI12f")

def wait(stamp):
    while True:
        seconds=(stamp-CLOCK())*1e-9
        if seconds<=0:
            return
        time.sleep(seconds)

def publisher(control,frames):
    os.sched_setaffinity(0,{28})
    while True:
        request=control.recv()
        if request is None:
            return
        path,l,base= request
        with np.load(path) as data:
            possible={ms:data[f"raw_{l}_{ms}"][-12:] for ms in (4,8,12,20)}
        control.send("ready")
        epoch,centers,ms_values,adc=control.recv();received=CLOCK()
        rows=[]
        for i,(c,ms) in enumerate(zip(centers,ms_values)):
            assert received<epoch+c-round(ms*.5e6)
            ready=epoch+c+round((ms*.5+adc)*1e6)
            wait(ready)
            frame=possible[ms][i]
            entered=CLOCK()
            frames.send_bytes(RAW.pack(i,ms,ready,entered)+frame.tobytes())
            rows.append(dict(i=i,ms=ms,latch=received,ready=ready,sent=CLOCK(),crc=hashlib.sha256(frame).hexdigest()))
        control.send(rows)

def sink(control,commands):
    os.sched_setaffinity(0,{30})
    while True:
        ticks=control.recv()
        if ticks is None:
            return
        control.send("ready")
        rows=[]
        for _ in range(ticks):
            raw=commands.recv_bytes();arrived=CLOCK()
            k,i,wrote,checksum,*angles=COMMAND.unpack(raw)
            rows.append([k,i,wrote,arrived,checksum,angles])
        control.send(rows)
