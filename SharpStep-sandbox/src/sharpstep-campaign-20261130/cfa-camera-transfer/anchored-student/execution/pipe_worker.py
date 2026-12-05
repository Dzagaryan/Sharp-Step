"""Small independent producer/consumer for the same CRC-protected packets."""
import os
import struct
import sys
import time
import zlib

HEADER=struct.Struct('!IQQII');RECEIPT=struct.Struct('!IQI')

def take(fd,size):
    dst=bytearray(size);view=memoryview(dst)
    while view:
        count=os.readv(fd,[view])
        if not count:raise EOFError('Short pipe stream')
        view=view[count:]
    return dst

def send(fd,payload):
    view=memoryview(payload).cast('B')
    while view:view=view[os.write(fd,view):]

def main():
    kind,rf,wf=sys.argv[1:4];rf,wf=int(rf),int(wf)
    if kind=='sink':
        os.sched_setaffinity(0,{23});send(wf,b'R')
        for _ in range(12):
            i,_,_,n,crc=HEADER.unpack(take(rf,HEADER.size))
            if n!=216*384*3:raise ValueError('full RGB packet expected')
            buf=take(rf,n);actual=zlib.crc32(buf);received=time.monotonic_ns()
            if actual!=crc:raise ValueError('RGB CRC mismatch')
            send(wf,RECEIPT.pack(i,received,actual))
    else:
        os.sched_setaffinity(0,{18})
        import numpy as np
        with np.load(sys.argv[4]) as data:
            arr=data['raw_'+sys.argv[5]];stamp=data['centers']
        send(wf,b'R');assert take(rf,1)==b'G';base=time.monotonic_ns()+50_000_000
        for i,(raw,t) in enumerate(zip(arr,stamp)):
            buf=memoryview(raw).cast('B');crc=zlib.crc32(buf);due=base+round((t-stamp[0])*1e9)
            remaining=(due-time.monotonic_ns())*1e-9
            if remaining>0:time.sleep(remaining)
            started=time.monotonic_ns();send(wf,HEADER.pack(i,due,started,len(buf),crc));send(wf,buf)

if __name__=='__main__':main()
